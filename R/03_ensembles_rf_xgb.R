# ==============================================================================
# R/03_ensembles_rf_xgb.R
# Stage 1B: Tier-2 Transferred & Tuned Tree Ensembles
#   - Model 3A: Tuned Random Forest ("Tuned_Ranger_RF") via ranger
#   - Model 3B: Transferred & Tuned Gradient Boosted Trees ("Tuned_XGBoost")
#
# Explicit Transfer vs. Re-Tuning Specification (IBM GitHub Baseline #7 -> UZ):
#   Source Benchmark: IBM/predict-credit-risk-with-jupyter-on-cloud-pak-for-data
#   (Apache-2.0, notebooks/machinelearning-creditrisk-sparkmlmodel.ipynb)
#   - TRANSFERRED from IBM baseline:
#       1. Binary loan-default classification objective ("Risk" vs "No Risk" ->
#          default_flag with event_level = "first" = "default").
#       2. Core 18 non-superseded retail credit underwriting predictors
#          (CheckingStatus, LoanDuration, CreditHistory, LoanPurpose,
#          ExistingSavings, EmploymentDuration, InstallmentPercent, Sex,
#          OthersOnLoan, CurrentResidenceDuration, OwnsProperty, Age, Housing,
#          ExistingCreditsCount, Job, Dependents, Telephone, ForeignWorker).
#       3. Tree-ensemble inductive bias (bagged decision trees / Random Forest)
#          and dummy/one-hot encoding of categorical borrower attributes.
#   - RE-TUNED / ADAPTED for Uzbekistan Fintech Microlending Domain:
#       1. Feature representation: Replaces raw DM LoanAmount & InstallmentPlans
#          with Uzbekistan-calibrated features (loan_amount_uzs, monthly_income_uzs,
#          region [Tashkent_City / Samarkand / Fergana_Valley], 36% APR amortized
#          dsti_ratio, CBU dsti_breach_50pct, Uzum/Payme bnpl_stacking, and
#          katm_thin_file), with leakage-free in-recipe MAR imputation & step_zv().
#       2. Random Forest architecture: Upgrades IBM's untuned shallow SparkML RF
#          (numTrees = 20, maxDepth = 5, minInstancesPerNode = 1, gini only) to
#          500-tree ranger RF with permutation variable importance and 5-fold
#          stratified CV over mtry x min_n (15 combinations) with 1-SE selection.
#       3. Boosted Trees architecture: Adds regularized XGBoost (absent from IBM
#          baseline) via parsnip + xgboost v3.x API (never deprecated raw
#          xgboost(data = xgb.DMatrix(...))), tuned via 5-fold stratified CV over
#          a 24-point grid across tree_depth, learn_rate, trees, min_n, and
#          loss_reduction, with row/column subsampling (0.8 / 0.8) and 1-SE rule.
#       4. Evaluation & decision calibration: Replaces IBM's naive symmetric
#          tau = 0.50 cutoff with probability-quality metrics (ROC-AUC, PR-AUC,
#          Brier score, log-loss) feeding downstream asymmetric UZS payoff
#          optimization (tau* ~ 0.205) and regional fairness audits.
# ==============================================================================

t_start_total <- proc.time()[["elapsed"]]

source("R/00_setup.R")

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(ranger)
  library(xgboost)
  library(pROC)
})

set.seed(UZ_PARAMS$GLOBAL_SEED)
n_threads <- max(1L, parallel::detectCores() - 1L)

cat("=== [03_ensembles_rf_xgb.R] Starting Stage 1B: Tier-2 Ensembles ===\n")
cat(sprintf("Detected cores: %d | Using threads: %d\n", parallel::detectCores(), n_threads))

# ------------------------------------------------------------------------------
# 1. Load Frozen Data Bundle (from Stage 0)
# ------------------------------------------------------------------------------
bundle_path <- file.path("artifacts", "data_bundle.rds")
if (!file.exists(bundle_path)) {
  stop("Missing frozen Stage 0 artifact: ", bundle_path)
}
data_bundle   <- readRDS(bundle_path)
train_df      <- data_bundle$train_df
test_df       <- data_bundle$test_df
cv_folds      <- data_bundle$cv_folds
linear_recipe <- data_bundle$linear_recipe
tree_recipe   <- data_bundle$tree_recipe

# Quosure safeguard: Stage 0 recipes reference `superseded_raw_cols` via
# step_rm(all_of(superseded_raw_cols)); bind it in global scope for prep().
superseded_raw_cols <- c("LoanAmount", "InstallmentPlans")

cat(sprintf(
  "Loaded data_bundle.rds: train = %d rows, test = %d rows, CV folds = %d\n",
  nrow(train_df), nrow(test_df), nrow(cv_folds)
))

# ------------------------------------------------------------------------------
# 2. Structured Transfer vs. Re-Tuning Specification Table
# ------------------------------------------------------------------------------
transfer_spec_table <- tibble::tribble(
  ~component, ~ibm_github_baseline, ~uzbek_tier2_adaptation, ~transfer_status, ~rationale,
  "Target Definition",
    "Binary Risk ('Risk' vs 'No Risk'), SparkML StringIndexer",
    "default_flag ('default' first level) + default_num (0/1)",
    "Transferred (Standardized)",
    "Preserves empirical default outcome while preventing yardstick/glm/pROC level inversion",
  "Core Underwriting Predictors",
    "20 raw German credit attributes (VectorAssembler)",
    "18 core IBM attributes retained; LoanAmount & InstallmentPlans superseded",
    "Transferred (Core 18)",
    "Retains bureau history, liquidity, tenure, collateral, and guarantor ('kafil') signal",
  "Domain Feature Calibration",
    "None (raw DM currency, no regional or regulatory features)",
    "Added UZS loan/income, 3-tier region, 36% APR DSTI, CBU 50% breach, BNPL, KATM thin-file",
    "Re-engineered for Uzbekistan",
    "Aligns underwriting matrix with CBU July 2024 DSTI cap, Uzum BNPL, and stat.uz regions",
  "Missing Data & Encoding",
    "No explicit MAR imputation; Spark OneHotEncoder",
    "In-recipe median/mode imputation, step_novel, step_unknown, one_hot=FALSE, step_zv",
    "Re-engineered (Leakage-Free)",
    "Handles realistic 2.5% thin-file MAR missingness and prevents rare-dummy NaN in CV folds",
  "Random Forest Capacity",
    "Untuned SparkML RF: numTrees=20, maxDepth=5, minInstancesPerNode=1",
    "Tuned Ranger RF: trees=500, CV-tuned mtry (4..18) x min_n (5..30), permutation VIP",
    "Re-tuned for Uzbekistan",
    "Eliminates shallow underfitting of 20-tree baseline and enables permutation VIP in Stage 2A",
  "Gradient Boosted Trees",
    "Not implemented in IBM baseline",
    "Tuned XGBoost (parsnip + xgboost v3.x): 24-pt CV over depth/lr/trees/min_n/gamma; subsample=0.8",
    "New Tier-2 Challenger",
    "Captures nonlinear DSTI x BNPL x liquidity interactions with L1/L2 + gamma regularization",
  "Model Selection Rule",
    "Single untuned fit; no resampling or complexity control",
    "5-fold stratified CV with both select_best() and parsimonious 1-SE rule (roc_auc)",
    "Re-tuned for Uzbekistan",
    "Guards against overfitting on 3,749 training loans while documenting bias-variance trade-off",
  "Decision & Evaluation Metrics",
    "ROC-AUC + naive symmetric tau = 0.50 cutoff",
    "ROC-AUC, PR-AUC, Brier score, Log-loss -> downstream UZS payoff tau* ~ 0.205",
    "Re-tuned for Uzbekistan",
    "Probability calibration is essential for asymmetric 7.95M UZS loss vs 2.05M UZS gain"
)

# ------------------------------------------------------------------------------
# 3. Common Evaluation Metric Set (event_level = "first" -> "default")
# ------------------------------------------------------------------------------
eval_metrics <- yardstick::metric_set(
  yardstick::roc_auc,
  yardstick::mn_log_loss,
  yardstick::brier_class,
  yardstick::pr_auc
)

ctrl_grid <- tune::control_grid(
  verbose   = FALSE,
  save_pred = FALSE,
  save_workflow = FALSE,
  event_level = "first"
)

# ==============================================================================
# 4. Model 3A: Tuned Random Forest ("Tuned_Ranger_RF")
# ==============================================================================
cat("\n--- [Model 3A] Tuning Random Forest (ranger, 500 trees, 15 grid points x 5 folds) ---\n")
t_rf_start <- proc.time()[["elapsed"]]

rf_spec <- parsnip::rand_forest(
  mtry  = tune::tune(),
  min_n = tune::tune(),
  trees = 500L
) |>
  parsnip::set_engine(
    "ranger",
    importance  = "permutation",
    num.threads = n_threads,
    seed        = UZ_PARAMS$GLOBAL_SEED
  ) |>
  parsnip::set_mode("classification")

rf_wf <- workflows::workflow() |>
  workflows::add_recipe(tree_recipe) |>
  workflows::add_model(rf_spec)

rf_grid <- tidyr::crossing(
  mtry  = c(4L, 7L, 10L, 14L, 18L),
  min_n = c(5L, 15L, 30L)
)

set.seed(UZ_PARAMS$GLOBAL_SEED)
rf_tune <- tune::tune_grid(
  rf_wf,
  resamples = cv_folds,
  grid      = rf_grid,
  metrics   = eval_metrics,
  control   = ctrl_grid
)

rf_cv_metrics <- tune::collect_metrics(rf_tune)

rf_best <- tune::select_best(rf_tune, metric = "roc_auc")
rf_1se  <- tune::select_by_one_std_err(
  rf_tune,
  metric = "roc_auc",
  dplyr::desc(min_n),
  mtry
)

rf_best_cv <- rf_cv_metrics |>
  dplyr::filter(.metric == "roc_auc", mtry == rf_best$mtry, min_n == rf_best$min_n)
rf_1se_cv <- rf_cv_metrics |>
  dplyr::filter(.metric == "roc_auc", mtry == rf_1se$mtry, min_n == rf_1se$min_n)

cat(sprintf(
  "  RF Best (CV ROC-AUC = %.4f +/- %.4f): mtry = %d, min_n = %d\n",
  rf_best_cv$mean[1], rf_best_cv$std_err[1], rf_best$mtry, rf_best$min_n
))
cat(sprintf(
  "  RF 1-SE (CV ROC-AUC = %.4f +/- %.4f): mtry = %d, min_n = %d\n",
  rf_1se_cv$mean[1], rf_1se_cv$std_err[1], rf_1se$mtry, rf_1se$min_n
))

# Finalize with parsimonious 1-SE hyperparameters and fit on full train_df
# (permutation importance remains active for vip::vip() in Stage 2A)
set.seed(UZ_PARAMS$GLOBAL_SEED)
rf_final_wf <- tune::finalize_workflow(rf_wf, rf_1se)
rf_fit      <- parsnip::fit(rf_final_wf, data = train_df)

t_rf_elapsed <- proc.time()[["elapsed"]] - t_rf_start
cat(sprintf("  [Model 3A] Completed in %.1f sec.\n", t_rf_elapsed))

# ==============================================================================
# 5. Model 3B: Transferred & Tuned Gradient Boosted Trees ("Tuned_XGBoost")
# ==============================================================================
cat("\n--- [Model 3B] Tuning XGBoost (parsnip + xgboost v3.x, 24 grid points x 5 folds) ---\n")
t_xgb_start <- proc.time()[["elapsed"]]

xgb_spec <- parsnip::boost_tree(
  trees          = tune::tune(),
  tree_depth     = tune::tune(),
  learn_rate     = tune::tune(),
  min_n          = tune::tune(),
  loss_reduction = tune::tune(),
  sample_size    = 0.8,
  mtry           = 0.8
) |>
  parsnip::set_engine(
    "xgboost",
    counts  = FALSE,
    nthread = n_threads
  ) |>
  parsnip::set_mode("classification")

xgb_wf <- workflows::workflow() |>
  workflows::add_recipe(linear_recipe) |>
  workflows::add_model(xgb_spec)

# Structured 24-point grid spanning all 12 (tree_depth x learn_rate) pairs
# across two complementary (trees, min_n, loss_reduction) regularization regimes:
#   Regime A (conservative/regularized): trees = 450, min_n = 20, loss_reduction = 1.0
#   Regime B (flexible/low-reg):         trees = 200, min_n =  5, loss_reduction = 0.0
xgb_regimes <- tibble::tibble(
  trees          = c(450L, 200L),
  min_n          = c(20L,  5L),
  loss_reduction = c(1.0,  0.0)
)

xgb_grid <- tidyr::crossing(
  tree_depth = c(3L, 5L, 7L),
  learn_rate = c(0.015, 0.04, 0.08, 0.15)
) |>
  tidyr::crossing(xgb_regimes)

stopifnot(nrow(xgb_grid) == 24L)

set.seed(UZ_PARAMS$GLOBAL_SEED)
xgb_tune <- tune::tune_grid(
  xgb_wf,
  resamples = cv_folds,
  grid      = xgb_grid,
  metrics   = eval_metrics,
  control   = ctrl_grid
)

xgb_cv_metrics <- tune::collect_metrics(xgb_tune)

xgb_best <- tune::select_best(xgb_tune, metric = "roc_auc")
xgb_1se  <- tune::select_by_one_std_err(
  xgb_tune,
  metric = "roc_auc",
  tree_depth,
  dplyr::desc(loss_reduction),
  trees
)

xgb_best_cv <- xgb_cv_metrics |>
  dplyr::filter(
    .metric        == "roc_auc",
    trees          == xgb_best$trees,
    tree_depth     == xgb_best$tree_depth,
    learn_rate     == xgb_best$learn_rate,
    min_n          == xgb_best$min_n,
    loss_reduction == xgb_best$loss_reduction
  )
xgb_1se_cv <- xgb_cv_metrics |>
  dplyr::filter(
    .metric        == "roc_auc",
    trees          == xgb_1se$trees,
    tree_depth     == xgb_1se$tree_depth,
    learn_rate     == xgb_1se$learn_rate,
    min_n          == xgb_1se$min_n,
    loss_reduction == xgb_1se$loss_reduction
  )

cat(sprintf(
  "  XGB Best (CV ROC-AUC = %.4f +/- %.4f): depth=%d, lr=%.3f, trees=%d, min_n=%d, gamma=%.1f\n",
  xgb_best_cv$mean[1], xgb_best_cv$std_err[1],
  xgb_best$tree_depth, xgb_best$learn_rate, xgb_best$trees, xgb_best$min_n, xgb_best$loss_reduction
))
cat(sprintf(
  "  XGB 1-SE (CV ROC-AUC = %.4f +/- %.4f): depth=%d, lr=%.3f, trees=%d, min_n=%d, gamma=%.1f\n",
  xgb_1se_cv$mean[1], xgb_1se_cv$std_err[1],
  xgb_1se$tree_depth, xgb_1se$learn_rate, xgb_1se$trees, xgb_1se$min_n, xgb_1se$loss_reduction
))

# Finalize with parsimonious 1-SE hyperparameters and fit on full train_df
set.seed(UZ_PARAMS$GLOBAL_SEED)
xgb_final_wf <- tune::finalize_workflow(xgb_wf, xgb_1se)
xgb_fit      <- parsnip::fit(xgb_final_wf, data = train_df)

t_xgb_elapsed <- proc.time()[["elapsed"]] - t_xgb_start
cat(sprintf("  [Model 3B] Completed in %.1f sec.\n", t_xgb_elapsed))

# ==============================================================================
# 6. Out-of-Sample Test Predictions & Verification
# ==============================================================================
cat("\n--- Generating Out-of-Sample Test Predictions ---\n")

build_pred_tbl <- function(fit_obj, model_label, new_data) {
  probs <- stats::predict(fit_obj, new_data = new_data, type = "prob")
  stopifnot(".pred_default" %in% names(probs))
  tibble::tibble(
    row_id          = new_data$row_id,
    model           = model_label,
    .pred_default   = as.numeric(probs$.pred_default),
    default_flag    = new_data$default_flag,
    default_num     = new_data$default_num,
    region          = new_data$region,
    loan_amount_uzs = new_data$loan_amount_uzs
  )
}

preds_rf  <- build_pred_tbl(rf_fit,  "Tuned_Ranger_RF", test_df)
preds_xgb <- build_pred_tbl(xgb_fit, "Tuned_XGBoost",   test_df)

preds_tier2 <- dplyr::bind_rows(preds_rf, preds_xgb)

# Strict contract assertions
expected_cols <- c(
  "row_id", "model", ".pred_default",
  "default_flag", "default_num", "region", "loan_amount_uzs"
)
stopifnot(identical(names(preds_tier2), expected_cols))
stopifnot(nrow(preds_tier2) == 2L * nrow(test_df))
stopifnot(sum(is.na(preds_tier2$.pred_default)) == 0L)
stopifnot(all(preds_tier2$.pred_default >= 0 & preds_tier2$.pred_default <= 1))

# Compute test metrics summary for immediate verification
test_summary <- preds_tier2 |>
  dplyr::group_by(model) |>
  dplyr::summarise(
    n            = dplyr::n(),
    roc_auc      = yardstick::roc_auc_vec(default_flag, .pred_default, event_level = "first"),
    pr_auc       = yardstick::pr_auc_vec(default_flag, .pred_default, event_level = "first"),
    brier_class  = yardstick::brier_class_vec(default_flag, .pred_default, event_level = "first"),
    mn_log_loss  = yardstick::mn_log_loss_vec(default_flag, .pred_default, event_level = "first"),
    delong_auc   = as.numeric(pROC::auc(make_roc_uz(default_flag, .pred_default))),
    mean_pred    = mean(.pred_default),
    .groups      = "drop"
  )

cat("\n--- Out-of-Sample Test Performance (Tier-2 Ensembles) ---\n")
print(test_summary)

# Downstream Stage 2A compatibility self-checks:
# 1) Permutation importance present in ranger engine
rf_engine <- workflows::extract_fit_engine(rf_fit)
stopifnot(!is.null(rf_engine$variable.importance))
stopifnot(length(rf_engine$variable.importance) > 0L)
cat(sprintf(
  "  [VERIFIED] ranger permutation importance active (%d features; top feature: %s)\n",
  length(rf_engine$variable.importance),
  names(sort(rf_engine$variable.importance, decreasing = TRUE))[1]
))

# 2) XGBoost engine & baked matrix compatible with shapviz
xgb_engine   <- workflows::extract_fit_engine(xgb_fit)
xgb_rec_prep <- workflows::extract_recipe(xgb_fit)
x_check      <- recipes::bake(xgb_rec_prep, recipes::has_role("predictor"),
                              new_data = head(test_df, 10), composition = "matrix")
stopifnot(is.matrix(x_check), nrow(x_check) == 10L, sum(is.na(x_check)) == 0L)
cat(sprintf(
  "  [VERIFIED] xgboost engine (%s) + baked matrix (%d x %d, 0 NAs) ready for shapviz\n",
  paste(class(xgb_engine), collapse = "/"), nrow(x_check), ncol(x_check)
))

# ==============================================================================
# 7. Save Frozen Stage 1B Artifacts
# ==============================================================================
models_tier2 <- list(
  rf_fit              = rf_fit,
  xgb_fit             = xgb_fit,
  rf_cv_metrics       = rf_cv_metrics,
  xgb_cv_metrics      = xgb_cv_metrics,
  rf_best             = rf_best,
  rf_1se              = rf_1se,
  xgb_best            = xgb_best,
  xgb_1se             = xgb_1se,
  rf_selection_rule   = "select_by_one_std_err(metric = 'roc_auc', desc(min_n), mtry)",
  xgb_selection_rule  = "select_by_one_std_err(metric = 'roc_auc', tree_depth, desc(loss_reduction), trees)",
  transfer_spec_table = transfer_spec_table,
  test_summary        = test_summary,
  timing_sec          = list(
    rf_sec    = round(t_rf_elapsed, 2),
    xgb_sec   = round(t_xgb_elapsed, 2),
    total_sec = round(proc.time()[["elapsed"]] - t_start_total, 2)
  )
)

models_path <- file.path("artifacts", "models_tier2.rds")
preds_path  <- file.path("artifacts", "preds_tier2.rds")

saveRDS(models_tier2, file = models_path)
saveRDS(preds_tier2,  file = preds_path)

t_total <- proc.time()[["elapsed"]] - t_start_total
cat(sprintf("\nSaved models_tier2.rds : %s (%.1f KB)\n", models_path, file.info(models_path)$size / 1024))
cat(sprintf("Saved preds_tier2.rds  : %s (%.1f KB)\n", preds_path,  file.info(preds_path)$size / 1024))
cat(sprintf("=== [03_ensembles_rf_xgb.R] Completed Successfully in %.1f sec ===\n", t_total))
