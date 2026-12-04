# ==============================================================================
# R/02_baselines_and_trees.R
# Stage 1A: Tier-1 Baselines, Regularization & Pruned CART
#   - Model 0  : Untuned_GitHub_Baseline (IBM SparkML 20-tree depth-5 RF replica)
#   - Model 1A : Econometric_Logit (Base stats::glm with factor predictors & tidy summary)
#   - Model 1B : Penalized_GLM_1SE (Elastic-Net glmnet via 5-fold CV + 1-SE rule + caret check)
#   - Model 2  : Pruned_CART_1SE (Cost-Complexity Pruned rpart via 5-fold CV + 1-SE rule)
# Outputs:
#   - artifacts/models_tier1.rds
#   - artifacts/preds_tier1.rds
# ==============================================================================

source("R/00_setup.R")

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(glmnet)
  library(rpart)
  library(ranger)
  library(caret)
  library(pROC)
})

set.seed(UZ_PARAMS$GLOBAL_SEED)

cat("=== [02_baselines_and_trees.R] Starting Stage 1A Tier-1 Modeling ===\n")

# ------------------------------------------------------------------------------
# 1. Load Frozen Stage 0 Data Bundle
# ------------------------------------------------------------------------------
bundle_path <- file.path("artifacts", "data_bundle.rds")
if (!file.exists(bundle_path)) {
  stop("Missing frozen data bundle at ", bundle_path, ". Run R/01_data_prep.R first.")
}
bundle <- readRDS(bundle_path)

train_df          <- bundle$train_df
test_df           <- bundle$test_df
cv_folds          <- bundle$cv_folds
linear_recipe     <- bundle$linear_recipe
tree_recipe       <- bundle$tree_recipe
raw_github_recipe <- bundle$raw_github_recipe
predictor_cols    <- bundle$predictor_cols

# Restore character vectors referenced by tidyselect quosures inside saved recipes
uz_engineered_cols <- c(
  "region", "loan_amount_uzs", "monthly_income_uzs",
  "dsti_ratio", "dsti_breach_50pct", "bnpl_stacking", "katm_thin_file"
)
superseded_raw_cols <- c("LoanAmount", "InstallmentPlans")

stopifnot(levels(train_df$default_flag)[1] == "default")
stopifnot(levels(test_df$default_flag)[1] == "default")

# Standardized tidymodels metric set (event_level = "first" -> "default")
tier1_metrics <- yardstick::metric_set(
  yardstick::roc_auc,
  yardstick::mn_log_loss,
  yardstick::brier_class,
  yardstick::pr_auc
)

# Helper to build standardized test prediction tibble
make_pred_tibble <- function(df, model_name, prob_default) {
  stopifnot(length(prob_default) == nrow(df))
  stopifnot(!any(is.na(prob_default)))
  stopifnot(all(prob_default >= 0 & prob_default <= 1))
  tibble(
    row_id          = df$row_id,
    model           = model_name,
    .pred_default   = as.numeric(prob_default),
    default_flag    = df$default_flag,
    default_num     = df$default_num,
    region          = df$region,
    loan_amount_uzs = df$loan_amount_uzs
  )
}

# ------------------------------------------------------------------------------
# 2. Model 0 — Untuned GitHub Baseline ("Untuned_GitHub_Baseline")
#    Faithful R transfer of IBM's SparkML RandomForestClassifier:
#    numTrees = 20, maxDepth = 5, minInstancesPerNode = 1 on raw 20 IBM features
# ------------------------------------------------------------------------------
cat("\n--- [Model 0] Fitting Untuned_GitHub_Baseline (IBM SparkML RF Transfer) ---\n")
set.seed(UZ_PARAMS$GLOBAL_SEED)

m0_spec <- parsnip::rand_forest(trees = 20, min_n = 1) |>
  parsnip::set_engine("ranger", max.depth = 5, seed = UZ_PARAMS$GLOBAL_SEED) |>
  parsnip::set_mode("classification")

m0_wf <- workflows::workflow() |>
  workflows::add_recipe(raw_github_recipe) |>
  workflows::add_model(m0_spec)

m0_github_fit <- parsnip::fit(m0_wf, data = train_df)

m0_test_prob <- predict(m0_github_fit, new_data = test_df, type = "prob")$.pred_default
preds_m0 <- make_pred_tibble(test_df, "Untuned_GitHub_Baseline", m0_test_prob)

m0_auc <- as.numeric(pROC::auc(make_roc_uz(test_df$default_flag, m0_test_prob)))
cat(sprintf("  [Model 0] Untuned_GitHub_Baseline Test ROC-AUC = %.4f\n", m0_auc))

# ------------------------------------------------------------------------------
# 3. Model 1A — Econometric Logit ("Econometric_Logit")
#    Base stats::glm(default_num ~ ..., family = binomial(link = "logit"))
#    Fitted on imputed factor predictors matching linear_recipe (reference-category
#    omission prevents Dummy Variable Trap; preserves clean factor terms for
#    marginaleffects::avg_slopes() exact delta-method SEs, z-stats, and p-values).
# ------------------------------------------------------------------------------
cat("\n--- [Model 1A] Fitting Econometric_Logit (Base stats::glm) ---\n")
set.seed(UZ_PARAMS$GLOBAL_SEED)

superseded_raw_cols <- c("LoanAmount", "InstallmentPlans")

logit_impute_rec <- recipes::recipe(default_flag ~ ., data = train_df) |>
  recipes::update_role(CustomerID, row_id, default_num, Risk, new_role = "id") |>
  recipes::step_rm(all_of(superseded_raw_cols)) |>
  recipes::step_impute_median(all_numeric_predictors()) |>
  recipes::step_impute_mode(all_nominal_predictors()) |>
  recipes::prep(training = train_df)

logit_train_df <- recipes::bake(logit_impute_rec, new_data = NULL) |>
  select(default_num, all_of(predictor_cols))

logit_test_df <- recipes::bake(logit_impute_rec, new_data = test_df) |>
  select(default_num, all_of(predictor_cols))

stopifnot(sum(is.na(logit_train_df)) == 0L)
stopifnot(sum(is.na(logit_test_df)) == 0L)

logit_glm_fit <- stats::glm(
  default_num ~ .,
  data   = logit_train_df,
  family = stats::binomial(link = "logit")
)

# Verify zero aliased coefficients (no Dummy Variable Trap)
n_aliased <- sum(is.na(stats::coef(logit_glm_fit)))
if (n_aliased > 0L) {
  stop("Aliased coefficients detected in Econometric_Logit: ", n_aliased)
}

logit_tidy_summary <- broom::tidy(logit_glm_fit, conf.int = FALSE, exponentiate = FALSE) |>
  mutate(
    conf.low         = estimate - 1.959964 * std.error,
    conf.high        = estimate + 1.959964 * std.error,
    odds_ratio       = exp(estimate),
    or_conf_low      = exp(conf.low),
    or_conf_high     = exp(conf.high),
    sig_star         = case_when(
      p.value < 0.001 ~ "***",
      p.value < 0.01  ~ "**",
      p.value < 0.05  ~ "*",
      p.value < 0.10  ~ ".",
      TRUE            ~ ""
    )
  ) |>
  arrange(p.value)

m1a_test_prob <- as.numeric(stats::predict(logit_glm_fit, newdata = logit_test_df, type = "response"))
preds_m1a <- make_pred_tibble(test_df, "Econometric_Logit", m1a_test_prob)

m1a_auc <- as.numeric(pROC::auc(make_roc_uz(test_df$default_flag, m1a_test_prob)))
cat(sprintf(
  "  [Model 1A] Econometric_Logit Test ROC-AUC = %.4f (df = %d, AIC = %.1f, aliased = %d)\n",
  m1a_auc, length(stats::coef(logit_glm_fit)), stats::AIC(logit_glm_fit), n_aliased
))

# ------------------------------------------------------------------------------
# 4. Model 1B — Penalized Elastic-Net GLM ("Penalized_GLM_1SE")
#    tidymodels logistic_reg(penalty = tune(), mixture = tune()) |> glmnet
#    5-fold stratified CV over 25 penalties x 3 mixtures + 1-SE selection rule
#    + caret::train() verification check
# ------------------------------------------------------------------------------
cat("\n--- [Model 1B] Tuning Penalized_GLM_1SE (Elastic-Net glmnet, 5-fold CV) ---\n")
set.seed(UZ_PARAMS$GLOBAL_SEED)

glmnet_spec <- parsnip::logistic_reg(penalty = tune::tune(), mixture = tune::tune()) |>
  parsnip::set_engine("glmnet") |>
  parsnip::set_mode("classification")

glmnet_wf <- workflows::workflow() |>
  workflows::add_recipe(linear_recipe) |>
  workflows::add_model(glmnet_spec)

glmnet_grid <- tidyr::crossing(
  penalty = 10^seq(-4, 0, length.out = 25),
  mixture = c(0, 0.5, 1.0)
)

glmnet_res <- tune::tune_grid(
  glmnet_wf,
  resamples = cv_folds,
  grid      = glmnet_grid,
  metrics   = tier1_metrics,
  control   = tune::control_grid(save_pred = FALSE, verbose = FALSE)
)

glmnet_cv_metrics <- tune::collect_metrics(glmnet_res)

# 1-SE Parsimonious Selection: simplest -> most complex (larger penalty, higher L1 mixture)
glmnet_best_1se <- tune::select_by_one_std_err(
  glmnet_res,
  metric = "roc_auc",
  desc(penalty),
  desc(mixture)
)
glmnet_best_max <- tune::select_best(glmnet_res, metric = "roc_auc")

cat(sprintf(
  "  [glmnet CV] Best ROC-AUC  : penalty = %.6f, mixture = %.2f\n",
  glmnet_best_max$penalty, glmnet_best_max$mixture
))
cat(sprintf(
  "  [glmnet CV] 1-SE Selected : penalty = %.6f, mixture = %.2f\n",
  glmnet_best_1se$penalty, glmnet_best_1se$mixture
))

glmnet_final_wf <- tune::finalize_workflow(glmnet_wf, glmnet_best_1se)
set.seed(UZ_PARAMS$GLOBAL_SEED)
glmnet_fit_1se <- parsnip::fit(glmnet_final_wf, data = train_df)

m1b_test_prob <- predict(glmnet_fit_1se, new_data = test_df, type = "prob")$.pred_default
preds_m1b <- make_pred_tibble(test_df, "Penalized_GLM_1SE", m1b_test_prob)

m1b_auc <- as.numeric(pROC::auc(make_roc_uz(test_df$default_flag, m1b_test_prob)))

# Count non-zero coefficients in the 1-SE glmnet fit
glmnet_coefs <- broom::tidy(glmnet_fit_1se) |>
  filter(term != "(Intercept)")
n_nonzero_glmnet <- sum(abs(glmnet_coefs$estimate) > 1e-8)

cat(sprintf(
  "  [Model 1B] Penalized_GLM_1SE Test ROC-AUC = %.4f (non-zero predictors = %d / %d)\n",
  m1b_auc, n_nonzero_glmnet, nrow(glmnet_coefs)
))

# Quick caret::train() glmnet cross-check (demonstrating caret interoperability)
cat("  Running caret::train() 5-fold CV glmnet verification...\n")
set.seed(UZ_PARAMS$GLOBAL_SEED)
prepped_lin_rec <- recipes::prep(linear_recipe, training = train_df)
x_train_caret   <- as.matrix(recipes::bake(prepped_lin_rec, recipes::has_role("predictor"), new_data = NULL))
y_train_caret   <- train_df$default_flag

caret_ctrl <- caret::trainControl(
  method          = "cv",
  number          = 5,
  classProbs      = TRUE,
  summaryFunction = caret::twoClassSummary,
  savePredictions = "none"
)

caret_grid <- expand.grid(
  alpha  = c(0, 0.5, 1.0),
  lambda = 10^seq(-4, -0.5, length.out = 10)
)

caret_glmnet_fit <- caret::train(
  x         = x_train_caret,
  y         = y_train_caret,
  method    = "glmnet",
  metric    = "ROC",
  trControl = caret_ctrl,
  tuneGrid  = caret_grid
)

caret_glmnet_check <- list(
  best_tune   = caret_glmnet_fit$bestTune,
  best_cv_roc = max(caret_glmnet_fit$results$ROC, na.rm = TRUE),
  results     = as_tibble(caret_glmnet_fit$results)
)
cat(sprintf(
  "  [caret check] Best CV ROC = %.4f (alpha = %.2f, lambda = %.6f)\n",
  caret_glmnet_check$best_cv_roc,
  caret_glmnet_check$best_tune$alpha,
  caret_glmnet_check$best_tune$lambda
))

# ------------------------------------------------------------------------------
# 5. Model 2 — Cost-Complexity Pruned CART ("Pruned_CART_1SE")
#    tidymodels decision_tree(cost_complexity, tree_depth, min_n) |> rpart
#    5-fold stratified CV over 25 cp x 3 depth x 2 min_n + 1-SE selection rule
# ------------------------------------------------------------------------------
cat("\n--- [Model 2] Tuning Pruned_CART_1SE (rpart, 5-fold CV) ---\n")
set.seed(UZ_PARAMS$GLOBAL_SEED)

cart_spec <- parsnip::decision_tree(
  cost_complexity = tune::tune(),
  tree_depth      = tune::tune(),
  min_n           = tune::tune()
) |>
  parsnip::set_engine("rpart", xval = 0L) |>
  parsnip::set_mode("classification")

cart_wf <- workflows::workflow() |>
  workflows::add_recipe(tree_recipe) |>
  workflows::add_model(cart_spec)

cart_grid <- tidyr::crossing(
  cost_complexity = 10^seq(-4.5, -1, length.out = 25),
  tree_depth      = c(4L, 6L, 8L),
  min_n           = c(10L, 25L)
)

cart_res <- tune::tune_grid(
  cart_wf,
  resamples = cv_folds,
  grid      = cart_grid,
  metrics   = tier1_metrics,
  control   = tune::control_grid(save_pred = FALSE, verbose = FALSE)
)

cart_cv_metrics <- tune::collect_metrics(cart_res)

# 1-SE Parsimonious Selection: simplest -> most complex (higher cp, shallower tree_depth)
cart_best_1se <- tune::select_by_one_std_err(
  cart_res,
  metric = "roc_auc",
  desc(cost_complexity),
  tree_depth
)
cart_best_max <- tune::select_best(cart_res, metric = "roc_auc")

cat(sprintf(
  "  [CART CV] Best ROC-AUC  : cp = %.6f, tree_depth = %d, min_n = %d\n",
  cart_best_max$cost_complexity, cart_best_max$tree_depth, cart_best_max$min_n
))
cat(sprintf(
  "  [CART CV] 1-SE Selected : cp = %.6f, tree_depth = %d, min_n = %d\n",
  cart_best_1se$cost_complexity, cart_best_1se$tree_depth, cart_best_1se$min_n
))

cart_final_wf <- tune::finalize_workflow(cart_wf, cart_best_1se)
set.seed(UZ_PARAMS$GLOBAL_SEED)
cart_fit_1se <- parsnip::fit(cart_final_wf, data = train_df)

# Also fit an unpruned reference tree for structural complexity comparison (nodes/splits)
cart_unpruned_spec <- parsnip::decision_tree(
  cost_complexity = 0,
  tree_depth      = 30L,
  min_n           = 2L
) |>
  parsnip::set_engine("rpart", xval = 0L) |>
  parsnip::set_mode("classification")

set.seed(UZ_PARAMS$GLOBAL_SEED)
cart_unpruned_fit <- workflows::workflow() |>
  workflows::add_recipe(tree_recipe) |>
  workflows::add_model(cart_unpruned_spec) |>
  parsnip::fit(data = train_df)

n_leaves_pruned   <- sum(workflows::extract_fit_engine(cart_fit_1se)$frame$var == "<leaf>")
n_leaves_unpruned <- sum(workflows::extract_fit_engine(cart_unpruned_fit)$frame$var == "<leaf>")

m2_test_prob <- predict(cart_fit_1se, new_data = test_df, type = "prob")$.pred_default
preds_m2 <- make_pred_tibble(test_df, "Pruned_CART_1SE", m2_test_prob)

m2_auc <- as.numeric(pROC::auc(make_roc_uz(test_df$default_flag, m2_test_prob)))
cat(sprintf(
  "  [Model 2] Pruned_CART_1SE Test ROC-AUC = %.4f (leaves: pruned = %d vs unpruned = %d)\n",
  m2_auc, n_leaves_pruned, n_leaves_unpruned
))

# ------------------------------------------------------------------------------
# 6. Combine Out-of-Sample Predictions & Compute Tier-1 Test Summary
# ------------------------------------------------------------------------------
preds_tier1 <- bind_rows(preds_m0, preds_m1a, preds_m1b, preds_m2)

# Strict contract checks
expected_cols <- c("row_id", "model", ".pred_default", "default_flag", "default_num", "region", "loan_amount_uzs")
stopifnot(identical(names(preds_tier1), expected_cols))
stopifnot(nrow(preds_tier1) == 4L * nrow(test_df))
stopifnot(sum(is.na(preds_tier1$.pred_default)) == 0L)

tier1_test_metrics <- preds_tier1 |>
  group_by(model) |>
  summarise(
    roc_auc     = yardstick::roc_auc_vec(default_flag, .pred_default, event_level = "first"),
    pr_auc      = yardstick::pr_auc_vec(default_flag, .pred_default, event_level = "first"),
    brier_class = yardstick::brier_class_vec(default_flag, .pred_default, event_level = "first"),
    mn_log_loss = yardstick::mn_log_loss_vec(default_flag, .pred_default, event_level = "first"),
    mean_pred   = mean(.pred_default),
    .groups     = "drop"
  ) |>
  arrange(desc(roc_auc))

cat("\n--- Tier-1 Out-of-Sample Test Performance Summary (n = ", nrow(test_df), ") ---\n", sep = "")
print(tier1_test_metrics)

# Assert all Tier-1 models achieve sensible ROC-AUC > 0.70
if (any(tier1_test_metrics$roc_auc <= 0.70)) {
  stop("One or more Tier-1 models fell below 0.70 ROC-AUC threshold!")
}

# ------------------------------------------------------------------------------
# 7. Save Frozen Tier-1 Artifacts
# ------------------------------------------------------------------------------
models_tier1 <- list(
  m0_github_fit       = m0_github_fit,
  logit_glm_fit       = logit_glm_fit,
  logit_tidy_summary  = logit_tidy_summary,
  logit_impute_rec    = logit_impute_rec,
  logit_test_df       = logit_test_df,
  glmnet_fit_1se      = glmnet_fit_1se,
  glmnet_cv_metrics   = glmnet_cv_metrics,
  glmnet_best_1se     = glmnet_best_1se,
  glmnet_best_max     = glmnet_best_max,
  glmnet_n_nonzero    = n_nonzero_glmnet,
  caret_glmnet_check  = caret_glmnet_check,
  cart_fit_1se        = cart_fit_1se,
  cart_unpruned_fit   = cart_unpruned_fit,
  cart_cv_metrics     = cart_cv_metrics,
  cart_best_1se       = cart_best_1se,
  cart_best_max       = cart_best_max,
  cart_n_leaves_1se   = n_leaves_pruned,
  cart_n_leaves_unpr  = n_leaves_unpruned,
  tier1_test_metrics  = tier1_test_metrics
)

models_path <- file.path("artifacts", "models_tier1.rds")
preds_path  <- file.path("artifacts", "preds_tier1.rds")

saveRDS(models_tier1, file = models_path)
saveRDS(preds_tier1,  file = preds_path)

cat(sprintf("\nSaved models_tier1 : %s (%.1f KB)\n", models_path, file.info(models_path)$size / 1024))
cat(sprintf("Saved preds_tier1  : %s (%.1f KB)\n", preds_path,  file.info(preds_path)$size / 1024))
cat("=== [02_baselines_and_trees.R] Completed Successfully ===\n")
