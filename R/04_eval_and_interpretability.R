# ==============================================================================
# R/04_eval_and_interpretability.R
# Stage 2A: Out-of-Sample Evaluation, Statistical Optimality Proofs (DeLong &
# McNemar), Average Marginal Effects (Logit vs XGBoost), and Publication-Grade
# Figures (E.1 CV Tuning Optimality, E.2 ROC/PR/Calibration, E.3 VIP/SHAP/PDP)
#
# Inputs:
#   - artifacts/data_bundle.rds
#   - artifacts/models_tier1.rds, artifacts/preds_tier1.rds
#   - artifacts/models_tier2.rds, artifacts/preds_tier2.rds
# Outputs:
#   - artifacts/eval_summary.rds
#   - figures/fig01_cv_tuning_optimality.png
#   - figures/fig02_roc_pr_calibration.png
#   - figures/fig03_vip_pdp_shap.png
# ==============================================================================

t_start_stage2a <- proc.time()[["elapsed"]]

source("R/00_setup.R")

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(pROC)
  library(marginaleffects)
  library(vip)
  library(pdp)
  library(shapviz)
  library(patchwork)
  library(scales)
  library(ranger)
  library(xgboost)
  library(glmnet)
  library(rpart)
})

set.seed(UZ_PARAMS$GLOBAL_SEED)

cat("=== [04_eval_and_interpretability.R] Starting Stage 2A Evaluation & Interpretability ===\n")

# ------------------------------------------------------------------------------
# 1. Load Frozen Upstream Artifacts & Restore Recipe Quosure Variables
# ------------------------------------------------------------------------------
superseded_raw_cols <- c("LoanAmount", "InstallmentPlans")
uz_engineered_cols <- c(
  "region", "loan_amount_uzs", "monthly_income_uzs",
  "dsti_ratio", "dsti_breach_50pct", "bnpl_stacking", "katm_thin_file"
)

bundle       <- readRDS(file.path("artifacts", "data_bundle.rds"))
models_tier1 <- readRDS(file.path("artifacts", "models_tier1.rds"))
preds_tier1  <- readRDS(file.path("artifacts", "preds_tier1.rds"))
models_tier2 <- readRDS(file.path("artifacts", "models_tier2.rds"))
preds_tier2  <- readRDS(file.path("artifacts", "preds_tier2.rds"))

train_df <- bundle$train_df
test_df  <- bundle$test_df

stopifnot(levels(test_df$default_flag)[1] == "default")

# Bind all 6 models' out-of-sample test predictions (n = 1,251 per model)
preds_all <- dplyr::bind_rows(preds_tier1, preds_tier2) |>
  dplyr::arrange(model, row_id)

expected_models <- c(
  "Untuned_GitHub_Baseline",
  "Econometric_Logit",
  "Penalized_GLM_1SE",
  "Pruned_CART_1SE",
  "Tuned_Ranger_RF",
  "Tuned_XGBoost"
)
stopifnot(all(expected_models %in% unique(preds_all$model)))
stopifnot(nrow(preds_all) == 6L * nrow(test_df))
stopifnot(sum(is.na(preds_all$.pred_default)) == 0L)

# Standardized display labels & colorblind-safe Okabe-Ito palette for all 6 models
model_label_map <- c(
  "Untuned_GitHub_Baseline" = "M0: GitHub Untuned RF",
  "Econometric_Logit"       = "M1A: Econometric Logit",
  "Penalized_GLM_1SE"       = "M1B: Penalized GLM (1-SE)",
  "Pruned_CART_1SE"         = "M2: Pruned CART (1-SE)",
  "Tuned_Ranger_RF"         = "M3A: Tuned Ranger RF",
  "Tuned_XGBoost"           = "M3B: Tuned XGBoost"
)

model_color_map <- c(
  "M0: GitHub Untuned RF"     = "#5C6B73",
  "M1A: Econometric Logit"    = "#0B2D48",
  "M1B: Penalized GLM (1-SE)" = "#56B4E9",
  "M2: Pruned CART (1-SE)"    = "#009E73",
  "M3A: Tuned Ranger RF"      = "#7A5195",
  "M3B: Tuned XGBoost"        = "#D55E00"
)

preds_all <- preds_all |>
  dplyr::mutate(
    model_label = factor(unname(model_label_map[model]), levels = unname(model_label_map))
  )

tau_naive <- 0.50
tau_bayes <- UZ_PARAMS$TAU_STAR_THEORY  # 0.205
test_prevalence <- mean(test_df$default_num)

cat(sprintf(
  "Loaded %d predictions across 6 models (test n = %d, prevalence = %.2f%%, tau* = %.3f).\n",
  nrow(preds_all), nrow(test_df), 100 * test_prevalence, tau_bayes
))

# ------------------------------------------------------------------------------
# 2. Part D.1 — Out-of-Sample Metric Comparison Table
# ------------------------------------------------------------------------------
cat("\n--- [Part D.1] Computing Out-of-Sample Metrics (tau = 0.50 & tau* = 0.205) ---\n")

metrics_table <- preds_all |>
  dplyr::mutate(
    pred_class_50  = factor(ifelse(.pred_default >= tau_naive, "default", "repaid"),
                            levels = c("default", "repaid")),
    pred_class_205 = factor(ifelse(.pred_default >= tau_bayes, "default", "repaid"),
                            levels = c("default", "repaid"))
  ) |>
  dplyr::group_by(model, model_label) |>
  dplyr::summarise(
    n           = dplyr::n(),
    roc_auc     = yardstick::roc_auc_vec(default_flag, .pred_default, event_level = "first"),
    pr_auc      = yardstick::pr_auc_vec(default_flag, .pred_default, event_level = "first"),
    mn_log_loss = yardstick::mn_log_loss_vec(default_flag, .pred_default, event_level = "first"),
    brier_class = yardstick::brier_class_vec(default_flag, .pred_default, event_level = "first"),
    f1_tau50    = yardstick::f_meas_vec(default_flag, pred_class_50, event_level = "first"),
    mcc_tau50   = yardstick::mcc_vec(default_flag, pred_class_50),
    f1_tau205   = yardstick::f_meas_vec(default_flag, pred_class_205, event_level = "first"),
    mcc_tau205  = yardstick::mcc_vec(default_flag, pred_class_205),
    mean_pred   = mean(.pred_default),
    .groups     = "drop"
  ) |>
  dplyr::arrange(dplyr::desc(roc_auc))

stopifnot(sum(is.na(metrics_table)) == 0L)
print(metrics_table, width = 140)

# ------------------------------------------------------------------------------
# 3. Part D.2 — Formal Statistical Tests (Paired DeLong & McNemar)
# ------------------------------------------------------------------------------
cat("\n--- [Part D.2] Running Paired DeLong's & McNemar's Tests ---\n")

# Build row-aligned prediction list & locked pROC objects (levels = c("repaid", "default"), direction = "<")
preds_by_model <- split(preds_all, preds_all$model)
preds_by_model <- lapply(preds_by_model, function(df) dplyr::arrange(df, row_id))

# Verify strict row_id alignment across all 6 models
ref_row_ids <- preds_by_model[["Untuned_GitHub_Baseline"]]$row_id
for (m in expected_models) {
  stopifnot(identical(preds_by_model[[m]]$row_id, ref_row_ids))
}

roc_list <- lapply(preds_by_model, function(df) {
  make_roc_uz(df$default_flag, df$.pred_default)
})

delong_pairs <- tibble::tribble(
  ~comparison,                                  ~model_a,            ~model_b,
  "Tuned_XGBoost vs Untuned_GitHub_Baseline",   "Tuned_XGBoost",     "Untuned_GitHub_Baseline",
  "Econometric_Logit vs Untuned_GitHub_Baseline","Econometric_Logit","Untuned_GitHub_Baseline",
  "Tuned_Ranger_RF vs Untuned_GitHub_Baseline", "Tuned_Ranger_RF",   "Untuned_GitHub_Baseline",
  "Tuned_XGBoost vs Pruned_CART_1SE",           "Tuned_XGBoost",     "Pruned_CART_1SE",
  "Econometric_Logit vs Tuned_XGBoost",         "Econometric_Logit", "Tuned_XGBoost"
)

delong_tests <- purrr::pmap_dfr(delong_pairs, function(comparison, model_a, model_b) {
  roc_a <- roc_list[[model_a]]
  roc_b <- roc_list[[model_b]]
  rt <- pROC::roc.test(roc_a, roc_b, method = "delong", paired = TRUE)
  auc_a <- as.numeric(pROC::auc(roc_a))
  auc_b <- as.numeric(pROC::auc(roc_b))
  tibble::tibble(
    comparison     = comparison,
    model_a        = model_a,
    model_b        = model_b,
    auc_a          = auc_a,
    auc_b          = auc_b,
    delta_auc      = auc_a - auc_b,
    z_stat         = as.numeric(rt$statistic),
    p_value        = as.numeric(rt$p.value),
    ci_low         = as.numeric(rt$conf.int[1]),
    ci_high        = as.numeric(rt$conf.int[2]),
    significant_05 = as.numeric(rt$p.value) < 0.05
  )
})

stopifnot(sum(is.na(delong_tests)) == 0L)
cat("\nPaired DeLong's Test Results:\n")
print(delong_tests, width = 140)

# McNemar's Tests on hard classifications at tau = 0.205 and tau = 0.50
mcnemar_specs <- tidyr::crossing(
  tibble::tribble(
    ~comparison,                                   ~model_a,            ~model_b,
    "Tuned_XGBoost vs Untuned_GitHub_Baseline",    "Tuned_XGBoost",     "Untuned_GitHub_Baseline",
    "Econometric_Logit vs Untuned_GitHub_Baseline","Econometric_Logit", "Untuned_GitHub_Baseline"
  ),
  tau = c(tau_bayes, tau_naive)
)

mcnemar_tests <- purrr::pmap_dfr(mcnemar_specs, function(comparison, model_a, model_b, tau) {
  df_a <- preds_by_model[[model_a]]
  df_b <- preds_by_model[[model_b]]
  truth <- df_a$default_flag
  pred_a <- factor(ifelse(df_a$.pred_default >= tau, "default", "repaid"), levels = c("default", "repaid"))
  pred_b <- factor(ifelse(df_b$.pred_default >= tau, "default", "repaid"), levels = c("default", "repaid"))

  corr_a <- factor(pred_a == truth, levels = c(TRUE, FALSE))
  corr_b <- factor(pred_b == truth, levels = c(TRUE, FALSE))
  tab <- table(A = corr_a, B = corr_b)

  n10 <- as.integer(tab["TRUE", "FALSE"])  # A correct, B wrong
  n01 <- as.integer(tab["FALSE", "TRUE"])  # A wrong, B correct

  mc <- stats::mcnemar.test(tab, correct = TRUE)
  tibble::tibble(
    comparison    = comparison,
    model_a       = model_a,
    model_b       = model_b,
    tau           = tau,
    acc_a         = mean(pred_a == truth),
    acc_b         = mean(pred_b == truth),
    delta_acc     = mean(pred_a == truth) - mean(pred_b == truth),
    n10_a_correct = n10,
    n01_b_correct = n01,
    chi2_stat     = as.numeric(mc$statistic),
    p_value       = as.numeric(mc$p.value),
    significant_05 = as.numeric(mc$p.value) < 0.05
  )
})

stopifnot(sum(is.na(mcnemar_tests)) == 0L)
cat("\nMcNemar's Test Results (tau = 0.205 & tau = 0.50):\n")
print(mcnemar_tests, width = 140)

# ------------------------------------------------------------------------------
# 4. Part F.1 — Average Marginal Effects (AMEs): Logit vs Tuned XGBoost
# ------------------------------------------------------------------------------
cat("\n--- [Part F.1] Computing Average Marginal Effects (Logit vs XGBoost) ---\n")

logit_glm_fit <- models_tier1$logit_glm_fit
logit_test_df <- models_tier1$logit_test_df
rf_fit        <- models_tier2$rf_fit
xgb_fit       <- models_tier2$xgb_fit

key_ame_vars <- c(
  "dsti_ratio", "LoanDuration", "loan_amount_uzs", "monthly_income_uzs",
  "CheckingStatus", "CreditHistory", "region", "bnpl_stacking", "Age"
)

# 4A. Exact Delta-Method AMEs on Econometric_Logit
ame_logit_raw <- marginaleffects::avg_slopes(
  logit_glm_fit,
  newdata   = logit_test_df,
  variables = key_ame_vars,
  type      = "response"
)

ame_logit <- tibble::as_tibble(ame_logit_raw) |>
  dplyr::select(term, contrast, estimate, std.error, statistic, p.value, conf.low, conf.high) |>
  dplyr::mutate(
    sig_star = dplyr::case_when(
      p.value < 0.001 ~ "***",
      p.value < 0.01  ~ "**",
      p.value < 0.05  ~ "*",
      p.value < 0.10  ~ ".",
      TRUE            ~ ""
    )
  )

# 4B. Non-Linear Ensemble AMEs on Tuned_XGBoost (type = "prob", vcov = FALSE)
# Piecewise-constant tree ensembles exhibit step-function discontinuities at
# integer split thresholds under infinitesimal eps = 1e-4 finite differences;
# therefore we compute exact discrete average marginal comparisons over the same
# economically meaningful step sizes (+10 pp DSTI, +6 mo term, +1M UZS, +10 yr)
# and categorical reference contrasts for apples-to-apples Logit vs XGBoost contrast.
ame_xgb_raw <- marginaleffects::avg_comparisons(
  xgb_fit,
  newdata   = test_df,
  variables = list(
    dsti_ratio         = 0.10,
    LoanDuration       = 6,
    loan_amount_uzs    = 1e6,
    monthly_income_uzs = 1e6,
    Age                = 10,
    CheckingStatus     = "reference",
    CreditHistory      = "reference",
    region             = "reference",
    bnpl_stacking      = "reference"
  ),
  type = "prob",
  vcov = FALSE
) |>
  dplyr::filter(group == "default")

ame_xgb <- tibble::as_tibble(ame_xgb_raw) |>
  dplyr::mutate(
    # Align numeric contrast key with avg_slopes ("dY/dX") for clean joining
    join_contrast = ifelse(
      term %in% c("dsti_ratio", "LoanDuration", "loan_amount_uzs", "monthly_income_uzs", "Age"),
      "NUMERIC_STEP",
      as.character(contrast)
    )
  ) |>
  dplyr::select(term, join_contrast, xgb_step_estimate = estimate)

# Join Logit & XGBoost AMEs with interpretable economic unit scaling
# (e.g., +0.10 DSTI = +10 pp, +1M UZS loan/income, +6 months duration, +10 years age)
ame_scale_factor <- function(term_vec) {
  dplyr::case_when(
    term_vec == "dsti_ratio"         ~ 0.10,   # per +10 pp DSTI
    term_vec == "loan_amount_uzs"    ~ 1e6,    # per +1M UZS principal
    term_vec == "monthly_income_uzs" ~ 1e6,    # per +1M UZS monthly income
    term_vec == "LoanDuration"       ~ 6.0,    # per +6 months maturity
    term_vec == "Age"                ~ 10.0,   # per +10 years age
    TRUE                             ~ 1.0     # categorical contrast vs reference
  )
}

ame_unit_label <- function(term_vec, contrast_vec) {
  dplyr::case_when(
    term_vec == "dsti_ratio"         ~ "+10 pp DSTI",
    term_vec == "loan_amount_uzs"    ~ "+1M UZS Loan",
    term_vec == "monthly_income_uzs" ~ "+1M UZS Income",
    term_vec == "LoanDuration"       ~ "+6 Months Term",
    term_vec == "Age"                ~ "+10 Years Age",
    TRUE                             ~ as.character(contrast_vec)
  )
}

ame_comparison <- ame_logit |>
  dplyr::mutate(
    join_contrast = ifelse(
      term %in% c("dsti_ratio", "LoanDuration", "loan_amount_uzs", "monthly_income_uzs", "Age"),
      "NUMERIC_STEP",
      as.character(contrast)
    )
  ) |>
  dplyr::left_join(ame_xgb, by = c("term", "join_contrast")) |>
  dplyr::mutate(
    scale_mult              = ame_scale_factor(term),
    economic_unit           = ame_unit_label(term, contrast),
    logit_ame_pp            = 100 * estimate * scale_mult,
    logit_se_pp             = 100 * std.error * scale_mult,
    xgb_ame_pp              = 100 * xgb_step_estimate,
    diff_xgb_minus_logit_pp = xgb_ame_pp - logit_ame_pp
  ) |>
  dplyr::select(-join_contrast) |>
  dplyr::arrange(p.value)

stopifnot(sum(is.na(ame_logit$estimate)) == 0L)
stopifnot(sum(is.na(ame_xgb$xgb_step_estimate)) == 0L)
stopifnot(sum(is.na(ame_comparison$xgb_ame_pp)) == 0L)

cat("\nTop Socioeconomic AME Comparison (Econometric Logit vs Tuned XGBoost, in pp):\n")
print(
  ame_comparison |>
    dplyr::select(term, economic_unit, logit_ame_pp, logit_se_pp, statistic, p.value, sig_star, xgb_ame_pp),
  n = 25, width = 140
)

# ------------------------------------------------------------------------------
# 5. Part E.1 — Figure 1: CV Hyperparameter Tuning & 1-SE Optimality Proofs
#    figures/fig01_cv_tuning_optimality.png
# ------------------------------------------------------------------------------
cat("\n--- [Part E.1] Generating figures/fig01_cv_tuning_optimality.png ---\n")

# Panel A: Penalized GLM (Elastic-Net) CV ROC-AUC vs log10(penalty)
glmnet_cv <- models_tier1$glmnet_cv_metrics |>
  dplyr::filter(.metric == "roc_auc") |>
  dplyr::mutate(
    log10_penalty = log10(penalty),
    mixture_lbl   = factor(
      dplyr::case_when(
        mixture == 0   ~ "Ridge (alpha = 0.0)",
        mixture == 0.5 ~ "Elastic-Net (alpha = 0.5)",
        TRUE           ~ "Lasso (alpha = 1.0)"
      ),
      levels = c("Ridge (alpha = 0.0)", "Elastic-Net (alpha = 0.5)", "Lasso (alpha = 1.0)")
    )
  )

glmnet_max_row <- glmnet_cv |>
  dplyr::slice_max(mean, n = 1, with_ties = FALSE)
glmnet_1se_thresh <- glmnet_max_row$mean - glmnet_max_row$std_err
glmnet_1se_row <- glmnet_cv |>
  dplyr::filter(
    abs(penalty - models_tier1$glmnet_best_1se$penalty) < 1e-12,
    abs(mixture - models_tier1$glmnet_best_1se$mixture) < 1e-12
  ) |>
  dplyr::slice(1)

p_cv_glmnet <- ggplot(glmnet_cv, aes(x = log10_penalty, y = mean, color = mixture_lbl)) +
  geom_hline(yintercept = glmnet_1se_thresh, linetype = "dashed", color = "#5C6B73", linewidth = 0.55) +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err),
                width = 0.08, alpha = 0.45, linewidth = 0.4) +
  geom_line(linewidth = 0.85) +
  geom_point(size = 1.6) +
  geom_vline(xintercept = log10(models_tier1$glmnet_best_max$penalty),
             linetype = "dotted", color = "#0B2D48", linewidth = 0.7) +
  geom_vline(xintercept = log10(models_tier1$glmnet_best_1se$penalty),
             linetype = "solid", color = "#D55E00", linewidth = 0.8) +
  geom_point(data = glmnet_1se_row, aes(x = log10_penalty, y = mean),
             inherit.aes = FALSE, shape = 23, size = 3.5, fill = "#D55E00", color = "white", stroke = 0.9) +
  annotate("text",
           x = log10(models_tier1$glmnet_best_max$penalty) - 0.12,
           y = min(glmnet_cv$mean) + 0.004,
           label = sprintf("lambda_min\n(%.4f)", models_tier1$glmnet_best_max$penalty),
           hjust = 1, size = 2.8, color = "#0B2D48", fontface = "bold") +
  annotate("text",
           x = log10(models_tier1$glmnet_best_1se$penalty) - 0.12,
           y = min(glmnet_cv$mean) + 0.015,
           label = sprintf("lambda_1SE\n(%.2f, Ridge)", models_tier1$glmnet_best_1se$penalty),
           hjust = 1, size = 2.8, color = "#D55E00", fontface = "bold") +
  scale_color_manual(values = c("#0B2D48", "#56B4E9", "#009E73"), name = NULL) +
  labs(
    title    = "A. Penalized GLM (Elastic-Net)",
    subtitle = "5-fold CV ROC-AUC (+/- 1 SE) vs. log10(penalty)",
    x        = expression(log[10](lambda ~ "Penalty")),
    y        = "5-Fold CV ROC-AUC"
  ) +
  theme_uz_credit(base_size = 10) +
  theme(legend.position = "bottom", legend.box = "vertical")

# Panel B: Pruned CART (rpart) CV ROC-AUC vs log10(cp) at optimal min_n = 25
cart_opt_min_n <- models_tier1$cart_best_1se$min_n
cart_cv <- models_tier1$cart_cv_metrics |>
  dplyr::filter(.metric == "roc_auc", min_n == cart_opt_min_n) |>
  dplyr::mutate(
    log10_cp  = log10(cost_complexity),
    depth_lbl = factor(paste0("Depth = ", tree_depth), levels = c("Depth = 4", "Depth = 6", "Depth = 8"))
  )

cart_max_row <- models_tier1$cart_cv_metrics |>
  dplyr::filter(.metric == "roc_auc") |>
  dplyr::slice_max(mean, n = 1, with_ties = FALSE)
cart_1se_thresh <- cart_max_row$mean - cart_max_row$std_err
cart_1se_row <- cart_cv |>
  dplyr::filter(
    abs(cost_complexity - models_tier1$cart_best_1se$cost_complexity) < 1e-12,
    tree_depth == models_tier1$cart_best_1se$tree_depth
  ) |>
  dplyr::slice(1)

p_cv_cart <- ggplot(cart_cv, aes(x = log10_cp, y = mean, color = depth_lbl)) +
  geom_hline(yintercept = cart_1se_thresh, linetype = "dashed", color = "#5C6B73", linewidth = 0.55) +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err),
                width = 0.08, alpha = 0.40, linewidth = 0.4) +
  geom_line(linewidth = 0.85) +
  geom_point(size = 1.5) +
  geom_vline(xintercept = log10(models_tier1$cart_best_max$cost_complexity),
             linetype = "dotted", color = "#0B2D48", linewidth = 0.7) +
  geom_vline(xintercept = log10(models_tier1$cart_best_1se$cost_complexity),
             linetype = "solid", color = "#D55E00", linewidth = 0.8) +
  geom_point(data = cart_1se_row, aes(x = log10_cp, y = mean),
             inherit.aes = FALSE, shape = 23, size = 3.5, fill = "#D55E00", color = "white", stroke = 0.9) +
  annotate("text",
           x = -4.45,
           y = 0.705,
           label = sprintf("cp_1SE = %.4f\n(45 vs 616 leaves)", models_tier1$cart_best_1se$cost_complexity),
           hjust = 0, size = 2.8, color = "#D55E00", fontface = "bold") +
  scale_color_manual(values = c("#56B4E9", "#009E73", "#0B2D48"), name = NULL) +
  labs(
    title    = "B. Cost-Complexity Pruned CART",
    subtitle = sprintf("5-fold CV ROC-AUC (+/- 1 SE) at min_n = %d", cart_opt_min_n),
    x        = expression(log[10](cp ~ "Cost-Complexity")),
    y        = "5-Fold CV ROC-AUC"
  ) +
  theme_uz_credit(base_size = 10) +
  theme(legend.position = "bottom")

# Panel C: Tuned XGBoost CV ROC-AUC across learn_rate & tree_depth (regularized regime)
xgb_cv <- models_tier2$xgb_cv_metrics |>
  dplyr::filter(.metric == "roc_auc") |>
  dplyr::mutate(
    regime = ifelse(loss_reduction >= 1.0, "Regularized (450 trees, gamma=1)", "Flexible (200 trees, gamma=0)"),
    depth_lbl = factor(paste0("Depth = ", tree_depth), levels = c("Depth = 3", "Depth = 5", "Depth = 7"))
  )

xgb_reg_cv <- xgb_cv |>
  dplyr::filter(loss_reduction >= 1.0)

xgb_max_row <- xgb_cv |>
  dplyr::slice_max(mean, n = 1, with_ties = FALSE)
xgb_1se_thresh <- xgb_max_row$mean - xgb_max_row$std_err

xgb_1se_row <- xgb_reg_cv |>
  dplyr::filter(
    tree_depth == models_tier2$xgb_1se$tree_depth,
    abs(learn_rate - models_tier2$xgb_1se$learn_rate) < 1e-12
  ) |>
  dplyr::slice(1)

p_cv_xgb <- ggplot(xgb_reg_cv, aes(x = learn_rate, y = mean, color = depth_lbl)) +
  geom_hline(yintercept = xgb_1se_thresh, linetype = "dashed", color = "#5C6B73", linewidth = 0.55) +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err),
                width = 0.004, alpha = 0.55, linewidth = 0.45) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.2) +
  geom_point(data = xgb_1se_row, aes(x = learn_rate, y = mean),
             inherit.aes = FALSE, shape = 23, size = 3.8, fill = "#D55E00", color = "white", stroke = 0.9) +
  annotate("text",
           x = 0.045,
           y = 0.8415,
           label = sprintf("theta*_1SE: depth=%d, lr=%.3f\n(CV AUC = %.4f)",
                           xgb_1se_row$tree_depth, xgb_1se_row$learn_rate, xgb_1se_row$mean),
           hjust = 0, size = 2.8, color = "#D55E00", fontface = "bold") +
  scale_x_continuous(breaks = c(0.015, 0.04, 0.08, 0.15)) +
  scale_color_manual(values = c("#D55E00", "#0B2D48", "#7A5195"), name = NULL) +
  labs(
    title    = "C. Tuned XGBoost (Regularized Regime)",
    subtitle = "5-fold CV ROC-AUC (+/- 1 SE): 450 trees, min_n=20, gamma=1",
    x        = "Learning Rate (eta)",
    y        = "5-Fold CV ROC-AUC"
  ) +
  theme_uz_credit(base_size = 10) +
  theme(legend.position = "bottom")

fig01 <- (p_cv_glmnet | p_cv_cart | p_cv_xgb) +
  patchwork::plot_annotation(
    title    = "Cross-Validated Hyperparameter Optimization & 1-SE Parsimony Selection",
    subtitle = "5-fold stratified CV on Uzbekistan-calibrated training sample (n = 3,749); dashed line = 1-SE optimality bound; orange diamond = selected 1-SE model",
    caption  = "Source: Authors' calculations using tidymodels (glmnet, rpart, xgboost v3.x) on IBM-Uzbekistan credit risk dataset.",
    theme    = theme_uz_credit(base_size = 11)
  )

fig01_path <- file.path("figures", "fig01_cv_tuning_optimality.png")
ggsave(fig01_path, plot = fig01, width = 15.5, height = 5.8, dpi = 300, bg = "white")
cat(sprintf("Saved %s (%.1f KB)\n", fig01_path, file.info(fig01_path)$size / 1024))

# ------------------------------------------------------------------------------
# 6. Part E.2 — Figure 2: Overlaid ROC, Precision-Recall & Calibration Curves
#    figures/fig02_roc_pr_calibration.png
# ------------------------------------------------------------------------------
cat("\n--- [Part E.2] Generating figures/fig02_roc_pr_calibration.png ---\n")

# Legend labels enriched with exact Test ROC-AUC
auc_lookup <- metrics_table |>
  dplyr::mutate(
    roc_legend = sprintf("%s (AUC=%.3f)", as.character(model_label), roc_auc),
    pr_legend  = sprintf("%s (PR=%.3f)",  as.character(model_label), pr_auc)
  )

roc_curves_df <- preds_all |>
  dplyr::group_by(model, model_label) |>
  yardstick::roc_curve(truth = default_flag, .pred_default, event_level = "first") |>
  dplyr::ungroup()

pr_curves_df <- preds_all |>
  dplyr::group_by(model, model_label) |>
  yardstick::pr_curve(truth = default_flag, .pred_default, event_level = "first") |>
  dplyr::ungroup()

# Decile calibration reliability data
calibration_deciles <- preds_all |>
  dplyr::group_by(model, model_label) |>
  dplyr::mutate(decile = dplyr::ntile(.pred_default, 10)) |>
  dplyr::group_by(model, model_label, decile) |>
  dplyr::summarise(
    mean_pred = mean(.pred_default),
    obs_rate  = mean(default_num),
    n_bin     = dplyr::n(),
    .groups   = "drop"
  )

# Extract DeLong p-values for ROC callout
p_logit_base <- delong_tests$p_value[delong_tests$comparison == "Econometric_Logit vs Untuned_GitHub_Baseline"]
p_xgb_base   <- delong_tests$p_value[delong_tests$comparison == "Tuned_XGBoost vs Untuned_GitHub_Baseline"]
p_logit_xgb  <- delong_tests$p_value[delong_tests$comparison == "Econometric_Logit vs Tuned_XGBoost"]

fmt_p <- function(p) ifelse(p < 0.001, "< 0.001", sprintf("= %.3f", p))
delong_callout <- paste0(
  "Paired DeLong Tests:\n",
  "Logit vs Base: p ", fmt_p(p_logit_base), "\n",
  "XGB vs Base:   p ", fmt_p(p_xgb_base), "\n",
  "Logit vs XGB:  p ", fmt_p(p_logit_xgb)
)

p_roc <- ggplot(roc_curves_df, aes(x = 1 - specificity, y = sensitivity, color = model_label)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#8899A6", linewidth = 0.6) +
  geom_path(linewidth = 0.9, alpha = 0.92) +
  annotate("label", x = 0.98, y = 0.16, label = delong_callout,
           hjust = 1, vjust = 0, size = 2.75, fill = "#F8FAFC", color = "#0B2D48",
           linewidth = 0.35, family = "mono") +
  scale_color_manual(values = model_color_map, name = "Model") +
  coord_equal() +
  labs(
    title    = "A. Out-of-Sample ROC Curves",
    subtitle = "Hold-out test set (n = 1,251); positive class = default",
    x        = "False Positive Rate (1 - Specificity)",
    y        = "True Positive Rate (Sensitivity)"
  ) +
  theme_uz_credit(base_size = 10)

p_pr <- ggplot(pr_curves_df, aes(x = recall, y = precision, color = model_label)) +
  geom_hline(yintercept = test_prevalence, linetype = "dashed", color = "#8899A6", linewidth = 0.6) +
  geom_path(linewidth = 0.9, alpha = 0.92) +
  annotate("text", x = 0.05, y = test_prevalence + 0.035,
           label = sprintf("Prevalence baseline = %.1f%%", 100 * test_prevalence),
           hjust = 0, size = 2.9, color = "#5C6B73", fontface = "italic") +
  scale_color_manual(values = model_color_map, name = "Model") +
  scale_y_continuous(limits = c(0.25, 1.02)) +
  labs(
    title    = "B. Precision-Recall Curves",
    subtitle = "Evaluates default capture under 33.4% class prevalence",
    x        = "Recall (Default Capture Rate)",
    y        = "Precision (PPV)"
  ) +
  theme_uz_credit(base_size = 10)

p_cal <- ggplot(calibration_deciles, aes(x = mean_pred, y = obs_rate, color = model_label)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#8899A6", linewidth = 0.6) +
  geom_line(linewidth = 0.75, alpha = 0.85) +
  geom_point(size = 1.9, alpha = 0.9, show.legend = FALSE) +
  scale_color_manual(values = model_color_map, name = "Model") +
  coord_equal(xlim = c(0, 0.95), ylim = c(0, 0.95)) +
  labs(
    title    = "C. Decile Calibration Reliability",
    subtitle = "Mean predicted PD vs. realized default rate (10 deciles)",
    x        = "Mean Predicted Default Probability",
    y        = "Observed Default Frequency"
  ) +
  theme_uz_credit(base_size = 10)

fig02 <- (p_roc | p_pr | p_cal) +
  patchwork::plot_layout(guides = "collect") +
  patchwork::plot_annotation(
    title    = "Out-of-Sample Discrimination, Precision-Recall & Probability Calibration",
    subtitle = sprintf(
      "Hold-out test set (n = 1,251) | Top ROC-AUC: %s (%.4f) & %s (%.4f) vs. GitHub Baseline (%.4f)",
      as.character(metrics_table$model_label[1]), metrics_table$roc_auc[1],
      as.character(metrics_table$model_label[2]), metrics_table$roc_auc[2],
      metrics_table$roc_auc[metrics_table$model == "Untuned_GitHub_Baseline"]
    ),
    caption  = "Source: Authors' calculations on hold-out test sample (n = 1,251). All ROC curves use locked levels = c('repaid', 'default'), direction = '<'.",
    theme    = theme_uz_credit(base_size = 11) + theme(legend.position = "bottom")
  ) &
  theme(legend.position = "bottom")

fig02_path <- file.path("figures", "fig02_roc_pr_calibration.png")
ggsave(fig02_path, plot = fig02, width = 16, height = 6.2, dpi = 300, bg = "white")
cat(sprintf("Saved %s (%.1f KB)\n", fig02_path, file.info(fig02_path)$size / 1024))

# ------------------------------------------------------------------------------
# 7. Part E.3 — Figure 3: VIP (Ranger), SHAP Beeswarm (XGBoost) & PDP (Top 3)
#    figures/fig03_vip_pdp_shap.png
# ------------------------------------------------------------------------------
cat("\n--- [Part E.3] Computing VIP, SHAP (with Sign Guard) & PDPs ---\n")

# 7A. Ranger Permutation Feature Importance (Top 12)
vip_tbl <- vip::vi(workflows::extract_fit_parsnip(rf_fit)) |>
  dplyr::arrange(dplyr::desc(Importance)) |>
  dplyr::slice_head(n = 12) |>
  dplyr::mutate(
    Variable_clean = Variable |>
      stringr::str_replace_all("_", " ") |>
      stringr::str_replace("^CheckingStatus", "Checking:") |>
      stringr::str_replace("^CreditHistory", "History:") |>
      stringr::str_replace("^ExistingSavings", "Savings:") |>
      stringr::str_replace("^OwnsProperty", "Property:") |>
      stringr::str_replace("^EmploymentDuration", "Employment:") |>
      stringr::str_replace("^LoanPurpose", "Purpose:") |>
      stringr::str_replace("^bnpl stacking", "BNPL:") |>
      stringr::str_replace("^dsti ratio$", "DSTI Ratio (36% APR)") |>
      stringr::str_replace("^loan amount uzs$", "Loan Principal (UZS)") |>
      stringr::str_replace("^monthly income uzs$", "Monthly Income (UZS)") |>
      stringr::str_replace("^LoanDuration$", "Loan Duration (Months)") |>
      stringr::str_squish()
  )

p_vip <- ggplot(vip_tbl, aes(x = Importance, y = stats::reorder(Variable_clean, Importance))) +
  geom_col(fill = "#7A5195", width = 0.72, alpha = 0.90) +
  geom_text(aes(label = sprintf("%.4f", Importance)),
            hjust = -0.12, size = 2.8, color = "#1B2A38", fontface = "bold") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.18))) +
  labs(
    title    = "A. Ranger RF Permutation Importance",
    subtitle = "Top 12 drivers by mean decrease in permutation accuracy",
    x        = "Permutation Importance Score",
    y        = NULL
  ) +
  theme_uz_credit(base_size = 10)

# 7B. SHAP Beeswarm on Tuned_XGBoost with Strict Sign Guard (#5)
xgb_rec_prep <- workflows::extract_recipe(xgb_fit)
X_pred_mat   <- recipes::bake(xgb_rec_prep, recipes::has_role("predictor"),
                              new_data = test_df, composition = "matrix")
X_disp_df    <- recipes::bake(xgb_rec_prep, recipes::has_role("predictor"),
                              new_data = test_df)

sv_xgb <- shapviz::shapviz(
  workflows::extract_fit_engine(xgb_fit),
  X_pred = X_pred_mat,
  X      = X_disp_df
)

xgb_prob_test <- stats::predict(xgb_fit, new_data = test_df, type = "prob")$.pred_default
shap_cor_before <- stats::cor(rowSums(sv_xgb$S), xgb_prob_test)
shap_flipped <- FALSE

if (shap_cor_before < 0) {
  sv_xgb$S        <- -sv_xgb$S
  sv_xgb$baseline <- -sv_xgb$baseline
  shap_flipped    <- TRUE
}
shap_cor_after <- stats::cor(rowSums(sv_xgb$S), xgb_prob_test)
stopifnot(shap_cor_after > 0.90)

cat(sprintf(
  "  [SHAP Sign Guard] cor(sum(SHAP), P(default)) before = %.4f | flipped = %s | after = %.4f\n",
  shap_cor_before, shap_flipped, shap_cor_after
))

shap_top12 <- tibble::tibble(
  feature        = colnames(sv_xgb$S),
  mean_abs_shap  = colMeans(abs(sv_xgb$S)),
  mean_shap      = colMeans(sv_xgb$S)
) |>
  dplyr::arrange(dplyr::desc(mean_abs_shap)) |>
  dplyr::slice_head(n = 12)

p_shap <- shapviz::sv_importance(
  sv_xgb,
  kind         = "beeswarm",
  max_display  = 12,
  show_numbers = FALSE,
  alpha        = 0.55,
  size         = 1.2
) +
  scale_color_gradient(low = "#0B2D48", high = "#D55E00", name = "Feature\nValue") +
  labs(
    title    = "B. Tuned XGBoost SHAP Beeswarm (Test Set)",
    subtitle = "Positive SHAP value = higher predicted default risk (sign-verified)",
    x        = "SHAP Value (Impact on Log-Odds of Default)",
    y        = NULL
  ) +
  theme_uz_credit(base_size = 10) +
  theme(legend.position = "right")

# 7C. Partial Dependence Plots (pdp::partial with custom workflow wrapper)
# Top 3 numeric economic drivers: LoanDuration, dsti_ratio (with CBU 50% cap), loan_amount_uzs
# NOTE: pred.fun MUST return scalar mean() so pdp::partial() computes averaged 1D PDP (not ICE)!
pdp_pred_fun <- function(object, newdata) {
  mean(stats::predict(object, new_data = newdata, type = "prob")$.pred_default)
}

# Use full train_df as data.frame (3,749 rows) for exact marginal PDP averaging
train_df_plain <- as.data.frame(train_df)

compute_pdp_1d <- function(var_name, grid_vals) {
  grid_df <- data.frame(x = grid_vals)
  names(grid_df) <- var_name
  res <- pdp::partial(
    object     = xgb_fit,
    pred.var   = var_name,
    pred.grid  = grid_df,
    pred.fun   = pdp_pred_fun,
    train      = train_df_plain,
    plot       = FALSE
  )
  tibble::tibble(
    variable = var_name,
    x_value  = as.numeric(res[[var_name]]),
    yhat     = as.numeric(res$yhat)
  )
}

grid_duration <- seq(
  stats::quantile(train_df$LoanDuration, 0.02, na.rm = TRUE),
  stats::quantile(train_df$LoanDuration, 0.98, na.rm = TRUE),
  length.out = 25
)
grid_dsti <- seq(
  0.05,
  min(1.00, stats::quantile(train_df$dsti_ratio, 0.98, na.rm = TRUE)),
  length.out = 25
)
grid_loan <- seq(
  stats::quantile(train_df$loan_amount_uzs, 0.02, na.rm = TRUE),
  stats::quantile(train_df$loan_amount_uzs, 0.98, na.rm = TRUE),
  length.out = 25
)

pdp_duration <- compute_pdp_1d("LoanDuration", grid_duration)
pdp_dsti     <- compute_pdp_1d("dsti_ratio", grid_dsti)
pdp_loan     <- compute_pdp_1d("loan_amount_uzs", grid_loan)

pdp_data <- dplyr::bind_rows(pdp_duration, pdp_dsti, pdp_loan)
stopifnot(sum(is.na(pdp_data)) == 0L)

p_pdp_dur <- ggplot(pdp_duration, aes(x = x_value, y = yhat)) +
  geom_line(color = "#0B2D48", linewidth = 1.1) +
  geom_point(color = "#D55E00", size = 1.6) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  labs(
    title    = "C1. PDP: Loan Duration",
    subtitle = "Marginal P(Default) vs. maturity",
    x        = "Loan Duration (Months)",
    y        = "Predicted P(Default)"
  ) +
  theme_uz_credit(base_size = 10)

p_pdp_dsti <- ggplot(pdp_dsti, aes(x = x_value, y = yhat)) +
  geom_vline(xintercept = UZ_PARAMS$CBU_DSTI_CAP, linetype = "dashed", color = "#D55E00", linewidth = 0.85) +
  geom_line(color = "#0B2D48", linewidth = 1.1) +
  geom_point(color = "#009E73", size = 1.6) +
  annotate("text", x = UZ_PARAMS$CBU_DSTI_CAP - 0.02, y = max(pdp_dsti$yhat),
           label = "CBU 50%\nDSTI Cap", hjust = 1, vjust = 1,
           size = 2.9, color = "#D55E00", fontface = "bold") +
  scale_x_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  labs(
    title    = "C2. PDP: DSTI Ratio (36% APR)",
    subtitle = "CBU macroprudential 50% ceiling",
    x        = "Debt-Service-to-Income Ratio",
    y        = "Predicted P(Default)"
  ) +
  theme_uz_credit(base_size = 10)

p_pdp_loan <- ggplot(pdp_loan, aes(x = x_value / 1e6, y = yhat)) +
  geom_line(color = "#0B2D48", linewidth = 1.1) +
  geom_point(color = "#56B4E9", size = 1.6) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  labs(
    title    = "C3. PDP: Loan Principal (UZS)",
    subtitle = "Marginal P(Default) vs. ticket size",
    x        = "Loan Principal (Millions UZS)",
    y        = "Predicted P(Default)"
  ) +
  theme_uz_credit(base_size = 10)

fig03 <- (p_vip | p_shap) / (p_pdp_dur | p_pdp_dsti | p_pdp_loan) +
  patchwork::plot_layout(heights = c(1.25, 0.90)) +
  patchwork::plot_annotation(
    title    = "Model Interpretability: Permutation Importance, SHAP & Partial Dependence",
    subtitle = "Global feature attribution (Ranger RF VIP & XGBoost TreeSHAP) and 1D Partial Dependence across key Uzbekistan microlending risk drivers",
    caption  = "Source: Authors' calculations using vip (Ranger RF), shapviz (XGBoost TreeSHAP, n = 1,251), and pdp (XGBoost, n = 3,749). CBU DSTI cap = 50%.",
    theme    = theme_uz_credit(base_size = 11)
  )

fig03_path <- file.path("figures", "fig03_vip_pdp_shap.png")
ggsave(fig03_path, plot = fig03, width = 16, height = 10.2, dpi = 300, bg = "white")
cat(sprintf("Saved %s (%.1f KB)\n", fig03_path, file.info(fig03_path)$size / 1024))

# ------------------------------------------------------------------------------
# 8. Verify PNG Sizes & Save Frozen eval_summary.rds
# ------------------------------------------------------------------------------
fig_paths <- c(fig01_path, fig02_path, fig03_path)
fig_sizes_kb <- vapply(fig_paths, function(p) file.info(p)$size / 1024, numeric(1))

for (i in seq_along(fig_paths)) {
  if (!file.exists(fig_paths[i]) || is.na(fig_sizes_kb[i]) || fig_sizes_kb[i] <= 50) {
    stop("Figure verification failed for ", fig_paths[i], " (size KB = ", fig_sizes_kb[i], ")")
  }
}

eval_summary <- list(
  metrics_table       = metrics_table,
  delong_tests        = delong_tests,
  mcnemar_tests       = mcnemar_tests,
  ame_logit           = ame_logit,
  ame_xgb             = ame_xgb,
  ame_comparison      = ame_comparison,
  vip_top12           = vip_tbl,
  shap_top12          = shap_top12,
  shap_sign_check     = list(
    cor_before = shap_cor_before,
    flipped    = shap_flipped,
    cor_after  = shap_cor_after
  ),
  pdp_data            = pdp_data,
  calibration_deciles = calibration_deciles,
  figure_files        = tibble::tibble(
    path    = fig_paths,
    size_kb = round(fig_sizes_kb, 1)
  ),
  timing_sec          = round(proc.time()[["elapsed"]] - t_start_stage2a, 2)
)

eval_path <- file.path("artifacts", "eval_summary.rds")
saveRDS(eval_summary, file = eval_path)

cat(sprintf(
  "\nSaved %s (%.1f KB) | Total runtime: %.1f sec\n",
  eval_path, file.info(eval_path)$size / 1024, eval_summary$timing_sec
))
print(eval_summary$figure_files)
cat("=== [04_eval_and_interpretability.R] Completed Successfully ===\n")
