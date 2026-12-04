# ==============================================================================
# R/05_payoff_and_governance.R
# Stage 2B: Uzbekistan Asymmetric UZS Economic Payoff Optimization,
#           Macro Stress Testing & Regional Fairness / Governance Audit
#           (Parts D.2, E.4, F.2)
# ==============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(scales)
  library(patchwork)
})

source("R/00_setup.R")

cat("======================================================================\n")
cat(" Stage 2B: UZS Asymmetric Payoff Optimization & Governance Audit\n")
cat("======================================================================\n")

# 1. Load Frozen Upstream Artifacts --------------------------------------------
data_bundle <- readRDS("artifacts/data_bundle.rds")
preds_tier1 <- readRDS("artifacts/preds_tier1.rds")
preds_tier2 <- readRDS("artifacts/preds_tier2.rds")

test_df <- data_bundle$test_df
n_test  <- nrow(test_df)
cat(sprintf("Loaded test_df: n = %d (default rate = %.2f%%)\n",
            n_test, 100 * mean(test_df$default_num)))

preds_all <- bind_rows(preds_tier1, preds_tier2) %>%
  left_join(
    test_df %>%
      select(row_id, monthly_income_uzs, dsti_ratio, dsti_breach_50pct,
             bnpl_stacking, katm_thin_file),
    by = "row_id"
  )

# Sanity checks
stopifnot(
  nrow(preds_all) == n_test * 6L,
  all(!is.na(preds_all$.pred_default)),
  all(preds_all$.pred_default >= 0 & preds_all$.pred_default <= 1),
  all(!is.na(preds_all$dsti_breach_50pct))
)

# Standardized model ordering, publication labels, and colorblind-safe palette
model_levels <- c(
  "Untuned_GitHub_Baseline",
  "Pruned_CART_1SE",
  "Tuned_Ranger_RF",
  "Tuned_XGBoost",
  "Penalized_GLM_1SE",
  "Econometric_Logit"
)

model_labels <- c(
  "Untuned_GitHub_Baseline" = "M0: Untuned GitHub RF",
  "Econometric_Logit"       = "M1: Econometric Logit",
  "Penalized_GLM_1SE"       = "M2: Penalized GLM (1-SE)",
  "Pruned_CART_1SE"         = "M3: Pruned CART (1-SE)",
  "Tuned_Ranger_RF"         = "M4: Tuned Ranger RF",
  "Tuned_XGBoost"           = "M5: Tuned XGBoost"
)

model_palette <- c(
  "M0: Untuned GitHub RF"    = "#5C6B73",
  "M1: Econometric Logit"    = "#0B2D48",
  "M2: Penalized GLM (1-SE)" = "#56B4E9",
  "M3: Pruned CART (1-SE)"   = "#009E73",
  "M4: Tuned Ranger RF"      = "#7A5195",
  "M5: Tuned XGBoost"        = "#D55E00"
)

region_labels <- c(
  "Tashkent_City"  = "Tashkent City",
  "Samarkand"      = "Samarkand",
  "Fergana_Valley" = "Fergana Valley"
)

preds_all <- preds_all %>%
  mutate(
    model_label  = factor(model_labels[model], levels = unname(model_labels)),
    region_label = factor(region_labels[as.character(region)], levels = unname(region_labels))
  )

# 2. Uzbek Microloan Unit Economics & Stress Parameters ------------------------
UZS_PER_USD_BASE   <- UZ_PARAMS$UZS_PER_USD          # 12,030
UZS_PER_USD_STRESS <- UZ_PARAMS$UZS_PER_USD_STRESS   # 12,800

V_GOOD_BASE        <- UZ_PARAMS$V_GOOD_UZS           # +2,050,000 UZS
C_DEFAULT_BASE     <- UZ_PARAMS$C_DEFAULT_UZS        #  7,950,000 UZS
TAU_THEORY_BASE    <- UZ_PARAMS$TAU_STAR_THEORY      #  0.205

V_GOOD_STRESS      <- UZ_PARAMS$V_GOOD_STRESS_UZS    # +1,750,000 UZS
C_DEFAULT_STRESS   <- UZ_PARAMS$C_DEFAULT_STRESS_UZS #  8,950,000 UZS
TAU_THEORY_STRESS  <- UZ_PARAMS$TAU_STAR_STRESS      #  0.1635514 (~0.164)

# Loan-size-weighted proportional unit economics:
# Baseline: TN = +(22% NIM - 1.5% orig) = +0.205 * L; FN = -(75% LGD + 4.5% orig/coll) = -0.795 * L
# Stress:   TN = +(19% NIM - 1.5% orig) = +0.175 * L; FN = -(85% LGD + 4.5% orig/coll) = -0.895 * L
RATE_GOOD_BASE     <- 0.22 - 0.015   # +0.205
RATE_DEF_BASE      <- 0.75 + 0.045   #  0.795
RATE_GOOD_STRESS   <- 0.19 - 0.015   # +0.175
RATE_DEF_STRESS    <- 0.85 + 0.045   #  0.895

PORTFOLIO_N        <- 10000          # 10,000-applicant digital lender portfolio

# 3. Core Payoff Evaluation Helper ---------------------------------------------
eval_payoff_at_tau <- function(df, tau, v_good, c_default, fx_rate,
                               rate_good, rate_def, approve_all = FALSE) {
  n <- nrow(df)
  approved <- if (isTRUE(approve_all)) rep(TRUE, n) else (df$.pred_default < tau)
  y_def    <- df$default_num == 1L
  y_good   <- !y_def

  tn <- sum(approved & y_good)
  fn <- sum(approved & y_def)
  tp <- sum(!approved & y_def)
  fp <- sum(!approved & y_good)

  # (a) Fixed-ticket 10M UZS payoff per applicant
  total_uzs_fixed <- tn * v_good - fn * c_default
  e_pi_uzs_fixed  <- total_uzs_fixed / n
  e_pi_usd_fixed  <- e_pi_uzs_fixed / fx_rate

  # (b) Loan-size-weighted payoff per applicant
  payoff_vec_wt <- ifelse(
    approved,
    ifelse(y_good, df$loan_amount_uzs * rate_good, -df$loan_amount_uzs * rate_def),
    0
  )
  e_pi_uzs_wt <- mean(payoff_vec_wt)
  e_pi_usd_wt <- e_pi_uzs_wt / fx_rate

  n_app <- tn + fn
  tibble(
    tau                    = if (isTRUE(approve_all)) 1.0 else tau,
    n_applicants           = n,
    n_approved             = n_app,
    approval_rate          = n_app / n,
    tn                     = tn,
    fn                     = fn,
    tp                     = tp,
    fp                     = fp,
    approved_default_rate  = if (n_app > 0) fn / n_app else NA_real_,
    fpr_good_rejected      = if ((fp + tn) > 0) fp / (fp + tn) else NA_real_,
    tpr_default_caught     = if ((tp + fn) > 0) tp / (tp + fn) else NA_real_,
    # Fixed-ticket 10M UZS metrics
    e_pi_uzs               = e_pi_uzs_fixed,
    e_pi_uzs_m             = e_pi_uzs_fixed / 1e6,
    e_pi_usd               = e_pi_usd_fixed,
    port10k_uzs_bn         = (e_pi_uzs_fixed * PORTFOLIO_N) / 1e9,
    port10k_usd_k          = (e_pi_usd_fixed * PORTFOLIO_N) / 1e3,
    # Loan-size-weighted metrics
    e_pi_wt_uzs            = e_pi_uzs_wt,
    e_pi_wt_uzs_m          = e_pi_uzs_wt / 1e6,
    e_pi_wt_usd            = e_pi_usd_wt,
    port10k_wt_uzs_bn      = (e_pi_uzs_wt * PORTFOLIO_N) / 1e9,
    port10k_wt_usd_k       = (e_pi_usd_wt * PORTFOLIO_N) / 1e3
  )
}

sweep_model_curve <- function(df_model, tau_grid, regime_name,
                              v_good, c_default, fx_rate, rate_good, rate_def) {
  map_dfr(tau_grid, function(t_val) {
    eval_payoff_at_tau(df_model, tau = t_val, v_good = v_good, c_default = c_default,
                       fx_rate = fx_rate, rate_good = rate_good, rate_def = rate_def)
  }) %>%
    mutate(
      model       = df_model$model[1],
      model_label = df_model$model_label[1],
      regime      = regime_name,
      .before     = 1
    )
}

# 4. Sweep Probability Thresholds Across All 6 Models (Baseline & Stress) ------
tau_grid <- seq(0.01, 0.99, by = 0.005)
cat(sprintf("Sweeping %d threshold points [0.01 .. 0.99] x 6 models x 2 regimes...\n",
            length(tau_grid)))

preds_split <- split(preds_all, preds_all$model)

payoff_curve_base <- map_dfr(preds_split, function(df_m) {
  sweep_model_curve(
    df_m, tau_grid, "Baseline",
    v_good = V_GOOD_BASE, c_default = C_DEFAULT_BASE, fx_rate = UZS_PER_USD_BASE,
    rate_good = RATE_GOOD_BASE, rate_def = RATE_DEF_BASE
  )
})

payoff_curve_stress <- map_dfr(preds_split, function(df_m) {
  sweep_model_curve(
    df_m, tau_grid, "Stress",
    v_good = V_GOOD_STRESS, c_default = C_DEFAULT_STRESS, fx_rate = UZS_PER_USD_STRESS,
    rate_good = RATE_GOOD_STRESS, rate_def = RATE_DEF_STRESS
  )
})

payoff_curves_all <- bind_rows(payoff_curve_base, payoff_curve_stress)

# 5. Benchmark Reference Points (Approve All, Naive 0.50, Theory tau*, Emp tau*)
# Approve All (model-invariant on test_df)
approve_all_base <- eval_payoff_at_tau(
  preds_split[[1]], tau = 1.0,
  v_good = V_GOOD_BASE, c_default = C_DEFAULT_BASE, fx_rate = UZS_PER_USD_BASE,
  rate_good = RATE_GOOD_BASE, rate_def = RATE_DEF_BASE, approve_all = TRUE
) %>% mutate(regime = "Baseline", .before = 1)

approve_all_stress <- eval_payoff_at_tau(
  preds_split[[1]], tau = 1.0,
  v_good = V_GOOD_STRESS, c_default = C_DEFAULT_STRESS, fx_rate = UZS_PER_USD_STRESS,
  rate_good = RATE_GOOD_STRESS, rate_def = RATE_DEF_STRESS, approve_all = TRUE
) %>% mutate(regime = "Stress", .before = 1)

# Key policy points per model under Baseline
extract_policy_summary <- function(df_split, curve_df, regime_name,
                                   tau_theory, v_good, c_default, fx_rate,
                                   rate_good, rate_def, approve_all_row) {
  map_dfr(names(df_split), function(m_name) {
    df_m  <- df_split[[m_name]]
    c_m   <- curve_df %>% filter(model == m_name)

    # Empirical optimum (fixed-ticket)
    best_fixed <- c_m %>% slice_max(e_pi_uzs, n = 1, with_ties = FALSE)
    # Empirical optimum (loan-size-weighted)
    best_wt    <- c_m %>% slice_max(e_pi_wt_uzs, n = 1, with_ties = FALSE)

    # Exact evaluation at tau_theory and naive tau = 0.50
    at_theory <- eval_payoff_at_tau(df_m, tau_theory, v_good, c_default, fx_rate, rate_good, rate_def)
    at_naive  <- eval_payoff_at_tau(df_m, 0.50,       v_good, c_default, fx_rate, rate_good, rate_def)

    tibble(
      regime                   = regime_name,
      model                    = m_name,
      model_label              = as.character(df_m$model_label[1]),
      # Empirical optimum (fixed 10M UZS)
      tau_emp                  = best_fixed$tau,
      approval_rate_emp        = best_fixed$approval_rate,
      approved_def_rate_emp    = best_fixed$approved_default_rate,
      fpr_emp                  = best_fixed$fpr_good_rejected,
      e_pi_emp_uzs             = best_fixed$e_pi_uzs,
      e_pi_emp_usd             = best_fixed$e_pi_usd,
      port10k_emp_uzs_bn       = best_fixed$port10k_uzs_bn,
      port10k_emp_usd_k        = best_fixed$port10k_usd_k,
      # Theoretical optimum (tau*_theory)
      tau_theory               = tau_theory,
      approval_rate_theory     = at_theory$approval_rate,
      approved_def_rate_theory = at_theory$approved_default_rate,
      fpr_theory               = at_theory$fpr_good_rejected,
      e_pi_theory_uzs          = at_theory$e_pi_uzs,
      e_pi_theory_usd          = at_theory$e_pi_usd,
      port10k_theory_uzs_bn    = at_theory$port10k_uzs_bn,
      port10k_theory_usd_k     = at_theory$port10k_usd_k,
      # Naive tau = 0.50
      approval_rate_naive50    = at_naive$approval_rate,
      approved_def_rate_naive  = at_naive$approved_default_rate,
      e_pi_naive50_uzs         = at_naive$e_pi_uzs,
      e_pi_naive50_usd         = at_naive$e_pi_usd,
      port10k_naive50_uzs_bn   = at_naive$port10k_uzs_bn,
      port10k_naive50_usd_k    = at_naive$port10k_usd_k,
      # Uplifts (Empirical Optimal vs Naive 0.50 & vs Approve All)
      uplift_vs_naive50_uzs          = best_fixed$e_pi_uzs - at_naive$e_pi_uzs,
      uplift_vs_naive50_usd          = best_fixed$e_pi_usd - at_naive$e_pi_usd,
      uplift_vs_naive50_port10k_bn   = best_fixed$port10k_uzs_bn - at_naive$port10k_uzs_bn,
      uplift_vs_naive50_port10k_usdk = best_fixed$port10k_usd_k - at_naive$port10k_usd_k,
      uplift_vs_approve_all_uzs      = best_fixed$e_pi_uzs - approve_all_row$e_pi_uzs,
      uplift_vs_approve_all_usd      = best_fixed$e_pi_usd - approve_all_row$e_pi_usd,
      uplift_vs_approve_all_port10k_bn = best_fixed$port10k_uzs_bn - approve_all_row$port10k_uzs_bn,
      # Loan-size-weighted robustness check
      tau_emp_wt               = best_wt$tau,
      e_pi_wt_emp_uzs          = best_wt$e_pi_wt_uzs,
      e_pi_wt_emp_usd          = best_wt$e_pi_wt_usd,
      port10k_wt_emp_uzs_bn    = best_wt$port10k_wt_uzs_bn,
      port10k_wt_emp_usd_k     = best_wt$port10k_wt_usd_k,
      e_pi_wt_theory_uzs       = at_theory$e_pi_wt_uzs,
      e_pi_wt_naive50_uzs      = at_naive$e_pi_wt_uzs,
      uplift_wt_vs_naive50_uzs = best_wt$e_pi_wt_uzs - at_naive$e_pi_wt_uzs
    )
  })
}

summary_base <- extract_policy_summary(
  preds_split, payoff_curve_base, "Baseline",
  TAU_THEORY_BASE, V_GOOD_BASE, C_DEFAULT_BASE, UZS_PER_USD_BASE,
  RATE_GOOD_BASE, RATE_DEF_BASE, approve_all_base
)

# Add uplift vs Untuned_GitHub_Baseline (both at its naive 0.50 and its optimal tau*_emp)
gh_base_row <- summary_base %>% filter(model == "Untuned_GitHub_Baseline")
summary_base <- summary_base %>%
  mutate(
    uplift_vs_gh_opt_uzs           = e_pi_emp_uzs - gh_base_row$e_pi_emp_uzs,
    uplift_vs_gh_opt_usd           = e_pi_emp_usd - gh_base_row$e_pi_emp_usd,
    uplift_vs_gh_opt_port10k_bn    = port10k_emp_uzs_bn - gh_base_row$port10k_emp_uzs_bn,
    uplift_vs_gh_opt_port10k_usdk  = port10k_emp_usd_k - gh_base_row$port10k_emp_usd_k,
    uplift_vs_gh_naive_uzs         = e_pi_emp_uzs - gh_base_row$e_pi_naive50_uzs,
    uplift_vs_gh_naive_usd         = e_pi_emp_usd - gh_base_row$e_pi_naive50_usd,
    uplift_vs_gh_naive_port10k_bn  = port10k_emp_uzs_bn - gh_base_row$port10k_naive50_uzs_bn,
    uplift_vs_gh_naive_port10k_usdk = port10k_emp_usd_k - gh_base_row$port10k_naive50_usd_k
  ) %>%
  arrange(desc(e_pi_emp_uzs))

summary_stress <- extract_policy_summary(
  preds_split, payoff_curve_stress, "Stress",
  TAU_THEORY_STRESS, V_GOOD_STRESS, C_DEFAULT_STRESS, UZS_PER_USD_STRESS,
  RATE_GOOD_STRESS, RATE_DEF_STRESS, approve_all_stress
)

gh_stress_row <- summary_stress %>% filter(model == "Untuned_GitHub_Baseline")
summary_stress <- summary_stress %>%
  mutate(
    uplift_vs_gh_opt_uzs           = e_pi_emp_uzs - gh_stress_row$e_pi_emp_uzs,
    uplift_vs_gh_opt_usd           = e_pi_emp_usd - gh_stress_row$e_pi_emp_usd,
    uplift_vs_gh_opt_port10k_bn    = port10k_emp_uzs_bn - gh_stress_row$port10k_emp_uzs_bn,
    uplift_vs_gh_opt_port10k_usdk  = port10k_emp_usd_k - gh_stress_row$port10k_emp_usd_k,
    uplift_vs_gh_naive_uzs         = e_pi_emp_uzs - gh_stress_row$e_pi_naive50_uzs,
    uplift_vs_gh_naive_usd         = e_pi_emp_usd - gh_stress_row$e_pi_naive50_usd,
    uplift_vs_gh_naive_port10k_bn  = port10k_emp_uzs_bn - gh_stress_row$port10k_naive50_uzs_bn,
    uplift_vs_gh_naive_port10k_usdk = port10k_emp_usd_k - gh_stress_row$port10k_naive50_usd_k
  ) %>%
  arrange(desc(e_pi_emp_uzs))

# Identify economic champion under Baseline
champion_model       <- summary_base$model[1]
champion_model_label <- summary_base$model_label[1]
cat(sprintf("\n>>> Economic Champion (Baseline): %s (%s)\n",
            champion_model, champion_model_label))

# 6. Macro Stress Resilience Comparison Table ----------------------------------
# Also evaluate keeping static baseline tau*_theory = 0.205 during Stress
static_base_in_stress <- map_dfr(names(preds_split), function(m_name) {
  eval_payoff_at_tau(
    preds_split[[m_name]], tau = TAU_THEORY_BASE,
    v_good = V_GOOD_STRESS, c_default = C_DEFAULT_STRESS, fx_rate = UZS_PER_USD_STRESS,
    rate_good = RATE_GOOD_STRESS, rate_def = RATE_DEF_STRESS
  ) %>%
    transmute(
      model                         = m_name,
      e_pi_stress_static205_uzs     = e_pi_uzs,
      port10k_stress_static205_bn   = port10k_uzs_bn,
      approval_stress_static205     = approval_rate
    )
})

stress_comparison <- summary_base %>%
  select(
    model, model_label,
    tau_emp_base           = tau_emp,
    approval_base_emp      = approval_rate_emp,
    approval_base_theory   = approval_rate_theory,
    e_pi_base_emp_uzs      = e_pi_emp_uzs,
    e_pi_base_theory_uzs   = e_pi_theory_uzs,
    port10k_base_emp_bn    = port10k_emp_uzs_bn,
    port10k_base_theory_bn = port10k_theory_uzs_bn,
    port10k_base_emp_usdk  = port10k_emp_usd_k
  ) %>%
  left_join(
    summary_stress %>%
      select(
        model,
        tau_emp_stress           = tau_emp,
        approval_stress_emp      = approval_rate_emp,
        approval_stress_theory   = approval_rate_theory,
        e_pi_stress_emp_uzs      = e_pi_emp_uzs,
        e_pi_stress_theory_uzs   = e_pi_theory_uzs,
        port10k_stress_emp_bn    = port10k_emp_uzs_bn,
        port10k_stress_theory_bn = port10k_theory_uzs_bn,
        port10k_stress_emp_usdk  = port10k_emp_usd_k
      ),
    by = "model"
  ) %>%
  left_join(static_base_in_stress, by = "model") %>%
  mutate(
    delta_tau_emp                  = tau_emp_stress - tau_emp_base,
    approval_contraction_emp_pp    = (approval_stress_emp - approval_base_emp) * 100,
    approval_contraction_theory_pp = (approval_stress_theory - approval_base_theory) * 100,
    profit_retention_emp_pct       = 100 * (port10k_stress_emp_bn / port10k_base_emp_bn),
    profit_retention_theory_pct    = 100 * (port10k_stress_theory_bn / port10k_base_theory_bn),
    dynamic_recalibration_gain_bn  = port10k_stress_theory_bn - port10k_stress_static205_bn
  )

# 7. Regional Stratification & Fairness / Governance Audit (Part F.2) ----------
eval_regional_policy <- function(df_model, policy_name, tau_val,
                                 v_good, c_default, fx_rate,
                                 rate_good, rate_def, enforce_cbu_dsti = FALSE) {
  df_model %>%
    group_by(model, model_label, region, region_label) %>%
    group_modify(~ {
      n_reg    <- nrow(.x)
      app_ml   <- .x$.pred_default < tau_val
      app_used <- if (isTRUE(enforce_cbu_dsti)) (app_ml & (.x$dsti_breach_50pct == "no")) else app_ml

      y_def  <- .x$default_num == 1L
      y_good <- !y_def

      tn <- sum(app_used & y_good)
      fn <- sum(app_used & y_def)
      tp <- sum(!app_used & y_def)
      fp <- sum(!app_used & y_good)
      n_app <- tn + fn

      e_pi_uzs <- (tn * v_good - fn * c_default) / n_reg
      e_pi_wt  <- mean(ifelse(
        app_used,
        ifelse(y_good, .x$loan_amount_uzs * rate_good, -.x$loan_amount_uzs * rate_def),
        0
      ))

      tibble(
        policy                    = policy_name,
        tau                       = tau_val,
        cbu_dsti_filter           = enforce_cbu_dsti,
        n_applicants              = n_reg,
        base_default_rate         = mean(y_def),
        overall_dsti_compliant    = mean(.x$dsti_breach_50pct == "no"),
        n_approved                = n_app,
        approval_rate             = n_app / n_reg,
        approved_default_rate     = if (n_app > 0) fn / n_app else NA_real_,
        fpr_good_rejected         = if ((fp + tn) > 0) fp / (fp + tn) else NA_real_,
        tpr_default_caught        = if ((tp + fn) > 0) tp / (tp + fn) else NA_real_,
        approved_dsti_compliant   = if (n_app > 0) mean(.x$dsti_breach_50pct[app_used] == "no") else NA_real_,
        approved_dsti_breach_cnt  = if (n_app > 0) sum(.x$dsti_breach_50pct[app_used] == "yes") else 0L,
        e_pi_uzs                  = e_pi_uzs,
        e_pi_usd                  = e_pi_uzs / fx_rate,
        e_pi_wt_uzs               = e_pi_wt
      )
    }) %>%
    ungroup()
}

regional_audit_all <- map_dfr(preds_split, function(df_m) {
  bind_rows(
    eval_regional_policy(df_m, "Naive (tau = 0.50)", 0.50,
                         V_GOOD_BASE, C_DEFAULT_BASE, UZS_PER_USD_BASE,
                         RATE_GOOD_BASE, RATE_DEF_BASE, enforce_cbu_dsti = FALSE),
    eval_regional_policy(df_m, "Baseline Optimal (tau* = 0.205)", TAU_THEORY_BASE,
                         V_GOOD_BASE, C_DEFAULT_BASE, UZS_PER_USD_BASE,
                         RATE_GOOD_BASE, RATE_DEF_BASE, enforce_cbu_dsti = FALSE),
    eval_regional_policy(df_m, "Baseline + CBU 50% DSTI Cap", TAU_THEORY_BASE,
                         V_GOOD_BASE, C_DEFAULT_BASE, UZS_PER_USD_BASE,
                         RATE_GOOD_BASE, RATE_DEF_BASE, enforce_cbu_dsti = TRUE),
    eval_regional_policy(df_m, "Macro Stress (tau* = 0.164)", TAU_THEORY_STRESS,
                         V_GOOD_STRESS, C_DEFAULT_STRESS, UZS_PER_USD_STRESS,
                         RATE_GOOD_STRESS, RATE_DEF_STRESS, enforce_cbu_dsti = FALSE)
  )
})

regional_audit_champion <- regional_audit_all %>%
  filter(model == champion_model)

# Regional disparity summary (Tashkent City vs Fergana Valley gap) for champion
regional_disparity_champion <- regional_audit_champion %>%
  select(policy, region, approval_rate, fpr_good_rejected, approved_default_rate,
         approved_dsti_compliant, e_pi_uzs) %>%
  pivot_wider(
    names_from  = region,
    values_from = c(approval_rate, fpr_good_rejected, approved_default_rate,
                    approved_dsti_compliant, e_pi_uzs)
  ) %>%
  mutate(
    approval_gap_tash_ferg_pp = (approval_rate_Tashkent_City - approval_rate_Fergana_Valley) * 100,
    fpr_gap_ferg_tash_pp      = (fpr_good_rejected_Fergana_Valley - fpr_good_rejected_Tashkent_City) * 100
  )

# 8. Print Concise Console Summary ---------------------------------------------
cat("\n--- Approve-All Benchmark (tau = 1.0) ---\n")
cat(sprintf("Baseline: E[Pi] = %s (%s) per applicant | %.2fB UZS ($%.1fK) per 10k\n",
            format_uzs_m(approve_all_base$e_pi_uzs),
            format_usd(approve_all_base$e_pi_uzs, UZS_PER_USD_BASE),
            approve_all_base$port10k_uzs_bn, approve_all_base$port10k_usd_k))
cat(sprintf("Stress  : E[Pi] = %s (%s) per applicant | %.2fB UZS ($%.1fK) per 10k\n",
            format_uzs_m(approve_all_stress$e_pi_uzs),
            format_usd(approve_all_stress$e_pi_uzs, UZS_PER_USD_STRESS),
            approve_all_stress$port10k_uzs_bn, approve_all_stress$port10k_usd_k))

cat("\n--- Baseline Payoff Summary (Sorted by Empirical Optimal E[Pi]) ---\n")
print(
  summary_base %>%
    transmute(
      Model = model,
      tau_emp = sprintf("%.3f", tau_emp),
      App_Pct = sprintf("%.1f%%", 100 * approval_rate_emp),
      E_Pi_M = sprintf("%.3fM", e_pi_emp_uzs / 1e6),
      E_Pi_USD = sprintf("$%.2f", e_pi_emp_usd),
      Port10k_B = sprintf("%.2fB", port10k_emp_uzs_bn),
      Naive50_M = sprintf("%.3fM", e_pi_naive50_uzs / 1e6),
      Up_vs_50_M = sprintf("+%.3fM", uplift_vs_naive50_uzs / 1e6),
      Up_vs_GH_opt_M = sprintf("%+.3fM", uplift_vs_gh_opt_uzs / 1e6),
      Wt_Emp_M = sprintf("%.3fM", e_pi_wt_emp_uzs / 1e6)
    ),
  n = 10, width = 140
)

cat("\n--- Macro Stress Resilience Summary ---\n")
print(
  stress_comparison %>%
    transmute(
      Model = model,
      tau_base = sprintf("%.3f", tau_emp_base),
      tau_str  = sprintf("%.3f", tau_emp_stress),
      App_Base = sprintf("%.1f%%", 100 * approval_base_theory),
      App_Str  = sprintf("%.1f%%", 100 * approval_stress_theory),
      Port_Base_B = sprintf("%.2fB", port10k_base_theory_bn),
      Port_Str_B  = sprintf("%.2fB", port10k_stress_theory_bn),
      Retain_Pct  = sprintf("%.1f%%", profit_retention_theory_pct),
      Dyn_Gain_B  = sprintf("%+.2fB", dynamic_recalibration_gain_bn)
    ),
  n = 10, width = 140
)

cat(sprintf("\n--- Regional Governance Audit (%s) ---\n", champion_model))
print(
  regional_audit_champion %>%
    transmute(
      Policy = policy,
      Region = as.character(region),
      App_Pct = sprintf("%.1f%%", 100 * approval_rate),
      Def_App = sprintf("%.1f%%", 100 * approved_default_rate),
      FPR_Pct = sprintf("%.1f%%", 100 * fpr_good_rejected),
      DSTI_OK = sprintf("%.1f%%", 100 * approved_dsti_compliant),
      E_Pi_M  = sprintf("%.3fM", e_pi_uzs / 1e6)
    ),
  n = 20, width = 140
)

# 9. Figure 4: Uzbekistan Asymmetric UZS Economic Payoff Curve (Part E.4) ------
cat("\nRendering figures/fig04_uzs_economic_payoff.png (300 DPI)...\n")

champ_row <- summary_base %>% filter(model == champion_model)
gh_row    <- summary_base %>% filter(model == "Untuned_GitHub_Baseline")

# Empirical optimal points for all 6 models on Baseline curve
emp_opt_pts <- summary_base %>%
  mutate(
    model_label = factor(model_label, levels = unname(model_labels)),
    e_pi_emp_m  = e_pi_emp_uzs / 1e6
  )

# Primary y-axis is Million UZS; secondary y-axis is USD (1M UZS = 1e6 / 12030 = $83.1255)
uzs_m_to_usd <- 1e6 / UZS_PER_USD_BASE

callout_text <- sprintf(
  paste0(
    "Champion: %s\n",
    "Empirical tau* = %.3f | E[Pi] = +%.3fM UZS (+$%.2f/app)\n",
    "10k Portfolio = %.2fB UZS ($%.0fK)\n",
    "vs. Naive tau=0.50: +%.3fM UZS/app (+%.2fB UZS / 10k)\n",
    "vs. Untuned GitHub RF (opt): +%.3fM UZS/app (+%.2fB UZS / 10k)\n",
    "vs. Approve All (tau=1.0): +%.3fM UZS/app (+%.2fB UZS / 10k)"
  ),
  champ_row$model_label,
  champ_row$tau_emp,
  champ_row$e_pi_emp_uzs / 1e6,
  champ_row$e_pi_emp_usd,
  champ_row$port10k_emp_uzs_bn,
  champ_row$port10k_emp_usd_k,
  champ_row$uplift_vs_naive50_uzs / 1e6,
  champ_row$uplift_vs_naive50_port10k_bn,
  champ_row$uplift_vs_gh_opt_uzs / 1e6,
  champ_row$uplift_vs_gh_opt_port10k_bn,
  champ_row$uplift_vs_approve_all_uzs / 1e6,
  champ_row$uplift_vs_approve_all_port10k_bn
)

fig04 <- ggplot(
  payoff_curve_base,
  aes(x = tau, y = e_pi_uzs_m, color = model_label)
) +
  # Shaded value-destruction zone below break-even
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = 0,
           fill = "#FDECEC", alpha = 0.45) +
  # Break-even horizontal zero line
  geom_hline(yintercept = 0, color = "#8B1E1E", linewidth = 0.65, linetype = "solid") +
  # Theoretical Bayes-optimal cutoff tau* = 0.205
  geom_vline(xintercept = TAU_THEORY_BASE, color = "#0B2D48",
             linewidth = 0.75, linetype = "dashed") +
  # Naive classification threshold tau = 0.50
  geom_vline(xintercept = 0.50, color = "#5C6B73",
             linewidth = 0.70, linetype = "dotted") +
  # Payoff curves
  geom_line(aes(linewidth = ifelse(model == champion_model, 1.15, 0.75)), alpha = 0.92) +
  scale_linewidth_identity() +
  # Empirical optimum markers
  geom_point(
    data = emp_opt_pts,
    aes(x = tau_emp, y = e_pi_emp_m, fill = model_label),
    shape = 23, size = 3.2, color = "white", stroke = 0.7,
    show.legend = FALSE
  ) +
  # Vertical line labels
  annotate(
    "label", x = TAU_THEORY_BASE + 0.012, y = -1.25,
    label = "Bayes-Optimal\ntau* = 0.205",
    hjust = 0, vjust = 0.5, size = 3.0, fontface = "bold",
    color = "#0B2D48", fill = "white", linewidth = 0.3
  ) +
  annotate(
    "label", x = 0.512, y = -1.25,
    label = "Naive Cutoff\ntau = 0.500",
    hjust = 0, vjust = 0.5, size = 3.0, fontface = "bold",
    color = "#5C6B73", fill = "white", linewidth = 0.3
  ) +
  annotate(
    "text", x = 0.98, y = -0.08,
    label = "Break-even (E[Pi] = 0 UZS)",
    hjust = 1, vjust = 1, size = 2.9, fontface = "italic", color = "#8B1E1E"
  ) +
  # Net profit gain callout box
  annotate(
    "label", x = 0.555, y = 0.78,
    label = callout_text,
    hjust = 0, vjust = 1, size = 2.75, lineheight = 1.22,
    color = "#0B2D48", fill = "#F4F8FB", linewidth = 0.45,
    label.padding = unit(0.45, "lines")
  ) +
  scale_color_manual(values = model_palette, name = "Model") +
  scale_fill_manual(values = model_palette) +
  scale_x_continuous(
    limits = c(0, 1),
    breaks = seq(0, 1, by = 0.1),
    labels = number_format(accuracy = 0.1)
  ) +
  scale_y_continuous(
    name = "Expected Net Payoff per Applicant (Million UZS)",
    breaks = seq(-1.5, 1.0, by = 0.25),
    labels = function(x) sprintf("%+.2fM", x),
    sec.axis = sec_axis(
      transform = ~ . * uzs_m_to_usd,
      name = sprintf("Expected Net Payoff per Applicant (USD @ %s UZS/USD)",
                     format(UZS_PER_USD_BASE, big.mark = ",")),
      breaks = seq(-120, 80, by = 20),
      labels = function(x) ifelse(x >= 0, sprintf("+$%.0f", x), sprintf("-$%.0f", abs(x)))
    )
  ) +
  labs(
    title = "Uzbekistan Unsecured Microloan Asymmetric Economic Payoff Curve",
    subtitle = "Out-of-sample test set (n = 1,251) | Ticket L = 10M UZS ($831) | Repaid TN = +2.05M UZS vs. Default FN = -7.95M UZS (3.88:1 asymmetry)",
    x = expression(bold("Default Probability Approval Cutoff " * tau * " (Approve if " * hat(p)[default] < tau * ")")),
    caption = "Source: Authors' calculations on Uzbekistan-calibrated credit risk holdout (n = 1,251). Diamonds mark empirical profit-maximizing thresholds tau*_emp per model.\nApprove-All (tau = 1.0) yields -1.291M UZS (-$107.34) per applicant (-12.91B UZS per 10,000 applicants); shaded region denotes net value destruction."
  ) +
  theme_uz_credit(base_size = 11) +
  guides(color = guide_legend(nrow = 2, byrow = TRUE, override.aes = list(linewidth = 1.2)))

ggsave(
  filename = "figures/fig04_uzs_economic_payoff.png",
  plot     = fig04,
  width    = 11.5,
  height   = 6.8,
  dpi      = 300,
  bg       = "white"
)

# 10. Figure 5: Regional Fairness & Macro Stress Governance Audit (Part F.2) ---
cat("Rendering figures/fig05_regional_stress_audit.png (300 DPI)...\n")

# Panel (a): Regional Approval Rate & False Positive Rate (Baseline vs Stress)
panel_a_df <- regional_audit_champion %>%
  filter(policy %in% c("Baseline Optimal (tau* = 0.205)", "Macro Stress (tau* = 0.164)")) %>%
  mutate(
    Regime = factor(
      ifelse(str_detect(policy, "Baseline"),
             "Baseline (tau* = 0.205)",
             "Macro Stress (tau* = 0.164)"),
      levels = c("Baseline (tau* = 0.205)", "Macro Stress (tau* = 0.164)")
    )
  ) %>%
  select(region_label, Regime,
         `Approval Rate` = approval_rate,
         `FPR (Good Borrowers Rejected)` = fpr_good_rejected) %>%
  pivot_longer(
    cols = c(`Approval Rate`, `FPR (Good Borrowers Rejected)`),
    names_to = "Metric",
    values_to = "Rate"
  ) %>%
  mutate(
    Metric = factor(Metric, levels = c("Approval Rate", "FPR (Good Borrowers Rejected)"))
  )

p5_a <- ggplot(panel_a_df, aes(x = region_label, y = Rate, fill = Regime)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.92) +
  geom_text(
    aes(label = sprintf("%.1f%%", 100 * Rate)),
    position = position_dodge(width = 0.72),
    vjust = -0.4, size = 2.9, fontface = "bold", color = "#1B2A38"
  ) +
  facet_wrap(~ Metric, nrow = 1) +
  scale_fill_manual(
    values = c("Baseline (tau* = 0.205)" = "#0B2D48",
               "Macro Stress (tau* = 0.164)" = "#D55E00"),
    name = "Macro Regime"
  ) +
  scale_y_continuous(
    labels = percent_format(accuracy = 1),
    limits = c(0, 0.85),
    breaks = seq(0, 0.8, by = 0.2)
  ) +
  labs(
    title = "(a) Regional Credit Access & False Positive Rate",
    subtitle = sprintf("Champion model (%s): Baseline vs. +300 bps / 85%% LGD Stress", champion_model_label),
    x = NULL,
    y = "Share of Applicants / Good Borrowers"
  ) +
  theme_uz_credit(base_size = 10) +
  theme(
    axis.text.x = element_text(angle = 12, hjust = 0.85),
    legend.position = "bottom"
  )

# Panel (b): Portfolio Expected Payoff (Billion UZS per 10k) across all models
panel_b_df <- stress_comparison %>%
  select(
    model_label,
    `Baseline (tau* = 0.205)`     = port10k_base_theory_bn,
    `Macro Stress (tau* = 0.164)` = port10k_stress_theory_bn
  ) %>%
  pivot_longer(
    cols = c(`Baseline (tau* = 0.205)`, `Macro Stress (tau* = 0.164)`),
    names_to = "Regime",
    values_to = "Payoff_Bn"
  ) %>%
  mutate(
    model_label = fct_reorder(model_label, Payoff_Bn, .fun = max),
    Regime = factor(Regime, levels = c("Baseline (tau* = 0.205)", "Macro Stress (tau* = 0.164)"))
  )

p5_b <- ggplot(panel_b_df, aes(x = model_label, y = Payoff_Bn, fill = Regime)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.92) +
  geom_text(
    aes(label = sprintf("%.2fB", Payoff_Bn)),
    position = position_dodge(width = 0.72),
    hjust = -0.12, size = 2.85, fontface = "bold", color = "#1B2A38"
  ) +
  coord_flip() +
  scale_fill_manual(
    values = c("Baseline (tau* = 0.205)" = "#008080",
               "Macro Stress (tau* = 0.164)" = "#E69F00"),
    name = "Macro Regime"
  ) +
  scale_y_continuous(
    limits = c(0, max(panel_b_df$Payoff_Bn) * 1.24),
    labels = function(x) sprintf("%.1fB", x)
  ) +
  labs(
    title = "(b) 10,000-Applicant Portfolio Profit Resilience",
    subtitle = "Expected Net Payoff (Billion UZS) at Bayes-Optimal Cutoffs",
    x = NULL,
    y = "Expected Portfolio Net Payoff (Billion UZS / 10k Applicants)"
  ) +
  theme_uz_credit(base_size = 10) +
  theme(legend.position = "bottom")

fig05 <- (p5_a | p5_b) +
  plot_layout(widths = c(1.12, 1.0)) +
  plot_annotation(
    title = "Uzbekistan Credit Governance Audit: Regional Inclusion & Macro Stress Resilience",
    subtitle = "Baseline (12,030 UZS/USD, LGD 75%, NIM 22%) vs. Remittance & Funding Shock Stress (12,800 UZS/USD, LGD 85%, NIM 19%)",
    caption = "Source: Holdout test set (n = 1,251: Tashkent City n = 304, Samarkand n = 372, Fergana Valley n = 575). CBU 50% DSTI compliance audited across all approved cohorts.",
    theme = theme_uz_credit(base_size = 11) +
      theme(
        plot.title    = element_text(face = "bold", size = 13.5, color = "#0B2D48"),
        plot.subtitle = element_text(size = 10.5, color = "#3A4A58"),
        plot.caption  = element_text(size = 8.8, color = "#5C6B73", hjust = 0)
      )
  )

ggsave(
  filename = "figures/fig05_regional_stress_audit.png",
  plot     = fig05,
  width    = 13.2,
  height   = 6.4,
  dpi      = 300,
  bg       = "white"
)

# 11. Save Complete Artifacts Bundle -------------------------------------------
payoff_governance <- list(
  unit_economics = list(
    uzs_per_usd_base   = UZS_PER_USD_BASE,
    uzs_per_usd_stress = UZS_PER_USD_STRESS,
    v_good_base        = V_GOOD_BASE,
    c_default_base     = C_DEFAULT_BASE,
    tau_theory_base    = TAU_THEORY_BASE,
    v_good_stress      = V_GOOD_STRESS,
    c_default_stress   = C_DEFAULT_STRESS,
    tau_theory_stress  = TAU_THEORY_STRESS,
    rate_good_base     = RATE_GOOD_BASE,
    rate_def_base      = RATE_DEF_BASE,
    rate_good_stress   = RATE_GOOD_STRESS,
    rate_def_stress    = RATE_DEF_STRESS,
    portfolio_n        = PORTFOLIO_N
  ),
  champion_model              = champion_model,
  champion_model_label        = champion_model_label,
  approve_all_benchmarks      = bind_rows(approve_all_base, approve_all_stress),
  payoff_curve_base           = payoff_curve_base,
  payoff_curve_stress         = payoff_curve_stress,
  payoff_curves_all           = payoff_curves_all,
  summary_base                = summary_base,
  summary_stress              = summary_stress,
  stress_comparison           = stress_comparison,
  regional_audit_all          = regional_audit_all,
  regional_audit_champion     = regional_audit_champion,
  regional_disparity_champion = regional_disparity_champion
)

saveRDS(payoff_governance, "artifacts/payoff_governance.rds")

# Verify outputs
f_rds <- file.info("artifacts/payoff_governance.rds")$size
f_04  <- file.info("figures/fig04_uzs_economic_payoff.png")$size
f_05  <- file.info("figures/fig05_regional_stress_audit.png")$size

cat("\n======================================================================\n")
cat(sprintf("Saved artifacts/payoff_governance.rds      : %.1f KB\n", f_rds / 1024))
cat(sprintf("Saved figures/fig04_uzs_economic_payoff.png: %.1f KB\n", f_04 / 1024))
cat(sprintf("Saved figures/fig05_regional_stress_audit.png: %.1f KB\n", f_05 / 1024))
cat("======================================================================\n")

stopifnot(
  !is.na(f_rds) && f_rds > 10000,
  !is.na(f_04)  && f_04  > 50000,
  !is.na(f_05)  && f_05  > 50000
)
cat("[SUCCESS] Stage 2B completed cleanly.\n")
