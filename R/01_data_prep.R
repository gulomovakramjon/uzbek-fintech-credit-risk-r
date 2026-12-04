# ==============================================================================
# R/01_data_prep.R
# Stage 0: Automated IBM Credit Risk Benchmark Ingestion, Uzbekistan Domain
# Calibration, Realistic MAR Missingness, Outlier & VIF Diagnostics, Leakage-
# Free Recipes, Stratified 75/25 Split & 5-Fold CV, and data_bundle.rds Export
# ==============================================================================

source("R/00_setup.R")

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(car)
})

set.seed(UZ_PARAMS$GLOBAL_SEED)

cat("=== [01_data_prep.R] Starting Stage 0 Data Pipeline ===\n")

# ------------------------------------------------------------------------------
# 1. Automated Raw Benchmark Download (IBM Apache-2.0 Credit Risk Dataset)
# ------------------------------------------------------------------------------
ibm_url  <- "https://raw.githubusercontent.com/IBM/predict-credit-risk-with-jupyter-on-cloud-pak-for-data/main/data/german_credit_data.csv"
raw_path <- file.path("data", "raw_german_credit_ibm.csv")

if (!file.exists(raw_path) || file.info(raw_path)$size < 10000) {
  cat("Downloading IBM German Credit benchmark from GitHub...\n")
  dl_ok <- tryCatch({
    utils::download.file(ibm_url, destfile = raw_path, mode = "wb", quiet = TRUE)
    TRUE
  }, error = function(e) {
    warning("Online download failed: ", conditionMessage(e))
    FALSE
  })
  if (!dl_ok && !file.exists(raw_path)) {
    stop("Failed to download IBM CSV and no local cache exists at ", raw_path)
  }
} else {
  cat("Using cached raw IBM CSV:", raw_path, "\n")
}

raw_df <- readr::read_csv(raw_path, show_col_types = FALSE)

# Ensure Column 1 is explicitly named CustomerID (UUID string)
if (!("CustomerID" %in% names(raw_df))) {
  if (names(raw_df)[1] %in% c("...1", "X1", "id", "ID")) {
    names(raw_df)[1] <- "CustomerID"
  } else {
    raw_df <- raw_df |>
      mutate(CustomerID = sprintf("UZ-IBM-%05d", row_number()), .before = 1)
  }
}
raw_df <- raw_df |>
  mutate(CustomerID = as.character(CustomerID))

cat(sprintf("Loaded raw IBM dataset: %d rows x %d columns.\n", nrow(raw_df), ncol(raw_df)))
cat("Raw columns:", paste(names(raw_df), collapse = ", "), "\n")

# Identify the exact 20 raw IBM predictor columns (excluding CustomerID and Risk)
raw_predictor_cols <- setdiff(names(raw_df), c("CustomerID", "Risk"))
stopifnot("Risk" %in% names(raw_df))
stopifnot(length(raw_predictor_cols) >= 19)

# ------------------------------------------------------------------------------
# 2. Uzbekistan Macroeconomic & Fintech Domain Calibration (#6)
# ------------------------------------------------------------------------------
# Preserve the true empirical IBM Risk target relationship while calibrating
# realistic Uzbekistan regional, UZS-denominated, CBU DSTI, BNPL, and KATM features.

set.seed(UZ_PARAMS$GLOBAL_SEED)

# Regional assignment driven purely by observable credit/liquidity proxies
# (NEVER using Risk) so Tashkent_City (~25%), Samarkand (~30%), Fergana_Valley (~45%)
# reflect real stat.uz urban-rural income, liquidity, and repayment gradients.
urban_score <- with(raw_df, {
  (InstallmentPlans == "none") * 0.45 +
    (CheckingStatus == "no_checking") * 0.45 +
    (CreditHistory %in% c("all_credits_paid_back", "credits_paid_to_date")) * 0.35 -
    0.025 * scale(LoanDuration)[, 1] -
    0.20 * scale(InstallmentPercent)[, 1] +
    rnorm(nrow(raw_df), mean = 0, sd = 1.60)
})

# Exact quantile thresholds to achieve ~45% Fergana_Valley, ~30% Samarkand, ~25% Tashkent_City
q_cuts <- stats::quantile(urban_score, probs = c(0.45, 0.75), names = FALSE)

region_vec <- case_when(
  urban_score >= q_cuts[2] ~ "Tashkent_City",
  urban_score >= q_cuts[1] ~ "Samarkand",
  TRUE                     ~ "Fergana_Valley"
)

# Monthly annuity rate at 36% APR (UZ_PARAMS$FINTECH_APR)
r_month <- UZ_PARAMS$FINTECH_APR / 12
median_ibm_loan <- stats::median(raw_df$LoanAmount, na.rm = TRUE)

uz_df <- raw_df |>
  mutate(
    row_id = row_number(),

    # Dual Target Contract (#5)
    # 1) default_flag: event_level = "first" ("default") for tidymodels & yardstick
    default_flag = factor(
      ifelse(Risk == "Risk", "default", "repaid"),
      levels = c("default", "repaid")
    ),
    # 2) default_num: 0L/1L for base glm() and UZS expected-payoff algebra
    #    (assigned role = "id" in all recipes so it NEVER enters predictors X!)
    default_num = as.integer(default_flag == "default"),

    # Uzbekistan 3-tier regional stratum (stat.uz 2024-2025)
    region = factor(region_vec, levels = UZ_PARAMS$REGION_LEVELS),
    region_income_mult = unname(UZ_PARAMS$REGION_INCOME_MULT[as.character(region)]),

    # Calibrated UZS Microloan Principal (~10M UZS median, clipped to CBU [1.5M, 100M])
    loan_amount_uzs = pmin(
      pmax(
        round(LoanAmount * (UZ_PARAMS$LOAN_TICKET_UZS / median_ibm_loan), -4),
        UZ_PARAMS$CBU_MIN_MICROLOAN_UZS
      ),
      UZ_PARAMS$CBU_MAX_MICROLOAN_UZS
    ),

    # Calibrated Monthly Income in UZS (stat.uz regional multiplier x Job x Age x log-normal noise)
    job_mult = case_when(
      Job == "management_self-employed" ~ 1.50,
      Job == "skilled"                  ~ 1.05,
      Job == "unskilled"                ~ 0.80,
      TRUE                              ~ 0.58
    ),
    age_mult = 0.85 + 0.008 * pmin(pmax(Age - 20, 0), 35),
    monthly_income_uzs = pmax(
      round(
        UZ_PARAMS$NATL_BASE_INCOME_UZS * region_income_mult * job_mult * age_mult *
          exp(rnorm(n(), mean = 0, sd = 0.18)),
        -4
      ),
      1800000
    ),

    # Amortized Monthly Loan Payment at 36% APR
    n_months = pmax(as.numeric(LoanDuration), 1),
    monthly_payment_uzs = loan_amount_uzs *
      (r_month * (1 + r_month)^n_months) / ((1 + r_month)^n_months - 1),

    # Total Debt-Service-to-Income (DSTI) Ratio: new amortized loan + existing burden proxy
    dsti_ratio = pmin(
      (monthly_payment_uzs / monthly_income_uzs) +
        0.025 * pmax(InstallmentPercent - 1, 0) +
        0.035 * pmax(ExistingCreditsCount - 1, 0),
      2.50
    ),

    # CBU 50% DSTI Regulatory Cap Breach Indicator (effective July 2024)
    dsti_breach_50pct = factor(
      ifelse(dsti_ratio > UZ_PARAMS$CBU_DSTI_CAP, "yes", "no"),
      levels = c("no", "yes")
    ),

    # Uzum Nasiya / Payme Nasiya BNPL Retail Installment Stacking (from InstallmentPlans)
    bnpl_stacking = factor(
      case_when(
        InstallmentPlans == "stores" ~ "bnpl_retail",
        InstallmentPlans == "bank"   ~ "bank_installment",
        TRUE                         ~ "none"
      ),
      levels = c("none", "bnpl_retail", "bank_installment")
    ),

    # KATM Credit Bureau Thin-File Indicator (limited formal bureau / card footprint)
    katm_thin_file = factor(
      ifelse(
        CreditHistory %in% c("no_credits", "prior_payments_delayed") |
          CheckingStatus == "no_checking" |
          (Telephone == "none" & region == "Fergana_Valley"),
        "thin_file", "thick_file"
      ),
      levels = c("thick_file", "thin_file")
    )
  ) |>
  select(-region_income_mult, -job_mult, -age_mult, -n_months, -monthly_payment_uzs) |>
  # Convert all character predictors (except CustomerID and Risk) to explicit factors
  mutate(across(
    where(is.character) & !any_of(c("CustomerID", "Risk")),
    ~ factor(.x)
  ))

# ------------------------------------------------------------------------------
# 3. Document & Inject Realistic 2.5% MAR Missingness on Thin-File Fields
# ------------------------------------------------------------------------------
# Missingness is Missing-At-Random (MAR) conditional on observed katm_thin_file
# status (higher probability for thin-file applicants), targeting ~2.5% overall
# per selected column. Imputed strictly inside recipes (zero train/test leakage).
set.seed(UZ_PARAMS$GLOBAL_SEED + 101L)

inject_mar_na <- function(x, is_thin, target_rate = 0.025) {
  # Thin-file borrowers have 2.5x higher missingness odds than thick-file borrowers
  w <- ifelse(is_thin, 2.5, 1.0)
  p <- pmin(target_rate * w / mean(w), 0.25)
  mask <- stats::runif(length(x)) < p
  x[mask] <- NA
  x
}

is_thin_vec <- uz_df$katm_thin_file == "thin_file"
mar_cols <- c("monthly_income_uzs", "ExistingSavings", "EmploymentDuration", "CurrentResidenceDuration")

uz_df <- uz_df |>
  mutate(
    monthly_income_uzs       = inject_mar_na(monthly_income_uzs, is_thin_vec, 0.025),
    ExistingSavings          = inject_mar_na(ExistingSavings, is_thin_vec, 0.025),
    EmploymentDuration       = inject_mar_na(EmploymentDuration, is_thin_vec, 0.025),
    CurrentResidenceDuration = inject_mar_na(CurrentResidenceDuration, is_thin_vec, 0.025)
  )

missing_summary <- tibble(
  variable = names(uz_df),
  n_missing = vapply(uz_df, function(col) sum(is.na(col)), integer(1)),
  pct_missing = round(100 * n_missing / nrow(uz_df), 2),
  mar_injected = variable %in% mar_cols
) |>
  filter(n_missing > 0 | mar_injected) |>
  arrange(desc(pct_missing))

cat("\n--- Missingness Summary (Pre-Recipe Imputation) ---\n")
print(missing_summary)

# ------------------------------------------------------------------------------
# 4. Outlier & 99th-Percentile Winsorization Diagnostics
# ------------------------------------------------------------------------------
outlier_vars <- c("loan_amount_uzs", "monthly_income_uzs", "dsti_ratio", "LoanDuration", "Age")

outlier_diagnostics <- purrr::map_dfr(outlier_vars, function(v) {
  x <- uz_df[[v]]
  x_clean <- x[!is.na(x)]
  q25 <- unname(stats::quantile(x_clean, 0.25))
  q50 <- unname(stats::quantile(x_clean, 0.50))
  q75 <- unname(stats::quantile(x_clean, 0.75))
  p99 <- unname(stats::quantile(x_clean, 0.99))
  iqr <- q75 - q25
  upper_iqr <- q75 + 1.5 * iqr
  lower_iqr <- q25 - 1.5 * iqr
  tibble(
    variable       = v,
    median         = round(q50, 3),
    iqr            = round(iqr, 3),
    p99            = round(p99, 3),
    max_raw        = round(max(x_clean), 3),
    n_iqr_outliers = sum(x_clean > upper_iqr | x_clean < lower_iqr),
    pct_iqr_out    = round(100 * mean(x_clean > upper_iqr | x_clean < lower_iqr), 2),
    n_above_p99    = sum(x_clean > p99),
    pct_above_p99  = round(100 * mean(x_clean > p99), 2)
  )
})

cat("\n--- Outlier & 99th-Percentile Diagnostics ---\n")
print(outlier_diagnostics)

# ------------------------------------------------------------------------------
# 5. Stratified 75/25 Train/Test Split & 5-Fold Stratified CV
# ------------------------------------------------------------------------------
set.seed(UZ_PARAMS$GLOBAL_SEED)
data_split <- rsample::initial_split(uz_df, prop = 0.75, strata = default_flag)
train_df   <- rsample::training(data_split)
test_df    <- rsample::testing(data_split)

set.seed(UZ_PARAMS$GLOBAL_SEED)
cv_folds   <- rsample::vfold_cv(train_df, v = 5, strata = default_flag)

cat(sprintf(
  "\nStratified 75/25 Split: train = %d (default rate = %.2f%%), test = %d (default rate = %.2f%%)\n",
  nrow(train_df), 100 * mean(train_df$default_num),
  nrow(test_df),  100 * mean(test_df$default_num)
))

# ------------------------------------------------------------------------------
# 6. Define Exact Predictor Contract & Leakage-Free Recipes
# ------------------------------------------------------------------------------
# ID / non-predictor columns that MUST NEVER enter any model X matrix
id_and_target_cols <- c("CustomerID", "row_id", "Risk", "default_flag", "default_num")

# Uzbek-engineered columns excluded from raw_github_recipe (Model 0)
uz_engineered_cols <- c(
  "region", "loan_amount_uzs", "monthly_income_uzs",
  "dsti_ratio", "dsti_breach_50pct", "bnpl_stacking", "katm_thin_file"
)

# Raw IBM columns superseded by Uzbek-calibrated equivalents in linear/tree recipes
# (dropping LoanAmount & InstallmentPlans prevents exact collinearity with
# loan_amount_uzs & bnpl_stacking)
superseded_raw_cols <- c("LoanAmount", "InstallmentPlans")

predictor_cols <- setdiff(names(uz_df), c(id_and_target_cols, superseded_raw_cols))

# Recipe A: Linear / Regularized Models (Logit, Glmnet)
# Explicitly prevents the Dummy Variable Trap via one_hot = FALSE + step_zv()
# BEFORE step_normalize() so rare fold dummies never trigger NaN division-by-zero.
linear_recipe <- recipes::recipe(default_flag ~ ., data = train_df) |>
  recipes::update_role(CustomerID, row_id, default_num, Risk, new_role = "id") |>
  recipes::step_rm(all_of(superseded_raw_cols)) |>
  recipes::step_impute_median(all_numeric_predictors()) |>
  recipes::step_impute_mode(all_nominal_predictors()) |>
  recipes::step_novel(all_nominal_predictors()) |>
  recipes::step_unknown(all_nominal_predictors(), new_level = "unseen_missing") |>
  recipes::step_dummy(all_nominal_predictors(), one_hot = FALSE) |>
  recipes::step_zv(all_predictors()) |>
  recipes::step_normalize(all_numeric_predictors())

# Recipe B: Tree & Ensemble Models (CART, Ranger RF, XGBoost)
# Preserves natural UZS/ratio/year scales (no normalization) while providing
# clean imputed, zero-leakage dummy matrices compatible with rpart, ranger, and xgboost.
tree_recipe <- recipes::recipe(default_flag ~ ., data = train_df) |>
  recipes::update_role(CustomerID, row_id, default_num, Risk, new_role = "id") |>
  recipes::step_rm(all_of(superseded_raw_cols)) |>
  recipes::step_impute_median(all_numeric_predictors()) |>
  recipes::step_impute_mode(all_nominal_predictors()) |>
  recipes::step_novel(all_nominal_predictors()) |>
  recipes::step_unknown(all_nominal_predictors(), new_level = "unseen_missing") |>
  recipes::step_dummy(all_nominal_predictors(), one_hot = FALSE) |>
  recipes::step_zv(all_predictors())

# Recipe C: Faithful Untuned GitHub Baseline (Model 0)
# Uses ONLY the 20 raw IBM features (drops Uzbek-calibrated columns).
raw_github_recipe <- recipes::recipe(default_flag ~ ., data = train_df) |>
  recipes::update_role(CustomerID, row_id, default_num, Risk, new_role = "id") |>
  recipes::step_rm(all_of(uz_engineered_cols)) |>
  recipes::step_impute_median(all_numeric_predictors()) |>
  recipes::step_impute_mode(all_nominal_predictors()) |>
  recipes::step_novel(all_nominal_predictors()) |>
  recipes::step_unknown(all_nominal_predictors(), new_level = "unseen_missing") |>
  recipes::step_dummy(all_nominal_predictors(), one_hot = FALSE) |>
  recipes::step_zv(all_predictors())

# ------------------------------------------------------------------------------
# 7. Multicollinearity Diagnostics (car::vif on Full Parametric Logit)
# ------------------------------------------------------------------------------
# Impute training predictors cleanly using a minimal imputation recipe for VIF
vif_prep_rec <- recipes::recipe(default_flag ~ ., data = train_df) |>
  recipes::update_role(CustomerID, row_id, default_num, Risk, new_role = "id") |>
  recipes::step_rm(all_of(superseded_raw_cols)) |>
  recipes::step_impute_median(all_numeric_predictors()) |>
  recipes::step_impute_mode(all_nominal_predictors()) |>
  recipes::prep(training = train_df)

vif_train <- recipes::bake(vif_prep_rec, new_data = NULL) |>
  select(default_num, all_of(predictor_cols))

vif_glm <- stats::glm(default_num ~ ., data = vif_train, family = stats::binomial())
vif_raw <- car::vif(vif_glm)

if (is.matrix(vif_raw)) {
  vif_table <- as_tibble(vif_raw, rownames = "variable") |>
    rename(GVIF = GVIF, Df = Df, GVIF_adj = `GVIF^(1/(2*Df))`) |>
    mutate(
      GVIF = round(GVIF, 3),
      GVIF_adj = round(GVIF_adj, 3),
      VIF_equiv = round(GVIF_adj^2, 3)
    ) |>
    arrange(desc(GVIF_adj))
} else {
  vif_table <- tibble(
    variable  = names(vif_raw),
    GVIF      = round(as.numeric(vif_raw), 3),
    Df        = 1L,
    GVIF_adj  = round(sqrt(as.numeric(vif_raw)), 3),
    VIF_equiv = round(as.numeric(vif_raw), 3)
  ) |>
    arrange(desc(GVIF_adj))
}

cat("\n--- Top 10 Multicollinearity Diagnostics (car::vif on Full Logit) ---\n")
print(head(vif_table, 10))
cat(sprintf("Max Adjusted GVIF^(1/(2*Df)): %.3f (Equivalent VIF: %.3f)\n",
            max(vif_table$GVIF_adj), max(vif_table$VIF_equiv)))

# ------------------------------------------------------------------------------
# 8. Strict Leakage & NA Self-Verification on All Baked Recipes
# ------------------------------------------------------------------------------
forbidden_cols <- c("default_num", "Risk", "CustomerID", "row_id", "default_flag")

verify_recipe <- function(rec, rec_name) {
  prepped <- recipes::prep(rec, training = train_df)
  x_train <- recipes::bake(prepped, recipes::has_role("predictor"), new_data = NULL)
  x_test  <- recipes::bake(prepped, recipes::has_role("predictor"), new_data = test_df)

  leaked_train <- intersect(names(x_train), forbidden_cols)
  leaked_test  <- intersect(names(x_test), forbidden_cols)
  if (length(leaked_train) > 0 || length(leaked_test) > 0) {
    stop("LEAKAGE DETECTED in ", rec_name, ": ", paste(union(leaked_train, leaked_test), collapse = ", "))
  }
  na_train <- sum(is.na(x_train))
  na_test  <- sum(is.na(x_test))
  if (na_train > 0 || na_test > 0) {
    stop("NA VALUES DETECTED in ", rec_name, ": train_NA=", na_train, ", test_NA=", na_test)
  }
  cat(sprintf(
    "  [VERIFIED] %-18s : train=%d x %d (0 NAs), test=%d x %d (0 NAs), 0 leaked cols\n",
    rec_name, nrow(x_train), ncol(x_train), nrow(x_test), ncol(x_test)
  ))
  invisible(list(n_features = ncol(x_train), feature_names = names(x_train)))
}

cat("\n--- Recipe Verification (Zero Leakage & Zero NAs) ---\n")
v_lin <- verify_recipe(linear_recipe, "linear_recipe")
v_tre <- verify_recipe(tree_recipe, "tree_recipe")
v_raw <- verify_recipe(raw_github_recipe, "raw_github_recipe")

# ------------------------------------------------------------------------------
# 9. Save Calibrated CSV and Frozen data_bundle.rds Artifact
# ------------------------------------------------------------------------------
calibrated_csv_path <- file.path("data", "uz_credit_calibrated.csv")
readr::write_csv(uz_df, calibrated_csv_path)

data_bundle <- list(
  raw_df              = raw_df,
  uz_df               = uz_df,
  train_df            = train_df,
  test_df             = test_df,
  cv_folds            = cv_folds,
  linear_recipe       = linear_recipe,
  tree_recipe         = tree_recipe,
  raw_github_recipe   = raw_github_recipe,
  outlier_diagnostics = outlier_diagnostics,
  vif_table           = vif_table,
  missing_summary     = missing_summary,
  UZ_PARAMS           = UZ_PARAMS,
  predictor_cols      = predictor_cols,
  raw_predictor_cols  = raw_predictor_cols
)

bundle_path <- file.path("artifacts", "data_bundle.rds")
saveRDS(data_bundle, file = bundle_path)

cat("\n--- Regional Breakdown in Calibrated Dataset ---\n")
print(
  uz_df |>
    group_by(region) |>
    summarise(
      n = n(),
      share_pct = round(100 * n() / nrow(uz_df), 1),
      default_rate_pct = round(100 * mean(default_num), 2),
      med_loan_uzs_m = round(median(loan_amount_uzs, na.rm = TRUE) / 1e6, 2),
      med_inc_uzs_m = round(median(monthly_income_uzs, na.rm = TRUE) / 1e6, 2),
      med_dsti = round(median(dsti_ratio, na.rm = TRUE), 3),
      dsti_breach_pct = round(100 * mean(dsti_breach_50pct == "yes"), 1),
      .groups = "drop"
    )
)

cat(sprintf("\nSaved calibrated CSV : %s (%.1f KB)\n", calibrated_csv_path, file.info(calibrated_csv_path)$size / 1024))
cat(sprintf("Saved data bundle    : %s (%.1f KB)\n", bundle_path, file.info(bundle_path)$size / 1024))
cat("=== [01_data_prep.R] Completed Successfully ===\n")
