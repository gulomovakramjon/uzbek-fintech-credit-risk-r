# ==============================================================================
# R/00_setup.R
# Global Foundation: Reproducibility, User-Space Pandoc/Library Detection,
# Uzbekistan Macroeconomic Constants (UZ_PARAMS), and Publication ggplot2 Theme
# ==============================================================================

# 1. Ensure Windows user-space library is on .libPaths() -----------------------
if (.Platform$OS.type == "windows") {
  local_app <- Sys.getenv("LOCALAPPDATA", unset = "")
  if (nzchar(local_app)) {
    user_r_lib <- normalizePath(file.path(local_app, "R", "win-library"),
                                winslash = "/", mustWork = FALSE)
    if (dir.exists(user_r_lib) && !(user_r_lib %in% .libPaths())) {
      .libPaths(c(user_r_lib, .libPaths()))
    }
  }
}

# 2. Global Deterministic RNG State --------------------------------------------
GLOBAL_SEED <- 20261204L
RNGkind(kind = "Mersenne-Twister",
        normal.kind = "Inversion",
        sample.kind = "Rejection")
set.seed(GLOBAL_SEED)

# 3. Auto-detect Standalone User-Space Pandoc for Non-RStudio Execution --------
ensure_pandoc <- function(verbose = FALSE) {
  if (!requireNamespace("rmarkdown", quietly = TRUE)) {
    return(invisible(FALSE))
  }
  if (isTRUE(rmarkdown::pandoc_available())) {
    return(invisible(TRUE))
  }
  candidates <- character(0)
  if (.Platform$OS.type == "windows") {
    local_app <- Sys.getenv("LOCALAPPDATA", unset = "")
    if (nzchar(local_app)) {
      candidates <- c(
        file.path(local_app, "Programs", "Pandoc"),
        file.path(local_app, "Pandoc")
      )
    }
  } else {
    candidates <- c("/usr/local/bin", "/usr/bin", path.expand("~/.local/bin"))
  }

  for (cand in candidates) {
    pandoc_bin <- file.path(cand, if (.Platform$OS.type == "windows") "pandoc.exe" else "pandoc")
    if (file.exists(pandoc_bin)) {
      Sys.setenv(RSTUDIO_PANDOC = normalizePath(cand, winslash = "/", mustWork = FALSE))
      rmarkdown::find_pandoc(cache = FALSE, dir = cand)
      if (isTRUE(verbose)) {
        message("[00_setup] Configured RSTUDIO_PANDOC -> ", Sys.getenv("RSTUDIO_PANDOC"))
      }
      return(invisible(rmarkdown::pandoc_available()))
    }
  }
  invisible(FALSE)
}
ensure_pandoc(verbose = FALSE)

# 4. Ensure Standard Project Directories Exist ---------------------------------
for (d in c("data", "artifacts", "figures", "notebooks", "R", "scripts")) {
  if (!dir.exists(d)) dir.create(d, recursive = TRUE, showWarnings = FALSE)
}

# 5. Verified Uzbekistan Macroeconomic & Unit-Economics Constants --------------
# Sources: Central Bank of Uzbekistan (cbu.uz), Stat.uz, IMF 2026 Art. IV,
# TBC Uzbekistan & Uzum Bank disclosures (2024-2026).
UZ_PARAMS <- list(
  # Exchange Rates (UZS per 1 USD)
  UZS_PER_USD            = 12030,       # Baseline official rate (Oct-Nov 2026)
  UZS_PER_USD_STRESS     = 12800,       # Depreciation stress scenario

  # Monetary Policy & Fintech Pricing
  CBU_POLICY_RATE        = 0.14,        # Central Bank of Uzbekistan policy rate (14.0%)
  FINTECH_APR            = 0.36,        # Unsecured digital microloan APR (36.0%)
  EFF_NIM                = 0.22,        # Effective 12-mo Net Interest Margin (22.0%)

  # Microloan Unit Economics (12-month unsecured digital loan)
  LOAN_TICKET_UZS        = 10000000,    # 10,000,000 UZS (~$831.26 USD)
  ORIGINATION_COST_UZS   = 150000,      # KATM + MyID KYC + disbursement fee
  COLLECTION_COST_UZS    = 300000,      # Delinquency collection & carry cost
  LGD_BASE               = 0.75,        # Unsecured Loss Given Default (75%)
  V_GOOD_UZS             = 2050000,     # Net gain on repaid & approved loan (TN)
  C_DEFAULT_UZS          = 7950000,     # Net loss on defaulted & approved loan (FN)
  TAU_STAR_THEORY        = 0.205,       # Exact Bayes-optimal cutoff: V / (V + C) = 2.05M / 10M

  # Macro Stress Scenario (+300 bps funding cost, LGD -> 85%)
  V_GOOD_STRESS_UZS      = 1750000,
  C_DEFAULT_STRESS_UZS   = 8950000,
  TAU_STAR_STRESS        = 1750000 / (1750000 + 8950000),

  # CBU Macroprudential Regulatory Limits
  CBU_DSTI_CAP           = 0.50,        # 50% Debt-Service-to-Income regulatory ceiling
  CBU_MAX_MICROLOAN_UZS  = 100000000,   # 100M UZS statutory unsecured microloan cap
  CBU_MIN_MICROLOAN_UZS  = 1500000,     # 1.5M UZS practical digital microloan floor

  # Regional Stratification (stat.uz 2024-2025)
  REGION_LEVELS          = c("Tashkent_City", "Samarkand", "Fergana_Valley"),
  REGION_SHARES          = c(Tashkent_City = 0.25, Samarkand = 0.30, Fergana_Valley = 0.45),
  REGION_INCOME_MULT     = c(Tashkent_City = 1.95, Samarkand = 0.85, Fergana_Valley = 0.78),
  NATL_BASE_INCOME_UZS   = 5180000,     # ~5.18M UZS/month national nominal wage baseline

  # Global Reproducibility
  GLOBAL_SEED            = GLOBAL_SEED
)

# 6. Colorblind-Safe Okabe-Ito-Inspired Palette & Publication ggplot2 Theme ----
UZ_PALETTE <- c(
  navy       = "#0B2D48",
  teal       = "#008080",
  amber      = "#E69F00",
  vermilion  = "#D55E00",
  sky        = "#56B4E9",
  purple     = "#7A5195",
  emerald    = "#009E73",
  slate      = "#5C6B73"
)

UZ_REGION_COLORS <- c(
  "Tashkent_City"  = "#0B2D48",
  "Samarkand"      = "#009E73",
  "Fergana_Valley" = "#D55E00"
)

UZ_MODEL_COLORS <- c(
  "M0: GitHub Untuned RF"  = "#5C6B73",
  "M1: Parametric Logit"   = "#0B2D48",
  "M2: Regularized Glmnet" = "#56B4E9",
  "M3: Unpruned CART"      = "#E69F00",
  "M4: Pruned CART (1-SE)" = "#009E73",
  "M5: Tuned Ranger RF"    = "#7A5195",
  "M6: Tuned XGBoost"      = "#D55E00"
)

theme_uz_credit <- function(base_size = 11, base_family = "") {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("ggplot2 must be installed to use theme_uz_credit().")
  }
  ggplot2::theme_minimal(base_size = base_size, base_family = base_family) +
    ggplot2::theme(
      plot.title         = ggplot2::element_text(face = "bold", size = base_size + 2, color = "#0B2D48", margin = ggplot2::margin(b = 4)),
      plot.subtitle      = ggplot2::element_text(size = base_size - 0.5, color = "#3A4A58", margin = ggplot2::margin(b = 10)),
      plot.caption       = ggplot2::element_text(size = base_size - 2, color = "#5C6B73", hjust = 0, margin = ggplot2::margin(t = 8)),
      axis.title         = ggplot2::element_text(face = "bold", size = base_size - 0.5, color = "#1B2A38"),
      axis.text          = ggplot2::element_text(size = base_size - 1.5, color = "#2E3D4B"),
      panel.grid.minor   = ggplot2::element_blank(),
      panel.grid.major   = ggplot2::element_line(color = "#E5E9EE", linewidth = 0.35),
      strip.text         = ggplot2::element_text(face = "bold", size = base_size - 0.5, color = "#0B2D48"),
      strip.background   = ggplot2::element_rect(fill = "#F2F5F8", color = NA),
      legend.position    = "bottom",
      legend.title       = ggplot2::element_text(face = "bold", size = base_size - 1),
      legend.text        = ggplot2::element_text(size = base_size - 1.5),
      plot.background    = ggplot2::element_rect(fill = "white", color = NA),
      panel.background   = ggplot2::element_rect(fill = "white", color = NA),
      plot.margin        = ggplot2::margin(12, 14, 10, 12)
    )
}

format_uzs_m <- function(x, digits = 2) {
  paste0(formatC(x / 1e6, format = "f", digits = digits, big.mark = ","), "M UZS")
}

format_usd <- function(uzs, rate = UZ_PARAMS$UZS_PER_USD, digits = 2) {
  paste0("$", formatC(uzs / rate, format = "f", digits = digits, big.mark = ","))
}

# 7. Standardize Core Helper for DeLong ROC Construction -----------------------
make_roc_uz <- function(truth_factor, prob_default) {
  pROC::roc(
    response  = truth_factor,
    predictor = prob_default,
    levels    = c("repaid", "default"),
    direction = "<",
    quiet     = TRUE
  )
}
