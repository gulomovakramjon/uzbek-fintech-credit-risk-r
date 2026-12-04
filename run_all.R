#!/usr/bin/env Rscript
# ==============================================================================
# run_all.R
# Master Reproducible Pipeline Runner:
#   Optimizing Unsecured Micro-Credit Default Risk Scoring for Uzbek Digital Lenders
#
# Usage:
#   Rscript run_all.R            # Runs stages 00..05 and verifies all artifacts/figures
#   Rscript run_all.R --knit     # Runs stages 00..05 AND knits PS2_Credit_Risk_Uzbekistan.Rmd
# ==============================================================================

t_master_start <- proc.time()[["elapsed"]]

cat("==============================================================================\n")
cat("  UZBEKISTAN FINTECH CREDIT RISK PIPELINE — MASTER RUNNER (run_all.R)\n")
cat("==============================================================================\n")

# Parse optional CLI flag (never auto-knit if sourced inside knitr/rmarkdown)
args <- commandArgs(trailingOnly = TRUE)
should_knit <- ("--knit" %in% args || identical(toupper(Sys.getenv("RUN_ALL_KNIT")), "TRUE")) &&
  !isTRUE(getOption("knitr.in.progress"))

stages <- c(
  "R/00_setup.R",
  "R/01_data_prep.R",
  "R/02_baselines_and_trees.R",
  "R/03_ensembles_rf_xgb.R",
  "R/04_eval_and_interpretability.R",
  "R/05_payoff_and_governance.R"
)

stage_timings <- data.frame(
  stage       = character(length(stages)),
  elapsed_sec = numeric(length(stages)),
  stringsAsFactors = FALSE
)

for (i in seq_along(stages)) {
  script_path <- stages[i]
  if (!file.exists(script_path)) {
    stop("Missing pipeline script: ", script_path)
  }
  cat(sprintf("\n[%d/%d] Sourcing %s ...\n", i, length(stages), script_path))
  t0 <- proc.time()[["elapsed"]]
  source(script_path, local = new.env(parent = globalenv()))
  dt <- proc.time()[["elapsed"]] - t0
  stage_timings$stage[i]       <- script_path
  stage_timings$elapsed_sec[i] <- round(dt, 2)
  cat(sprintf("[%d/%d] Finished %s in %.2f sec.\n", i, length(stages), script_path, dt))
}

# Re-source setup in current environment so helpers/Pandoc path are available
source("R/00_setup.R")

# ------------------------------------------------------------------------------
# Artifact & Figure Integrity Verification
# ------------------------------------------------------------------------------
required_rds <- c(
  "artifacts/data_bundle.rds",
  "artifacts/models_tier1.rds",
  "artifacts/preds_tier1.rds",
  "artifacts/models_tier2.rds",
  "artifacts/preds_tier2.rds",
  "artifacts/eval_summary.rds",
  "artifacts/payoff_governance.rds"
)

required_figs <- c(
  "figures/fig01_cv_tuning_optimality.png",
  "figures/fig02_roc_pr_calibration.png",
  "figures/fig03_vip_pdp_shap.png",
  "figures/fig04_uzs_economic_payoff.png",
  "figures/fig05_regional_stress_audit.png"
)

cat("\n--- Verifying Pipeline Artifacts (.rds) & Publication Figures (.png) ---\n")

for (f in required_rds) {
  sz <- file.info(f)$size
  if (!file.exists(f) || is.na(sz) || sz <= 1024) {
    stop("Artifact verification failed (missing or empty): ", f)
  }
  cat(sprintf("  [OK] %-42s : %8.1f KB\n", f, sz / 1024))
}

for (f in required_figs) {
  sz <- file.info(f)$size
  if (!file.exists(f) || is.na(sz) || sz <= 50000) {
    stop("Figure verification failed (missing or <50 KB): ", f)
  }
  cat(sprintf("  [OK] %-42s : %8.1f KB\n", f, sz / 1024))
}

# ------------------------------------------------------------------------------
# Optional R Markdown Report Render
# ------------------------------------------------------------------------------
if (isTRUE(should_knit)) {
  rmd_file <- "PS2_Credit_Risk_Uzbekistan.Rmd"
  if (!file.exists(rmd_file)) {
    stop("Cannot knit: missing ", rmd_file)
  }
  cat(sprintf("\n--- Knitting %s -> PS2_Credit_Risk_Uzbekistan.html ---\n", rmd_file))
  t_knit <- proc.time()[["elapsed"]]
  ensure_pandoc(verbose = TRUE)
  out_html <- rmarkdown::render(rmd_file, quiet = FALSE)
  dt_knit <- proc.time()[["elapsed"]] - t_knit
  cat(sprintf("Knitted %s (%.1f KB) in %.2f sec.\n",
              out_html, file.info(out_html)$size / 1024, dt_knit))
}

# ------------------------------------------------------------------------------
# Summary Runtime Table
# ------------------------------------------------------------------------------
t_master_total <- proc.time()[["elapsed"]] - t_master_start
cat("\n--- Pipeline Stage Timing Summary ---\n")
print(stage_timings, row.names = FALSE)
cat(sprintf("\nTotal Elapsed Runtime: %.2f sec (%.2f min)\n",
            t_master_total, t_master_total / 60))
cat("==============================================================================\n")
cat("  [SUCCESS] All pipeline stages and artifacts verified.\n")
cat("==============================================================================\n")
