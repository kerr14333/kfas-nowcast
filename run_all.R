# Rebuild everything from the repository root: Rscript run_all.R
# Pass --skip-sim to reuse the saved simulation results (the simulations
# take about two hours).
args <- commandArgs(trailingOnly = TRUE)
dir.create("results", showWarnings = FALSE)
source("R/backtest.R")
source("R/backtest_extensions.R")
if (!"--skip-sim" %in% args) {
  source("R/simulate.R")
  source("R/simulate_seasonal.R")
  source("R/simulate_extensions.R")
  source("R/simulate_arima.R")
  source("R/simulate_short.R")
  source("R/check_starts.R")
}
knitr::knit("guide.Rmd", "guide.md")
