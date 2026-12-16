# Rebuild everything from the repository root: Rscript run_all.R
# Pass --skip-sim to reuse results/simulation.csv (the simulation is slow).
args <- commandArgs(trailingOnly = TRUE)
dir.create("results", showWarnings = FALSE)
source("R/backtest.R")
if (!"--skip-sim" %in% args) source("R/simulate.R")
knitr::knit("guide.Rmd", "guide.md")
