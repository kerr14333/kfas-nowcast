# Monte Carlo for the refinements in R/extensions.R.
#
# Part A repeats the design of R/simulate.R (two local-level series, level
# correlation `rho`, clean or noisy x) and adds the split regression, the
# common-level model, the average of regression and joint model, and
# intervals that allow for estimated variances. Errors are saved for the
# first 4 months of the gap and for all 12. Writes
# results/simulation_extensions.csv.
#
# Part B fits the split regression with a drifting seasonal pattern to the
# same simulated pairs as R/simulate_seasonal.R (the seeds match), so its
# results line up with results/simulation_seasonal.csv. Writes
# results/simulation_seasonal_split.csv.
#
# Part C is a fair test of the common-level model: pairs whose two levels
# really are one level (level correlation 1). Writes
# results/simulation_common.csv.
#
# Set the environment variable KFAS_REPS to run fewer replications, and
# KFAS_PARTS (for example "C") to run only some of the parts.

source("R/models.R")
source("R/extensions.R")
source("R/dgp.R")

reps <- as.integer(Sys.getenv("KFAS_REPS", "200"))
parts <- strsplit(Sys.getenv("KFAS_PARTS", "ABC"), "")[[1]]
h <- 12

# ---- Part A ---------------------------------------------------------------
n_a <- 150
grid_a <- expand.grid(rho = c(0, 0.5, 0.8, 0.95), sd_x = c(0.25, 2))
jobs_a <- expand.grid(rep = seq_len(reps), cell = seq_len(nrow(grid_a)))

job_a <- function(j) {
  cell <- jobs_a$cell[j]; r <- jobs_a$rep[j]
  set.seed(20261218 + 10000 * cell + r)
  gap <- (n_a - h + 1):n_a
  d <- simulate_pair(n_a, grid_a$rho[cell], sd_x = grid_a$sd_x[cell])
  y_obs <- d$y
  y_obs[gap] <- NA
  reg <- fit_regression(y_obs, d$x)
  joint <- fit_sutse(y_obs, d$x)
  preds <- list(
    alone = fit_alone(y_obs)$pred,
    regression = reg$pred,
    sutse = joint$pred,
    split = fit_regression_split(y_obs, d$x)$pred,
    common_level = fit_common_level(y_obs, d$x)$pred,
    average = average_pred(reg$pred, joint$pred),
    regression_uncertain = predict_uncertain(reg))
  do.call(rbind, lapply(names(preds), function(m) {
    e <- horizon_errors(preds[[m]], d$y, gap)
    data.frame(rho = grid_a$rho[cell], sd_x = grid_a$sd_x[cell], rep = r,
               model = m, mse = mean(e$err^2), mse_short = mean(e$err[1:4]^2),
               cover = mean(e$inside), width = mean(e$width))
  }))
}

# ---- Part B ---------------------------------------------------------------
n_b <- 180
grid_b <- expand.grid(rho_seas = c(0, 0.5, 0.8, 0.95), sd_seas = c(0.1, 0.3, 0.6))
jobs_b <- expand.grid(rep = seq_len(reps), cell = seq_len(nrow(grid_b)))

job_b <- function(j) {
  cell <- jobs_b$cell[j]; r <- jobs_b$rep[j]
  set.seed(20261217 + 10000 * cell + r)       # as in R/simulate_seasonal.R
  gap <- (n_b - h + 1):n_b
  d <- simulate_seasonal_pair(n_b, grid_b$rho_seas[cell], grid_b$sd_seas[cell])
  y_obs <- ts(d$y, frequency = 12)
  y_obs[gap] <- NA
  f <- fit_regression_split(y_obs, ts(d$x, frequency = 12), 12,
                            seasonal = "drifting")
  p <- f$pred
  data.frame(rho_seas = grid_b$rho_seas[cell], sd_seas = grid_b$sd_seas[cell],
             rep = r, model = "split",
             mse = mean((p$fit[gap] - d$y[gap])^2),
             cover = mean(d$y[gap] >= p$lwr[gap] & d$y[gap] <= p$upr[gap]),
             converged = f$optim$convergence == 0)
}

# ---- Part C ---------------------------------------------------------------
grid_c <- data.frame(sd_x = c(0.25, 2))
jobs_c <- expand.grid(rep = seq_len(reps), cell = seq_len(nrow(grid_c)))

job_c <- function(j) {
  cell <- jobs_c$cell[j]; r <- jobs_c$rep[j]
  set.seed(20261219 + 10000 * cell + r)
  gap <- (n_a - h + 1):n_a
  d <- simulate_pair(n_a, 1, sd_x = grid_c$sd_x[cell])
  y_obs <- d$y
  y_obs[gap] <- NA
  fits <- list(alone = fit_alone(y_obs), regression = fit_regression(y_obs, d$x),
               sutse = fit_sutse(y_obs, d$x),
               common_level = fit_common_level(y_obs, d$x))
  do.call(rbind, lapply(names(fits), function(m) {
    e <- horizon_errors(fits[[m]]$pred, d$y, gap)
    data.frame(sd_x = grid_c$sd_x[cell], rep = r, model = m,
               mse = mean(e$err^2), cover = mean(e$inside),
               width = mean(e$width))
  }))
}

library(parallel)
cl <- makeCluster(max(1, detectCores() - 2))
invisible(clusterEvalQ(cl, {
  source("R/models.R"); source("R/extensions.R"); source("R/dgp.R")
}))
clusterExport(cl, c("jobs_a", "grid_a", "n_a", "jobs_b", "grid_b", "n_b", "h",
                    "jobs_c", "grid_c"))
run <- function(n_jobs, job) {
  suppressWarnings(do.call(rbind, parLapplyLB(cl, seq_len(n_jobs), job)))
}
if ("A" %in% parts) {
  out_a <- run(nrow(jobs_a), job_a)
  write.csv(out_a, "results/simulation_extensions.csv", row.names = FALSE)
  print(aggregate(cbind(mse, mse_short, cover) ~ model + rho + sd_x, out_a, mean))
}
if ("B" %in% parts) {
  out_b <- run(nrow(jobs_b), job_b)
  write.csv(out_b, "results/simulation_seasonal_split.csv", row.names = FALSE)
  print(aggregate(cbind(mse, cover) ~ rho_seas + sd_seas, out_b, mean))
}
if ("C" %in% parts) {
  out_c <- run(nrow(jobs_c), job_c)
  write.csv(out_c, "results/simulation_common.csv", row.names = FALSE)
  print(aggregate(cbind(mse, cover, width) ~ model + sd_x, out_c, mean))
}
stopCluster(cl)
