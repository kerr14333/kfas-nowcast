# Monte Carlo: does linking the seasonal patterns of the two series help?
#
# Two monthly series, each a random-walk level plus a seasonal pattern that
# drifts plus an irregular. The seasonal disturbances of the two series have
# correlation `rho_seas`. The last `h` points of y are hidden and predicted
# five ways. Writes results/simulation_seasonal.csv.
#
# The level disturbances are small (sd 0.15) next to the irregular (sd 0.5),
# so that over a 12-month gap the seasonal drift is a large part of what there
# is to predict. With a livelier level its error swamps everything else.
#
# The fits are slow (a few seconds each), so the replications run in parallel.
# Each replication sets its own seed, so the results do not depend on the
# number of workers. Set the environment variable KFAS_REPS to run fewer
# replications while testing.

source("R/models.R")
source("R/dgp.R")

n <- 180
h <- 12
reps <- as.integer(Sys.getenv("KFAS_REPS", "200"))
grid <- expand.grid(rho_seas = c(0, 0.5, 0.8, 0.95), sd_seas = c(0.1, 0.3, 0.6))
jobs <- expand.grid(rep = seq_len(reps), cell = seq_len(nrow(grid)))

one_job <- function(j) {
  cell <- jobs$cell[j]; r <- jobs$rep[j]
  set.seed(20261217 + 10000 * cell + r)
  gap <- (n - h + 1):n
  d <- simulate_seasonal_pair(n, grid$rho_seas[cell], grid$sd_seas[cell])
  y_obs <- ts(d$y, frequency = 12)
  y_obs[gap] <- NA
  x <- ts(d$x, frequency = 12)
  fits <- suppressWarnings(list(
    alone = fit_alone(y_obs, 12, seasonal = "drifting"),
    regression = fit_regression(y_obs, x, 12, seasonal = "drifting"),
    joint_fixed = fit_sutse(y_obs, x, 12, seasonal = "fixed"),
    joint_independent = fit_sutse(y_obs, x, 12, seasonal = "independent"),
    joint_linked = fit_sutse(y_obs, x, 12, seasonal = "linked")))
  do.call(rbind, lapply(names(fits), function(m) {
    p <- fits[[m]]$pred
    data.frame(rho_seas = grid$rho_seas[cell], sd_seas = grid$sd_seas[cell],
               rep = r, model = m,
               mse = mean((p$fit[gap] - d$y[gap])^2),
               cover = mean(d$y[gap] >= p$lwr[gap] & d$y[gap] <= p$upr[gap]),
               converged = fits[[m]]$optim$convergence == 0)
  }))
}

library(parallel)
cl <- makeCluster(max(1, detectCores() - 2))
invisible(clusterEvalQ(cl, source("R/models.R")))
clusterExport(cl, c("jobs", "grid", "n", "h", "simulate_seasonal",
                    "simulate_seasonal_pair"))
out <- do.call(rbind, parLapplyLB(cl, seq_len(nrow(jobs)), one_job))
stopCluster(cl)
write.csv(out, "results/simulation_seasonal.csv", row.names = FALSE)

summ <- aggregate(cbind(mse, cover, converged) ~ model + rho_seas + sd_seas,
                  out, mean)
summ$rmse <- sqrt(summ$mse)
print(summ[, c("sd_seas", "rho_seas", "model", "rmse", "cover", "converged")])
