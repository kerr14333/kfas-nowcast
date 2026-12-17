# Monte Carlo for the ARIMA regression (fit_arima in R/extensions.R).
#
# The simulated pairs are the same ones as in R/simulate_extensions.R: Part A
# is the local-level design and Part B the drifting-seasonal design of
# R/simulate_seasonal.R. The seeds match, so the results can be set beside
# the KFAS models pair by pair. Writes results/simulation_arima.csv and
# results/simulation_seasonal_arima.csv.
#
# Set the environment variable KFAS_REPS to run fewer replications.

source("R/models.R")
source("R/extensions.R")
source("R/dgp.R")

reps <- as.integer(Sys.getenv("KFAS_REPS", "200"))
h <- 12

score_fit <- function(expr, truth, gap) {
  f <- tryCatch(expr, error = function(e) NULL)
  if (is.null(f)) return(data.frame(mse = NA, mse_short = NA, cover = NA,
                                    width = NA, converged = FALSE))
  e <- horizon_errors(f$pred, truth, gap)
  data.frame(mse = mean(e$err^2), mse_short = mean(e$err[1:4]^2),
             cover = mean(e$inside), width = mean(e$width),
             converged = f$optim$convergence == 0)
}

n_a <- 150
grid_a <- expand.grid(rho = c(0, 0.5, 0.8, 0.95), sd_x = c(0.25, 2))
jobs_a <- expand.grid(rep = seq_len(reps), cell = seq_len(nrow(grid_a)))
job_a <- function(j) {
  cell <- jobs_a$cell[j]; r <- jobs_a$rep[j]
  set.seed(20261218 + 10000 * cell + r)       # as in R/simulate_extensions.R
  gap <- (n_a - h + 1):n_a
  d <- simulate_pair(n_a, grid_a$rho[cell], sd_x = grid_a$sd_x[cell])
  y_obs <- d$y
  y_obs[gap] <- NA
  rbind(
    data.frame(rho = grid_a$rho[cell], sd_x = grid_a$sd_x[cell], rep = r,
               model = "arima_alone", score_fit(fit_arima(y_obs), d$y, gap)),
    data.frame(rho = grid_a$rho[cell], sd_x = grid_a$sd_x[cell], rep = r,
               model = "arima_reg", score_fit(fit_arima(y_obs, d$x), d$y, gap)))
}

n_b <- 180
grid_b <- expand.grid(rho_seas = c(0, 0.5, 0.8, 0.95), sd_seas = c(0.1, 0.3, 0.6))
jobs_b <- expand.grid(rep = seq_len(reps), cell = seq_len(nrow(grid_b)))
job_b <- function(j) {
  cell <- jobs_b$cell[j]; r <- jobs_b$rep[j]
  set.seed(20261217 + 10000 * cell + r)       # as in R/simulate_seasonal.R
  gap <- (n_b - h + 1):n_b
  d <- simulate_seasonal_pair(n_b, grid_b$rho_seas[cell], grid_b$sd_seas[cell])
  y_obs <- d$y
  y_obs[gap] <- NA
  one <- function(m, expr) {
    s <- score_fit(expr, d$y, gap)
    data.frame(rho_seas = grid_b$rho_seas[cell], sd_seas = grid_b$sd_seas[cell],
               rep = r, model = m, mse = s$mse, cover = s$cover,
               converged = s$converged)
  }
  rbind(one("arima_alone", fit_arima(y_obs, NULL, 12)),
        one("arima_airline", fit_arima(y_obs, d$x, 12)),
        one("arima_dummies", fit_arima(y_obs, d$x, 12, seasonal = "dummies")))
}

library(parallel)
cl <- makeCluster(max(1, detectCores() - 2))
invisible(clusterEvalQ(cl, {
  source("R/models.R"); source("R/extensions.R"); source("R/dgp.R")
}))
clusterExport(cl, c("jobs_a", "grid_a", "n_a", "jobs_b", "grid_b", "n_b", "h",
                    "score_fit"))
run <- function(n_jobs, job) {
  suppressWarnings(do.call(rbind, parLapplyLB(cl, seq_len(n_jobs), job)))
}
out_a <- run(nrow(jobs_a), job_a)
write.csv(out_a, "results/simulation_arima.csv", row.names = FALSE)
out_b <- run(nrow(jobs_b), job_b)
write.csv(out_b, "results/simulation_seasonal_arima.csv", row.names = FALSE)
stopCluster(cl)

print(aggregate(cbind(mse, cover, converged) ~ model + rho + sd_x, out_a, mean))
print(aggregate(cbind(mse, cover, converged) ~ model + rho_seas + sd_seas, out_b, mean))
