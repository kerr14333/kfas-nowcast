# Monte Carlo: borrowing the seasonal pattern of x when y is short.
#
# The simulated pairs are those of R/simulate_seasonal.R (the seeds match),
# plus pairs with a seasonal correlation of exactly 1, in which the two
# seasonal patterns stay identical for the whole sample. Only the last `keep`
# months of y before the gap are treated as observed. x is observed
# throughout. With so little of y, a seasonal
# pattern of its own (11 numbers) is poorly estimated, and a model that takes
# the pattern of x and rescales it (1 number, fit_borrowed_seasonal) has a
# chance. "borrowed" uses only the seasonal piece of x; "borrowed_all" also
# regresses on its level and irregular. Writes
# results/simulation_short.csv.
#
# Set the environment variable KFAS_REPS to run fewer replications.

source("R/models.R")
source("R/extensions.R")
source("R/dgp.R")

reps <- as.integer(Sys.getenv("KFAS_REPS", "200"))
n <- 180
h <- 12
grid <- expand.grid(rho_seas = c(0, 0.5, 0.8, 0.95, 1), sd_seas = c(0.1, 0.3, 0.6),
                    keep = c(36, 168))
# The seed of each pair: cells 1 to 12 are those of R/simulate_seasonal.R,
# cells 13 to 15 are the three drift speeds at correlation 1.
old <- expand.grid(rho_seas = c(0, 0.5, 0.8, 0.95), sd_seas = c(0.1, 0.3, 0.6))
grid$dgp_cell <- ifelse(grid$rho_seas == 1, 12 + match(grid$sd_seas, c(0.1, 0.3, 0.6)),
                        match(paste(grid$rho_seas, grid$sd_seas),
                              paste(old$rho_seas, old$sd_seas)))
jobs <- expand.grid(rep = seq_len(reps), cell = seq_len(nrow(grid)))

one_job <- function(j) {
  cell <- jobs$cell[j]; r <- jobs$rep[j]
  set.seed(20261217 + 10000 * grid$dgp_cell[cell] + r)
  gap <- (n - h + 1):n
  d <- simulate_seasonal_pair(n, grid$rho_seas[cell], grid$sd_seas[cell])
  y_obs <- ts(d$y, frequency = 12)
  y_obs[gap] <- NA
  if (grid$keep[cell] < n - h) y_obs[1:(n - h - grid$keep[cell])] <- NA
  x <- ts(d$x, frequency = 12)
  try_fit <- function(expr) tryCatch(expr, error = function(e) NULL)
  fits <- suppressWarnings(list(
    alone = try_fit(fit_alone(y_obs, 12)),
    regression = try_fit(fit_regression(y_obs, x, 12)),
    split = try_fit(fit_regression_split(y_obs, x, 12, seasonal = "drifting")),
    borrowed = try_fit(fit_borrowed_seasonal(y_obs, x, 12)),
    borrowed_all = try_fit(fit_borrowed_seasonal(y_obs, x, 12, pieces = "all"))))
  do.call(rbind, lapply(names(fits), function(m) {
    base <- data.frame(rho_seas = grid$rho_seas[cell], sd_seas = grid$sd_seas[cell],
                       keep = grid$keep[cell], rep = r, model = m)
    if (is.null(fits[[m]])) return(cbind(base, mse = NA, cover = NA, scale = NA))
    p <- fits[[m]]$pred
    cbind(base, mse = mean((p$fit[gap] - d$y[gap])^2),
          cover = mean(d$y[gap] >= p$lwr[gap] & d$y[gap] <= p$upr[gap]),
          scale = if (m == "borrowed") fits[[m]]$lambda else NA)
  }))
}

library(parallel)
cl <- makeCluster(max(1, detectCores() - 2))
invisible(clusterEvalQ(cl, {
  source("R/models.R"); source("R/extensions.R"); source("R/dgp.R")
}))
clusterExport(cl, c("jobs", "grid", "n", "h"))
out <- do.call(rbind, parLapplyLB(cl, seq_len(nrow(jobs)), one_job))
stopCluster(cl)
write.csv(out, "results/simulation_short.csv", row.names = FALSE)

summ <- aggregate(cbind(mse, cover) ~ model + rho_seas + sd_seas + keep, out, mean)
print(summ)
cat("failed fits:", sum(is.na(out$mse)), "\n")
