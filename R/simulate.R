# Monte Carlo: how much does the second series help, and when?
#
# Two local-level series whose level disturbances have correlation `rho`.
# The irregulars are independent. The last `h` points of y are hidden and
# predicted three ways. Writes results/simulation.csv.

source("R/models.R")

simulate_pair <- function(n, rho, sd_level = 1, sd_y = 1, sd_x = 1) {
  e1 <- rnorm(n)
  e2 <- rho * e1 + sqrt(1 - rho^2) * rnorm(n)
  list(y = cumsum(sd_level * e1) + rnorm(n, sd = sd_y),
       x = cumsum(sd_level * e2) + rnorm(n, sd = sd_x))
}

n <- 150
h <- 12
gap <- (n - h + 1):n
reps <- 200
grid <- expand.grid(rho = c(0, 0.5, 0.8, 0.95), sd_x = c(0.25, 2))

set.seed(20261216)
rows <- list()
for (g in seq_len(nrow(grid))) {
  for (r in seq_len(reps)) {
    d <- simulate_pair(n, grid$rho[g], sd_x = grid$sd_x[g])
    y_obs <- d$y
    y_obs[gap] <- NA
    fits <- suppressWarnings(list(
      alone = fit_alone(y_obs),
      regression = fit_regression(y_obs, d$x),
      sutse = fit_sutse(y_obs, d$x)))
    for (m in names(fits)) {
      err <- fits[[m]]$pred$fit[gap] - d$y[gap]
      inside <- d$y[gap] >= fits[[m]]$pred$lwr[gap] &
        d$y[gap] <= fits[[m]]$pred$upr[gap]
      rows[[length(rows) + 1]] <- data.frame(
        rho = grid$rho[g], sd_x = grid$sd_x[g], rep = r, model = m,
        mse = mean(err^2), cover = mean(inside),
        converged = fits[[m]]$optim$convergence == 0)
    }
  }
  cat("done rho =", grid$rho[g], "sd_x =", grid$sd_x[g], "\n")
}
out <- do.call(rbind, rows)
write.csv(out, "results/simulation.csv", row.names = FALSE)

summ <- aggregate(cbind(mse, cover, converged) ~ model + rho + sd_x, out, mean)
summ$rmse <- sqrt(summ$mse)
print(summ[, c("sd_x", "rho", "model", "rmse", "cover", "converged")])
