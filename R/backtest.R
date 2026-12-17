# Rolling-origin backtest on the pre-law seat belt data.
#
# At each origin the last `h` months of rear-seat casualties are hidden and
# predicted five ways: the three models of the guide, and the joint model
# with seasonal patterns that drift, independently or linked across the two
# series. Writes results/backtest.csv.

source("R/models.R")

sb <- window(log(Seatbelts[, c("rear", "front")]), end = c(1982, 12))
y <- sb[, "rear"]
x <- sb[, "front"]
h <- 12
ends <- seq(96, nrow(sb), by = 6)   # last month of each test window

rows <- list()
for (end in ends) {
  idx <- 1:end
  gap <- (end - h + 1):end
  y_full <- window(y, end = time(y)[end])
  x_part <- window(x, end = time(x)[end])
  y_obs <- y_full
  y_obs[gap] <- NA
  fits <- list(alone = fit_alone(y_obs, 12),
               regression = fit_regression(y_obs, x_part, 12),
               sutse = fit_sutse(y_obs, x_part, 12),
               sutse_independent = fit_sutse(y_obs, x_part, 12,
                                             seasonal = "independent"),
               sutse_linked = fit_sutse(y_obs, x_part, 12,
                                        seasonal = "linked"))
  for (m in names(fits)) {
    rows[[length(rows) + 1]] <- data.frame(
      end = end, model = m, t(score(fits[[m]]$pred, as.numeric(y_full), gap)))
  }
}
out <- do.call(rbind, rows)
write.csv(out, "results/backtest.csv", row.names = FALSE)
print(aggregate(cbind(rmse, width, cover) ~ model, out, mean))
