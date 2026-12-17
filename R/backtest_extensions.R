# Rolling-origin backtest of the refinements in R/extensions.R on the pre-law
# seat belt data, scored month by month through the gap.
#
# Origins are every 3 months. At each one the last `h` months of rear-seat
# casualties are hidden and predicted by every model. Writes
# results/backtest_extensions.csv (one row per origin, model and horizon) and
# results/backtest_multistart.csv (the log-likelihood from each start of the
# joint model).

source("R/models.R")
source("R/extensions.R")

sb <- window(log(Seatbelts[, c("rear", "front", "drivers")]), end = c(1982, 12))
h <- 12
ends <- seq(96, nrow(sb), by = 3)

one_origin <- function(end) {
  set.seed(20261217 + end)
  part <- window(sb, end = time(sb)[end])
  gap <- (end - h + 1):end
  truth <- as.numeric(part[, "rear"])
  y <- part[, "rear"]
  y[gap] <- NA
  x <- part[, "front"]
  # x and its value one month earlier; the first month has no lag, so the
  # fit starts in month 2 and its predictions are padded back to full length.
  lagged <- ts(cbind(front = x[-1], front_lag1 = x[-end]),
               start = time(x)[2], frequency = 12)
  y_trim <- ts(y[-1], start = time(x)[2], frequency = 12)
  pad <- function(p) rbind(NA, p)

  reg <- fit_regression(y, x, 12)
  joint <- fit_sutse(y, x, 12)
  multi <- fit_sutse(y, x, 12, nstart = 5)
  preds <- list(
    alone = fit_alone(y, 12)$pred,
    regression = reg$pred,
    sutse = joint$pred,
    split = fit_regression_split(y, x, 12)$pred,
    common_level = fit_common_level(y, x, 12)$pred,
    alone_slope = fit_alone(y, 12, trend = "slope")$pred,
    regression_slope = fit_regression(y, x, 12, trend = "slope")$pred,
    regression_two = fit_regression(y, part[, c("front", "drivers")], 12)$pred,
    regression_lag = pad(fit_regression(y_trim, lagged, 12)$pred),
    average = average_pred(reg$pred, joint$pred),
    sutse_multistart = multi$pred,
    regression_uncertain = predict_uncertain(reg),
    arima_alone = fit_arima(y, NULL, 12)$pred,
    arima_airline = fit_arima(y, x, 12)$pred,
    arima_dummies = fit_arima(y, x, 12, seasonal = "dummies")$pred)
  rows <- do.call(rbind, lapply(names(preds), function(m) {
    data.frame(end = end, model = m, horizon_errors(preds[[m]], truth, gap))
  }))
  list(rows = rows,
       starts = data.frame(end = end, start = seq_along(multi$loglik_starts),
                           loglik = multi$loglik_starts))
}

library(parallel)
cl <- makeCluster(max(1, min(length(ends), detectCores() - 2)))
invisible(clusterEvalQ(cl, {source("R/models.R"); source("R/extensions.R")}))
clusterExport(cl, c("sb", "h"))
res <- suppressWarnings(parLapplyLB(cl, ends, one_origin))
stopCluster(cl)

out <- do.call(rbind, lapply(res, `[[`, "rows"))
write.csv(out, "results/backtest_extensions.csv", row.names = FALSE)
write.csv(do.call(rbind, lapply(res, `[[`, "starts")),
          "results/backtest_multistart.csv", row.names = FALSE)

out$block <- cut(out$horizon, c(0, 4, 12), labels = c("1-4", "5-12"))
summ <- aggregate(err ~ model + block, out, function(e) sqrt(mean(e^2)))
print(reshape(summ, idvar = "model", timevar = "block", direction = "wide"))
