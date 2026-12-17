# Template for your own pair of series. Run from the repository root:
#   Rscript example.R
#
# Replace the block marked "your data" and keep the rest.

source("R/models.R")

# ---- your data ------------------------------------------------------------
# x: the series you have up to the present, no missing values.
# y: the series that stops early, padded with NA to the same length as x.
# Both should be ts objects with the same start and frequency. Take logs first
# if the series are positive and their swings grow with their level.
sb <- log(Seatbelts[, c("rear", "front")])
sb <- window(sb, end = c(1982, 12))
x <- sb[, "front"]
y <- sb[, "rear"]
y[time(y) >= 1981] <- NA        # pretend rear stops at the end of 1980
period <- 12                    # 12 monthly, 4 quarterly, NULL for none
# ---------------------------------------------------------------------------

# 1. Test on values you know: hide the last observed stretch of y, as long as
#    the real gap, and score the three models on it.
h <- sum(is.na(y))
cat("Holdout test (last", h, "observed values of y hidden):\n")
print(round(holdout_test(y, x, period, h = h), 3))
# If the seasonal pattern of your series changes over the years, add
# drifting = TRUE to score the versions that allow for it as well.

# 2. Fit on everything and predict the real gap.
fit <- fit_regression(y, x, period)    # or fit_sutse(y, x, period)
cat("\nConverged:", fit$optim$convergence == 0,
    " coefficient on x:", round(fit$beta, 3), "\n")
gap <- which(is.na(y))
nowcast <- data.frame(time = as.numeric(time(x))[gap], fit$pred[gap, ])
cat("\nNowcast of y over the gap (90% prediction interval):\n")
print(round(nowcast, 3), row.names = FALSE)
# The data here are logs, so exp() of fit, lwr and upr gives casualty counts.
