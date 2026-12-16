# Three ways to predict the missing tail of y with KFAS.
#
# In every function `y` is the short series, already padded with NA out to the
# length of `x`, the series observed to the present. `period` is the seasonal
# period (12 for monthly, 4 for quarterly) or NULL for no seasonal component.
# Each function returns the fitted model, the optimiser output and a data frame
# of predictions for y at every time point (fit, lwr, upr).

suppressPackageStartupMessages(library(KFAS))

# Starting values for the log-variances, taken from the scale of the data.
start_logvar <- function(z) log(stats::var(diff(z), na.rm = TRUE) / c(10, 2))

check_fit <- function(fit, label) {
  if (fit$optim.out$convergence != 0) {
    warning(label, ": optim did not converge (code ",
            fit$optim.out$convergence, ")", call. = FALSE)
  }
  fit
}

as_pred <- function(p) {
  data.frame(fit = as.numeric(p[, "fit"]),
             lwr = as.numeric(p[, "lwr"]),
             upr = as.numeric(p[, "upr"]))
}

# Baseline: y on its own. Local level, fixed seasonal, irregular.
fit_alone <- function(y, period = NULL, level = 0.9) {
  f <- if (is.null(period)) {
    y ~ SSMtrend(1, Q = NA)
  } else {
    y ~ SSMtrend(1, Q = NA) + SSMseasonal(period, Q = 0)
  }
  model <- SSModel(f, H = NA)
  fit <- check_fit(fitSSM(model, inits = start_logvar(y), method = "BFGS"),
                   "fit_alone")
  pred <- predict(fit$model, interval = "prediction", level = level)
  list(model = fit$model, optim = fit$optim.out, pred = as_pred(pred))
}

# Route 1: x enters as a regressor with a fixed coefficient.
# x must have no missing values.
fit_regression <- function(y, x, period = NULL, level = 0.9) {
  stopifnot(length(y) == length(x), !anyNA(x))
  f <- if (is.null(period)) {
    y ~ x + SSMtrend(1, Q = NA)
  } else {
    y ~ x + SSMtrend(1, Q = NA) + SSMseasonal(period, Q = 0)
  }
  model <- SSModel(f, H = NA)
  fit <- check_fit(fitSSM(model, inits = start_logvar(y), method = "BFGS"),
                   "fit_regression")
  pred <- predict(fit$model, interval = "prediction", level = level)
  list(model = fit$model, optim = fit$optim.out, pred = as_pred(pred),
       beta = unname(coef(KFS(fit$model))[1, "x"]))
}

# Route 2: both series are responses. Each has its own level, seasonal and
# irregular; the two level disturbances are correlated, and so are the two
# irregulars. Either series may contain NA.
fit_sutse <- function(y, x, period = NULL, level = 0.9) {
  stopifnot(length(y) == length(x))
  Y <- cbind(y = as.numeric(y), x = as.numeric(x))
  if (stats::is.ts(x)) Y <- stats::ts(Y, start = stats::start(x),
                                      frequency = stats::frequency(x))
  f <- if (is.null(period)) {
    Y ~ SSMtrend(1, Q = list(matrix(NA, 2, 2)))
  } else {
    Y ~ SSMtrend(1, Q = list(matrix(NA, 2, 2))) +
      SSMseasonal(period, Q = matrix(0, 2, 2), type = "distinct")
  }
  model <- SSModel(f, H = matrix(NA, 2, 2))
  # fitSSM's default update function builds each NA covariance matrix from a
  # Cholesky factor. The parameter vector holds, for Q and then for H, the two
  # diagonal entries of the factor on a log-variance scale followed by the
  # off-diagonal entry.
  sy <- start_logvar(y); sx <- start_logvar(x)
  inits <- c(sy[1], sx[1], 0, sy[2], sx[2], 0)
  fit <- check_fit(fitSSM(model, inits = inits, method = "BFGS"), "fit_sutse")
  pred <- predict(fit$model, interval = "prediction", level = level)
  Q <- fit$model$Q[1:2, 1:2, 1]
  H <- fit$model$H[, , 1]
  dimnames(Q) <- dimnames(H) <- list(c("y", "x"), c("y", "x"))
  list(model = fit$model, optim = fit$optim.out, pred = as_pred(pred$y),
       Q = Q, H = H)
}

# Accuracy of a prediction data frame over the hidden stretch `gap`.
score <- function(pred, truth, gap) {
  err <- pred$fit[gap] - truth[gap]
  c(rmse = sqrt(mean(err^2)),
    width = mean(pred$upr[gap] - pred$lwr[gap]),
    cover = mean(truth[gap] >= pred$lwr[gap] & truth[gap] <= pred$upr[gap]))
}

# Hide the last `h` observed values of y, predict them, and score all three
# models. Use this on your own data before trusting the real nowcast: it is
# the only check that uses values you actually know. x is cut off at the last
# observed y so the test has the same shape as the real problem.
holdout_test <- function(y, x, period = NULL, h = 12, level = 0.9) {
  last <- max(which(!is.na(y)))
  gap <- (last - h + 1):last
  truth <- as.numeric(y)[1:last]
  y_obs <- y[1:last]
  y_obs[gap] <- NA
  x_cut <- x[1:last]
  if (stats::is.ts(x)) {
    y_obs <- stats::ts(y_obs, start = stats::start(x), frequency = stats::frequency(x))
    x_cut <- stats::ts(x_cut, start = stats::start(x), frequency = stats::frequency(x))
  }
  fits <- list(alone = fit_alone(y_obs, period, level),
               regression = fit_regression(y_obs, x_cut, period, level),
               sutse = fit_sutse(y_obs, x_cut, period, level))
  t(sapply(fits, function(f) score(f$pred, truth, gap)))
}
