# Three ways to predict the missing tail of y with KFAS.
#
# In every function `y` is the short series, already padded with NA out to the
# length of `x`, the series observed to the present. `period` is the seasonal
# period (12 for monthly, 4 for quarterly) or NULL for no seasonal component.
# Each function returns the fitted model, the optimiser output and a data frame
# of predictions for y at every time point (fit, lwr, upr).

suppressPackageStartupMessages(library(KFAS))

# Variance of the changes in z that the starting values are scaled to.
# Without a seasonal period it is the variance of the period-to-period
# changes. With one, the seasonal pattern is differenced out first (each
# value minus the value one year before), because the swings of a strong
# seasonal pattern would otherwise swamp everything else. Started from the
# plain changes, the optimiser often stops at a poor solution for a model
# with a drifting seasonal pattern: irregular variance zero, with the
# seasonal component soaking up the month-to-month noise.
change_var <- function(z, period = NULL) {
  z <- as.numeric(z)
  v <- if (is.null(period)) NA else {
    stats::var(diff(diff(z, lag = period)), na.rm = TRUE)
  }
  if (!is.finite(v) || v <= 0) v <- stats::var(diff(z), na.rm = TRUE)
  v
}

# Starting values for the log-variances, taken from the scale of the data:
# one for the level disturbance and one for the irregular.
start_logvar <- function(z, period = NULL) {
  log(change_var(z, period) / if (is.null(period)) c(10, 2) else c(10, 4))
}

# Starting value for the log-variance of a seasonal (or slope) disturbance.
# These components change slowly, so the start is small.
start_logvar_seas <- function(z, period = NULL) {
  log(change_var(z, period) / 200)
}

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

# Predictions of y from a fitted joint model of (y, x).
#
# Where y is missing, predict() in KFAS returns the level and seasonal of y
# and stops there. If the two irregulars are correlated, the irregular of x
# in that month also says something about the irregular of y, and predict()
# leaves that out. This function puts it in. With c = H[y,x] / H[x,x], and
# z_y, z_x the rows of Z that pick out the components of each series, the
# prediction for a month where y is missing and x is observed is
#
#   z_y a + c * (x - z_x a)
#
# where a is the smoothed state, and its variance is
#
#   (z_y - c z_x) V (z_y - c z_x)' + H[y,y] - H[y,x]^2 / H[x,x]
#
# where V is the variance of the smoothed state. This is exact: it is what
# KFAS gives for the model of (y - c x, x), whose irregulars are uncorrelated.
predict_joint <- function(model, level = 0.9) {
  out <- as_pred(predict(model, interval = "prediction", level = level)$y)
  H <- model$H[, , 1]
  miss <- which(is.na(model$y[, 1]) & !is.na(model$y[, 2]))
  if (!length(miss) || H[2, 2] <= 0) return(out)
  cf <- H[1, 2] / H[2, 2]
  kfs <- KFS(model, smoothing = "state")
  zc <- model$Z[1, , 1] - cf * model$Z[2, , 1]
  z <- stats::qnorm(1 - (1 - level) / 2)
  for (t in miss) {
    m <- sum(zc * kfs$alphahat[t, ]) + cf * model$y[t, 2]
    s <- sqrt(drop(zc %*% kfs$V[, , t] %*% zc) + H[1, 1] - H[1, 2]^2 / H[2, 2])
    out[t, ] <- c(m, m - z * s, m + z * s)
  }
  out
}

# The univariate models take seasonal = "fixed" (the pattern never changes) or
# "drifting" (the pattern follows a random walk of its own, one more variance
# to estimate), and trend = "level" (a random-walk level) or "slope" (a level
# with a growth rate that is itself a random walk, one more variance again).
# Starting values go in the order KFAS wants them: level, slope, seasonal,
# irregular.
univariate_parts <- function(y, period, seasonal, trend) {
  drifting <- !is.null(period) && seasonal == "drifting"
  s <- start_logvar(y, period)
  list(q_seas = if (drifting) NA else 0,
       trend = if (trend == "slope") {
         quote(SSMtrend(2, Q = list(NA, NA)))
       } else quote(SSMtrend(1, Q = NA)),
       inits = c(s[1],
                 if (trend == "slope") start_logvar_seas(y, period),
                 if (drifting) start_logvar_seas(y, period),
                 s[2]))
}

# Baseline: y on its own. Local level, seasonal, irregular.
fit_alone <- function(y, period = NULL, level = 0.9,
                      seasonal = c("fixed", "drifting"),
                      trend = c("level", "slope")) {
  seasonal <- match.arg(seasonal)
  trend <- match.arg(trend)
  u <- univariate_parts(y, period, seasonal, trend)
  f <- y ~ 0
  f[[3]] <- u$trend
  if (!is.null(period)) {
    f[[3]] <- call("+", f[[3]], bquote(SSMseasonal(.(period), Q = .(u$q_seas))))
  }
  model <- SSModel(f, H = NA)
  fit <- check_fit(fitSSM(model, inits = u$inits, method = "BFGS"),
                   "fit_alone")
  pred <- predict(fit$model, interval = "prediction", level = level)
  list(model = fit$model, optim = fit$optim.out, pred = as_pred(pred),
       template = model)
}

# Route 1: x enters as a regressor with a fixed coefficient.
# x must have no missing values. It may be a matrix with one column per
# related series (or per lag of one), in which case `beta` has one
# coefficient per column.
fit_regression <- function(y, x, period = NULL, level = 0.9,
                           seasonal = c("fixed", "drifting"),
                           trend = c("level", "slope")) {
  seasonal <- match.arg(seasonal)
  trend <- match.arg(trend)
  stopifnot(length(y) == NROW(x), !anyNA(x))
  u <- univariate_parts(y, period, seasonal, trend)
  f <- y ~ x
  f[[3]] <- call("+", f[[3]], u$trend)
  if (!is.null(period)) {
    f[[3]] <- call("+", f[[3]], bquote(SSMseasonal(.(period), Q = .(u$q_seas))))
  }
  model <- SSModel(f, H = NA)
  fit <- check_fit(fitSSM(model, inits = u$inits, method = "BFGS"),
                   "fit_regression")
  pred <- predict(fit$model, interval = "prediction", level = level)
  beta <- coef(KFS(fit$model))[1, seq_len(NCOL(x))]
  list(model = fit$model, optim = fit$optim.out, pred = as_pred(pred),
       beta = if (is.null(colnames(x))) unname(beta) else setNames(beta, colnames(x)),
       template = model)
}

# Route 2: both series are responses. Each has its own level, seasonal and
# irregular; the two level disturbances are correlated, and so are the two
# irregulars. Either series may contain NA.
#
# `seasonal` sets how the two seasonal patterns behave:
#   "fixed"       neither pattern changes over time;
#   "independent" each pattern drifts, and the two drift separately;
#   "linked"      each pattern drifts, and the two drifts are correlated, so a
#                 change in the seasonal pattern of x says something about
#                 the seasonal pattern of y.
#
# The likelihood of this model can have more than one peak. With nstart > 1
# the fit is repeated from randomly shifted starting values and the one with
# the highest likelihood is kept; `loglik_starts` holds the log-likelihood
# from every start. Call set.seed() first to make the result repeatable.
fit_sutse <- function(y, x, period = NULL, level = 0.9,
                      seasonal = c("fixed", "independent", "linked"),
                      nstart = 1) {
  seasonal <- match.arg(seasonal)
  stopifnot(length(y) == length(x))
  if (is.null(period)) seasonal <- "fixed"
  Y <- cbind(y = as.numeric(y), x = as.numeric(x))
  if (stats::is.ts(x)) Y <- stats::ts(Y, start = stats::start(x),
                                      frequency = stats::frequency(x))
  Qs <- switch(seasonal,
               fixed = matrix(0, 2, 2),
               independent = diag(NA_real_, 2),
               linked = matrix(NA_real_, 2, 2))
  f <- if (is.null(period)) {
    Y ~ SSMtrend(1, Q = list(matrix(NA, 2, 2)))
  } else {
    Y ~ SSMtrend(1, Q = list(matrix(NA, 2, 2))) +
      SSMseasonal(period, Q = Qs, type = "distinct")
  }
  model <- SSModel(f, H = matrix(NA, 2, 2))
  # fitSSM's default update function builds the NA entries of Q, and then of
  # H, from a Cholesky factor. For each matrix the parameter vector holds the
  # diagonal entries of the factor on a log-variance scale, in the order the
  # components appear in the model, followed by the off-diagonal entries.
  sy <- start_logvar(y, period); sx <- start_logvar(x, period)
  q_diag <- c(sy[1], sx[1])
  q_off <- 0
  if (seasonal != "fixed") {
    q_diag <- c(q_diag, start_logvar_seas(y, period),
                start_logvar_seas(x, period))
  }
  if (seasonal == "linked") q_off <- c(q_off, 0)
  inits <- c(q_diag, q_off, sy[2], sx[2], 0)
  fit <- fitSSM(model, inits = inits, method = "BFGS")
  logliks <- -fit$optim.out$value
  for (i in seq_len(nstart - 1)) {
    alt <- tryCatch(fitSSM(model, inits = inits + rnorm(length(inits)),
                           method = "BFGS"), error = function(e) NULL)
    if (is.null(alt)) next
    logliks <- c(logliks, -alt$optim.out$value)
    if (alt$optim.out$value < fit$optim.out$value) fit <- alt
  }
  fit <- check_fit(fit, "fit_sutse")
  Q <- fit$model$Q[1:2, 1:2, 1]
  H <- fit$model$H[, , 1]
  dimnames(Q) <- dimnames(H) <- list(c("y", "x"), c("y", "x"))
  out <- list(model = fit$model, optim = fit$optim.out,
              pred = predict_joint(fit$model, level),
              Q = Q, H = H, template = model, loglik_starts = logliks)
  if (!is.null(period)) {
    out$Q_seasonal <- fit$model$Q[3:4, 3:4, 1]
    dimnames(out$Q_seasonal) <- dimnames(Q)
  }
  out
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
#
# With drifting = TRUE the test also scores the versions whose seasonal
# pattern changes over time: y alone, the regression, and the joint model
# with independent and with linked seasonal drift.
holdout_test <- function(y, x, period = NULL, h = 12, level = 0.9,
                         drifting = FALSE) {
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
  if (drifting && !is.null(period)) {
    fits <- c(fits, list(
      alone_drifting = fit_alone(y_obs, period, level, "drifting"),
      regression_drifting = fit_regression(y_obs, x_cut, period, level,
                                           "drifting"),
      sutse_independent = fit_sutse(y_obs, x_cut, period, level,
                                    "independent"),
      sutse_linked = fit_sutse(y_obs, x_cut, period, level, "linked")))
  }
  t(sapply(fits, function(f) score(f$pred, truth, gap)))
}
