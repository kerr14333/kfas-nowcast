# Refinements to the three basic models. Source R/models.R first.
#
#   fit_regression_split  regression on the components of x, one coefficient each
#   fit_borrowed_seasonal y takes its seasonal pattern from x, rescaled
#   fit_common_level      joint model in which one level drives both series
#   average_pred          average of two sets of predictions
#   predict_uncertain     intervals that allow for the variances being estimates
#   monitor_x             one-step prediction errors of x over the gap
#   horizon_errors        prediction error at each month of the gap
#   fit_arima             regression with ARIMA errors (stats::arima)
#
# A trend with a slope, several regressors, and repeated starts for the joint
# model are options of the functions in R/models.R (trend = "slope", a matrix
# for x, nstart).

# The level, seasonal and irregular of x, from a univariate model of x alone.
split_series <- function(x, period = NULL, seasonal = c("fixed", "drifting")) {
  seasonal <- match.arg(seasonal)
  xfit <- suppressWarnings(fit_alone(x, period, seasonal = seasonal))
  sm <- coef(KFS(xfit$model))
  if (is.null(dim(sm))) {                  # a model with one state
    sm <- matrix(as.numeric(sm), dimnames = list(NULL, "level"))
  }
  x_level <- as.numeric(sm[, "level"])
  x_seas <- if (is.null(period)) 0 * x_level else as.numeric(sm[, "sea_dummy1"])
  parts <- cbind(level = x_level, irregular = as.numeric(x) - x_level - x_seas,
                 seasonal = x_seas)
  # If the model of x puts a variance at zero, the matching piece is zero to
  # within rounding error (and the seasonal piece is zero if there is no
  # period). A regressor like that has no information and its coefficient
  # can be anything, so the piece is dropped.
  flat <- apply(parts, 2, stats::sd) < 1e-4 * stats::sd(diff(as.numeric(x)))
  parts <- parts[, !flat, drop = FALSE]
  if (stats::is.ts(x)) parts <- stats::ts(parts, start = stats::start(x),
                                          frequency = stats::frequency(x))
  parts
}

# Split x into level, seasonal and irregular with a univariate model of its
# own, then regress y on the pieces. With a fixed seasonal pattern the
# seasonal piece of x repeats exactly and y's own seasonal absorbs it, so
# only the level and the irregular enter. With seasonal = "drifting" the
# seasonal piece enters too.
#
# `beta` is named by piece. A piece the model of x found no variation in is
# left out of the regression and of `beta`.
fit_regression_split <- function(y, x, period = NULL, level = 0.9,
                                 seasonal = c("fixed", "drifting")) {
  seasonal <- match.arg(seasonal)
  parts <- split_series(x, period, seasonal)
  # The seasonal piece of x is only useful beside y's own seasonal component
  # for the part of it that changes from year to year. If that part is
  # negligible the piece is a fixed pattern, y's own seasonal absorbs it, and
  # its coefficient is not identified.
  if ("seasonal" %in% colnames(parts)) {
    drift <- stats::sd(diff(as.numeric(parts[, "seasonal"]), lag = period))
    if (seasonal == "fixed" || drift < 0.01 * sqrt(change_var(x, period))) {
      parts <- parts[, colnames(parts) != "seasonal", drop = FALSE]
    }
  }
  stopifnot(ncol(parts) > 0)
  out <- fit_regression(y, parts, period, level, seasonal)
  out$parts <- parts
  out
}

# y takes its seasonal pattern from x. x is split with a drifting seasonal
# pattern, and y is modelled as lambda times the seasonal piece of x, plus a
# level and an irregular of its own. y has no seasonal component of its own:
# 1 seasonal parameter (lambda) where a pattern of its own needs period - 1.
# With pieces = "all" the level and irregular of x enter as regressors too,
# as in fit_regression_split.
fit_borrowed_seasonal <- function(y, x, period, level = 0.9,
                                  pieces = c("seasonal", "all")) {
  pieces <- match.arg(pieces)
  parts <- split_series(x, period, "drifting")
  stopifnot("seasonal" %in% colnames(parts))
  if (pieces == "seasonal") parts <- parts[, "seasonal", drop = FALSE]
  out <- fit_regression(y, parts, NULL, level)
  names(out$beta) <- colnames(parts)
  out$lambda <- out$beta[["seasonal"]]
  out$parts <- parts
  out
}

# Joint model with a single level. The level of y is a constant plus a
# loading times the level of x, so the covariance matrix of the level
# disturbances is q * (loading, 1)'(loading, 1), with q the level variance of
# x, and has two free parameters where fit_sutse has three. The fitted
# loading is returned as `loading`. Seasonal patterns are fixed and separate.
fit_common_level <- function(y, x, period = NULL, level = 0.9) {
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
  # pars[1] is the log-variance of the level disturbance of x. pars[2] is
  # the standard deviation of the level disturbance of y, with the sign of
  # the loading. Working with the loading itself makes the likelihood badly
  # scaled and the optimiser wanders off.
  update <- function(pars, model) {
    model$Q[1:2, 1:2, 1] <- tcrossprod(c(pars[2], exp(0.5 * pars[1])))
    U <- matrix(c(exp(0.5 * pars[3]), 0, pars[5], exp(0.5 * pars[4])), 2, 2)
    model$H[, , 1] <- crossprod(U)
    model
  }
  sy <- start_logvar(y, period); sx <- start_logvar(x, period)
  inits <- c(sx[1], exp(0.5 * sy[1]), sy[2], sx[2], 0)
  fit <- check_fit(fitSSM(model, inits = inits, updatefn = update,
                          method = "BFGS"), "fit_common_level")
  H <- fit$model$H[, , 1]
  dimnames(H) <- list(c("y", "x"), c("y", "x"))
  list(model = fit$model, optim = fit$optim.out,
       pred = predict_joint(fit$model, level),
       loading = fit$optim.out$par[2] / exp(0.5 * fit$optim.out$par[1]), H = H)
}

# Average two prediction data frames. The averaged interval is at least as
# wide as the true interval of the averaged prediction when each input
# interval is right (see the guide).
average_pred <- function(p1, p2) (p1 + p2) / 2

# The parametrisation fitSSM uses by default: every NA variance in Q, then
# every NA covariance in Q, then the same for H, through a Cholesky factor.
set_variances <- function(pars, model) {
  fill <- function(M, pars) {
    d <- which(is.na(diag(M)))
    if (!length(d)) return(list(M = M, used = 0))
    sub <- M[d, d, drop = FALSE]
    off <- which(upper.tri(sub) & is.na(sub))
    U <- matrix(0, length(d), length(d))
    diag(U) <- exp(0.5 * pars[seq_along(d)])
    U[off] <- pars[length(d) + seq_along(off)]
    M[d, d] <- crossprod(U)
    list(M = M, used = length(d) + length(off))
  }
  q <- fill(as.matrix(model$Q[, , 1]), pars)
  model$Q[, , 1] <- q$M
  h <- fill(as.matrix(model$H[, , 1]), pars[seq_along(pars) > q$used])
  model$H[, , 1] <- h$M
  model
}

# Predictions whose intervals allow for the variances being estimates.
# `fit` comes from fit_alone, fit_regression or fit_sutse. The parameters are
# drawn from a normal distribution centred on the estimates, with the inverse
# of the Hessian of the negative log-likelihood as covariance matrix. Each
# draw gives a prediction and a prediction variance; the result combines them
# by the law of total variance. A direction in which the likelihood is nearly
# flat (a variance estimated at zero, usually) is held at its estimate.
predict_uncertain <- function(fit, level = 0.9, nsim = 100, max_sd = 3) {
  p0 <- fit$optim$par
  nll <- function(p) -logLik(set_variances(p, fit$template))
  e <- eigen(stats::optimHess(p0, nll), symmetric = TRUE)
  keep <- e$values > 1 / max_sd^2
  z <- stats::qnorm(1 - (1 - level) / 2)
  one <- function(p) {
    m <- set_variances(p, fit$template)
    pr <- if (NCOL(m$y) > 1) predict_joint(m, level) else {
      as_pred(predict(m, interval = "prediction", level = level))
    }
    cbind(pr$fit, (pr$upr - pr$lwr) / (2 * z))
  }
  draws <- lapply(seq_len(nsim), function(i) {
    step <- e$vectors[, keep, drop = FALSE] %*%
      (rnorm(sum(keep)) / sqrt(e$values[keep]))
    tryCatch(one(p0 + as.numeric(step)), error = function(err) NULL)
  })
  draws <- Filter(function(d) !is.null(d) && all(is.finite(d)), draws)
  means <- sapply(draws, function(d) d[, 1])
  vars <- sapply(draws, function(d) d[, 2]^2)
  centre <- rowMeans(means)
  total_sd <- sqrt(rowMeans(vars) + apply(means, 1, stats::var))
  data.frame(fit = centre, lwr = centre - z * total_sd,
             upr = centre + z * total_sd)
}

# Standardised one-step prediction errors of x over the gap, from a model of
# x alone whose variances were estimated on the data before the gap. If
# nothing has changed they behave like independent standard normal draws, so
# a value beyond 3 or so says x has done something its own past did not
# prepare the model for.
monitor_x <- function(y, x, period = NULL) {
  last <- max(which(!is.na(y)))
  gap <- (last + 1):length(x)
  x_pre <- x
  x_pre[gap] <- NA
  m <- suppressWarnings(fit_alone(x_pre, period))$model
  m$y[] <- as.numeric(x)
  e <- as.numeric(rstandard(KFS(m), "recursive"))
  data.frame(index = gap, error = e[gap])
}

# Prediction error and interval hit at each month of the gap.
horizon_errors <- function(pred, truth, gap) {
  data.frame(horizon = seq_along(gap),
             err = pred$fit[gap] - truth[gap],
             width = pred$upr[gap] - pred$lwr[gap],
             inside = truth[gap] >= pred$lwr[gap] & truth[gap] <= pred$upr[gap])
}

# Regression with ARIMA errors, fitted with stats::arima (not KFAS).
#
#   y_t = beta * x_t + u_t, where u_t follows an ARIMA model.
#
# Without a seasonal period u_t is ARIMA(0,1,1). With one there are two
# choices:
#   "airline"  u_t is ARIMA(0,1,1)(0,1,1), the airline model, in which the
#              seasonal pattern can drift;
#   "dummies"  u_t is ARIMA(0,1,1) and the seasonal pattern is a fixed set of
#              monthly constants. This is the ARIMA form of fit_regression.
# Leave x out (NULL) for an ARIMA model of y alone. x may be a matrix. The
# missing stretch of y must be at the end.
fit_arima <- function(y, x = NULL, period = NULL, level = 0.9,
                      seasonal = c("airline", "dummies")) {
  seasonal <- match.arg(seasonal)
  n <- length(y)
  last <- max(which(!is.na(y)))
  stopifnot(last < n, is.null(x) || (NROW(x) == n && !anyNA(x)))
  gap <- (last + 1):n
  X <- if (is.null(x)) NULL else {
    m <- as.matrix(x)
    if (is.null(colnames(m))) colnames(m) <- paste0("x", seq_len(ncol(m)))
    m
  }
  k <- NCOL(X) * !is.null(X)
  if (!is.null(period) && seasonal == "dummies") {
    month <- factor((seq_len(n) - 1) %% period)
    X <- cbind(X, stats::model.matrix(~ month)[, -1, drop = FALSE])
  }
  seas <- if (!is.null(period) && seasonal == "airline") {
    list(order = c(0, 1, 1), period = period)
  } else list(order = c(0, 0, 0), period = NA)
  fit <- stats::arima(as.numeric(y)[1:last], order = c(0, 1, 1), seasonal = seas,
                      xreg = if (!is.null(X)) X[1:last, , drop = FALSE],
                      method = "ML")
  if (fit$code != 0) warning("fit_arima: optim did not converge", call. = FALSE)
  p <- predict(fit, n.ahead = length(gap),
               newxreg = if (!is.null(X)) X[gap, , drop = FALSE])
  z <- stats::qnorm(1 - (1 - level) / 2)
  pred <- data.frame(fit = c(as.numeric(y)[1:last] - as.numeric(residuals(fit)),
                             as.numeric(p$pred)),
                     lwr = c(rep(NA, last), as.numeric(p$pred - z * p$se)),
                     upr = c(rep(NA, last), as.numeric(p$pred + z * p$se)))
  list(model = fit, pred = pred, optim = list(convergence = fit$code),
       beta = if (k > 0) unname(coef(fit)[colnames(X)[seq_len(k)]]),
       theta = unname(coef(fit)["ma1"]))
}
