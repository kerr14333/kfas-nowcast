

# Filling the recent gap in one series from a related one, with KFAS

You have two related time series. One of them, call it `x`, runs to the
present. The other, `y`, stops some months earlier. The R package
[KFAS](https://cran.r-project.org/package=KFAS) can predict `y` over the
months where only `x` exists. What follows is a worked example, with a check
on whether `x` is helping at all.

Forecasters call this a ragged edge, and predicting the lagging series up to
the present is often called nowcasting. The guide uses "the gap" for the
months where `y` is missing.

This file is built from `guide.Rmd`, so every number, table and figure in it
was produced by running the code, not typed in by hand. The models are also
wrapped up as functions in [`R/models.R`](R/models.R) (`fit_alone`,
`fit_regression`, `fit_sutse`), which the later sections and
[`example.R`](example.R) use.

## The idea

A state space model describes each observation as the sum of unobserved
components that evolve over time: a level, a seasonal pattern, and noise,
which this literature calls the irregular. The random shocks that move the
level from one period to the next are called disturbances. The Kalman filter
estimates the components at each time point from the observations up to then,
and the smoother revises those estimates using the whole sample. A missing
observation needs no special treatment: the filter skips the update for that
time point and carries the components forward.

So the recipe has two steps. Pad `y` with `NA` out to the present, and build a
model in which `x` tells you something about `y`. KFAS then returns a
prediction and an interval for every `NA`.

There are two ways to let `x` inform `y`.

1. **Regression.** `x` is an explanatory variable in a model for `y`. The model
   is univariate and `x` is treated as a known number.
2. **Joint model.** `y` and `x` are both responses in a bivariate model, each
   with its own components, and the components are correlated across the two
   series. This is known as a seemingly unrelated time series equations (SUTSE)
   model.

A third model, `y` on its own with no help from `x`, is the baseline. If
neither of the first two beats it, `x` is not worth using. The way to find out
is to hide a stretch of `y` that you do have, predict it, and compare. The
example below does that by hand, and `holdout_test` in `R/models.R` does it
for your own data.

## Example data

`Seatbelts` ships with R. It holds monthly counts of car occupants killed or
seriously injured in Great Britain from January 1969 to December 1984. Two of
its columns are front-seat passengers (`front`) and rear-seat passengers
(`rear`). They share the same roads, weather and traffic, so they move
together.

Wearing a seat belt in the front became compulsory on 31 January 1983. That
changed the relationship between the two series, and a [later
section](#when-it-goes-wrong) uses it to show the method failing. The main
example avoids the problem by using only the data up to December 1982.

`rear` plays the short series. Its last 24 months are hidden and then
predicted.


``` r
sb <- window(log(Seatbelts[, c("rear", "front")]), end = c(1982, 12))
x <- sb[, "front"]
y_true <- sb[, "rear"]

n <- length(x)
gap <- (n - 23):n          # the 24 months to hide
y <- y_true
y[gap] <- NA
```

Both series are in logs. Counts like these swing more when their level is
higher, and logs make the swings roughly constant in size, which is what the
models below assume.

![plot of chunk plot-data](figures/plot-data-1.png)

## Baseline: `y` on its own

The baseline is a basic structural model: a level that follows a random walk,
a seasonal pattern and an irregular term.


``` r
alone_model <- SSModel(y ~ SSMtrend(1, Q = NA) + SSMseasonal(12, Q = 0), H = NA)
alone_fit <- fitSSM(alone_model, inits = start_logvar(y), method = "BFGS")
alone_pred <- predict(alone_fit$model, interval = "prediction", level = 0.9)
```

Three things in this code recur in every model in the guide.

`NA` in `Q` or `H` marks a variance to be estimated. `Q` is the variance of
the disturbance that moves a component from one month to the next, and `H` is
the variance of the irregular. `SSMtrend(1, ...)` is a trend with one
component, the level; `SSMtrend(2, ...)` would add a slope.
`SSMseasonal(12, Q = 0)` fixes the seasonal
pattern so it does not change over time, which saves a parameter and is
reasonable for a series this short.

`fitSSM` estimates the `NA` variances by maximum likelihood. It needs starting
values on a log scale, one per `NA`, with `Q` before `H`. `start_logvar` in
`R/models.R` returns two: the log of the variance of the month-to-month
changes in the data, divided by 10 for the level and by 2 for the irregular.
These are rough guesses that put the optimiser in the right region. The
fitted model is in `alone_fit$model`, and `alone_fit$optim.out$convergence`
is 0 if the optimiser finished normally.

`predict` with no new data returns a value for every time point. Where `y` is
missing, that value is the model's prediction given all the data, and
`interval = "prediction"` adds an interval for the observation itself, noise
included.

Over the gap this model can only hold the last estimated level and repeat the
seasonal pattern. Its interval widens every month because the level could have
drifted anywhere.

## Route 1: `x` as a regressor

Add `x` to the right-hand side.


``` r
reg_model <- SSModel(y ~ x + SSMtrend(1, Q = NA) + SSMseasonal(12, Q = 0), H = NA)
reg_fit <- fitSSM(reg_model, inits = start_logvar(y), method = "BFGS")
reg_pred <- predict(reg_fit$model, interval = "prediction", level = 0.9)

beta <- coef(KFS(reg_fit$model))[1, "x"]
beta
```

```
#>         x 
#> 0.7931499
```

KFAS treats the regression coefficient as one more unobserved component, one
that happens never to change. So it is not among the parameters `fitSSM`
returns. `KFS` runs the filter and smoother on the fitted model, and `coef`
extracts the smoothed components, one row per month. The coefficient is the
same in every row, so the code takes the first.

The model now says that `y` is `beta` times `x`, plus a level, a seasonal
pattern and noise of its own. The level picks up whatever slow movement in `y`
is not shared with `x`. In the gap, `x` is still observed, so the prediction
follows it. Because both series are in logs, the coefficient reads as an
elasticity: a 1% rise in front-seat casualties goes with a 0.79% rise
in rear-seat casualties.

This route needs `x` to have no missing values anywhere, and it takes `x` at
face value. If `x` is itself a noisy measurement, the noise passes straight
into the prediction of `y`, scaled by `beta`.

## Route 2: a joint model

Here both series go on the left-hand side.


``` r
Y <- cbind(y = y, x = x)
sutse_model <- SSModel(
  Y ~ SSMtrend(1, Q = list(matrix(NA, 2, 2))) +
    SSMseasonal(12, Q = matrix(0, 2, 2), type = "distinct"),
  H = matrix(NA, 2, 2))

inits <- c(start_logvar(y)[1], start_logvar(x)[1], 0,
           start_logvar(y)[2], start_logvar(x)[2], 0)
sutse_fit <- fitSSM(sutse_model, inits = inits, method = "BFGS")
sutse_pred <- predict(sutse_fit$model, interval = "prediction", level = 0.9)$y
```

Each series gets its own level, its own seasonal pattern
(`type = "distinct"`) and its own irregular. What ties them together is that
`Q` and `H` are now 2 by 2 covariance matrices. An `NA` matrix asks KFAS to
estimate both variances and the covariance, so there are six parameters: three
for the level disturbances and three for the irregulars. The starting vector
gives two log-variances and a zero for each matrix, `Q` first. `SSMtrend`
wants its `Q` as a list with one entry per trend component, which is why the
matrix is wrapped in `list()`. With two responses `predict` returns a list
with one element per series, and `$y` picks out the predictions for `y`.

The estimated correlations show how the series are linked. KFAS stores `Q`
for all the components together and with a third dimension for time, so the
level block is the first two rows and columns of the first slice.


``` r
Q <- sutse_fit$model$Q[1:2, 1:2, 1]
H <- sutse_fit$model$H[, , 1]
c(level = cov2cor(Q)[1, 2], irregular = cov2cor(H)[1, 2])
```

```
#>     level irregular 
#> 0.9106546 0.6483500
```

The two levels move almost in step, and the month-to-month noise is correlated
too. In the gap, the smoother sees `x` and works out how much of its movement
is level and how much is noise. It then moves the level of `y` by the amount
the level correlation implies, and the noise of `y` by the amount the
irregular correlation implies.

That is the practical difference from Route 1. The regression applies one
coefficient to all of `x`. The joint model in effect applies a different
coefficient to each component:


``` r
c(level = Q[1, 2] / Q[2, 2], irregular = H[1, 2] / H[2, 2])
```

```
#>     level irregular 
#> 0.6133807 0.8909483
```

The joint model also accepts missing values in `x`, and its intervals allow
for the fact that `x` is noisy. The price is more parameters, a likelihood
that is harder to maximise, and more sensitivity to starting values.

## Results on the hidden 24 months


|Model         |RMSE  |Mean 90% interval width |Coverage |
|:-------------|:-----|:-----------------------|:--------|
|y alone       |0.105 |0.398                   |92%      |
|regression    |0.072 |0.281                   |96%      |
|joint (SUTSE) |0.094 |0.350                   |92%      |

RMSE is the root mean squared error of the predictions against the hidden
values, in log units, so 0.07 is an error of
about 7%. Coverage is the share of
the 24 hidden values that fell inside the 90% interval.

![plot of chunk plot-compare](figures/plot-compare-1.png)

Both routes beat the baseline, and the regression beats the joint model. The
baseline's interval fans out with the horizon. The regression's stays almost
flat because `x` pins the prediction down every month.

## A backtest, because one window is not much evidence

Twenty-four months from one stretch of history could flatter any of the three
models. [`R/backtest.R`](R/backtest.R) repeats the exercise at
13 different end dates
between 1976 and 1982, hiding the last 12 months of `rear` each time. The
windows overlap, so they are not independent tests, but they cover different
conditions.


|Model         |Mean RMSE |Mean 90% interval width |Coverage |
|:-------------|:---------|:-----------------------|:--------|
|y alone       |0.111     |0.382                   |88%      |
|regression    |0.078     |0.277                   |92%      |
|joint (SUTSE) |0.100     |0.346                   |90%      |



The ranking holds up. The regression had a lower RMSE than the baseline in
13 of the 13 windows and the joint model in 11.

On this data the simpler route is the better one. The coverage figures are
close to the nominal 90%, though with so few windows they are rough.

## When does a second series help?

The seat belt data give one answer for one pair of series.
[`R/simulate.R`](R/simulate.R) asks the question more generally, on simulated
data where the truth is known. Each simulated pair is 150 points long. Both
series are a random-walk level plus noise, and the last 12 points of `y` are
hidden. Two settings vary:

- the correlation between the two level disturbances, from 0 (unrelated
  series) to 0.95;
- how noisy `x` is. Its noise standard deviation is either 0.25 (a clean
  series) or 2 (a noisy one), against a standard deviation of 1 for the level
  disturbances and for the noise in `y`.

There are 200 simulated pairs for each combination.


| Level correlation|Regression, clean x |Joint, clean x |Regression, noisy x |Joint, noisy x |
|-----------------:|:-------------------|:--------------|:-------------------|:--------------|
|              0.00|1.00                |1.01           |1.00                |1.03           |
|              0.50|0.92                |0.93           |0.97                |0.95           |
|              0.80|0.71                |0.72           |0.92                |0.77           |
|              0.95|0.45                |0.45           |0.88                |0.62           |

Each entry is the model's RMSE over the gap divided by the RMSE of `y` alone
on the same simulated data, so 1.00 means no gain and 0.50 means the error was
halved.

![plot of chunk plot-sim](figures/plot-sim-1.png)

Reading the table:

The gain depends on the level correlation and is small until that correlation
is high. At 0.5 the best model cuts the error by less than a tenth. At 0.95
with a clean `x` it cuts it by more than half.

When `x` is clean, the two routes perform the same, and the regression is the
easier one to fit and explain.

When `x` is noisy and the level correlation is 0.8 or more, the joint model
is clearly better. The regression cannot
tell level from noise in `x`, so its coefficient is pulled towards zero and
much of the information is lost. The joint model separates the two.

With unrelated series neither route helps. The regression costs nothing,
because its coefficient is estimated near zero. The joint model is slightly
worse than the baseline, the cost of estimating four extra parameters that
are not needed.



Coverage of the 90% intervals was between 87% and
90% across all models and settings, at or a little below the
nominal 90%.
The intervals treat the estimated variances as if they were the true ones and
so leave out one source of uncertainty. Expect intervals from any of these
models to be slightly too narrow on average, more so with short series. The
seat belt results above do not show it, but they rest on far fewer cases.

Two cautions on carrying this over to real data. The simulation is simpler
than the seat belt series: its irregulars are independent across the two
series, where the seat belt irregulars had a correlation of
0.65, and it has no seasonal pattern. So it does not
explain why the regression beat the joint model there. And you usually cannot
tell in advance whether your `x` counts as clean or noisy. The holdout test
on your own data settles which route to use; the simulation only says what to
expect.

## When it goes wrong

Both routes assume the relationship between the series is the same in the gap
as it was before. Nothing in `y` can warn you if that stops being true,
because `y` is not there.

The seat belt law is an example. From February 1983 front-seat casualties
fell sharply. Rear-seat passengers were not covered by the law and their
casualties did not fall. Repeating the exercise on the full series, with
`rear` hidden for 1983 and 1984:


``` r
sb_all <- log(Seatbelts[, c("rear", "front")])
x2 <- sb_all[, "front"]
y2_true <- sb_all[, "rear"]
gap2 <- (length(x2) - 23):length(x2)
y2 <- y2_true
y2[gap2] <- NA

law <- list(alone = fit_alone(y2, 12),
            regression = fit_regression(y2, x2, 12),
            sutse = fit_sutse(y2, x2, 12))
```


|Model         |RMSE  |Mean 90% interval width |Coverage |
|:-------------|:-----|:-----------------------|:--------|
|y alone       |0.116 |0.386                   |83%      |
|regression    |0.315 |0.282                   |8%       |
|joint (SUTSE) |0.260 |0.348                   |21%      |

![plot of chunk plot-law](figures/plot-law-1.png)

The models that use `x` follow the front-seat series down and miss badly, and
their intervals are narrow, so they are confidently wrong. The baseline,
which ignores `x`, is the best of the three here.

The data alone cannot settle this. The drop in `x` in February 1983 is plain
to see, but a drop in `x` is exactly what the model expects `y` to follow, and
without `y` there is no way to check whether it did. What catches the problem
is knowing the two series: before relying on `x`, ask whether anything has
happened since `y` stopped that would affect one series and not the other.

## Using this on your own data

[`example.R`](example.R) is a template. Put your series where it says and run
it. The steps are:

1. Put the two series on the same dates and frequency as `ts` objects, for
   example `ts(values, start = c(2010, 1), frequency = 12)`, and pad `y` with
   `NA` to the length of `x`. The models here need both series at the same
   frequency.
2. Plot them. Take logs if the swings grow with the level. If the series are
   on very different scales, logs or a rescaling will also help the optimiser.
3. Run `holdout_test`, which hides the last stretch of `y` that you do have
   and scores all three models on it. Use a hidden stretch about as long as
   your real gap.
4. One holdout is weak evidence. If `y` is long enough, repeat the test at
   several earlier cut-off points, as `R/backtest.R` does for the seat belt
   data, and look at how often each model beats the baseline.
5. If a model that uses `x` beats the baseline consistently, refit it on all
   the data and read the predictions for the gap. If not, use the baseline.
6. Check the fit. With `fit <- fit_regression(y, x, period)` or
   `fit_sutse(y, x, period)`, `fit$optim$convergence` should be 0 (the
   functions warn if it is not). `fit$beta` is the regression coefficient, and
   `cov2cor(fit$Q)` and `cov2cor(fit$H)` are the joint model's correlations. A
   coefficient with the wrong sign, or a level correlation of exactly 1 or -1,
   is a sign the model is over-fitted or the optimiser has stopped at a
   boundary.
7. If you modelled logs, take `exp()` of the prediction and of both ends of
   the interval to get back to the original scale. The back-transformed
   prediction is a median, slightly below the mean.

## Variations

The models above are deliberately small. Some changes that are often needed:

A trend with a slope. Replace `SSMtrend(1, Q = NA)` with
`SSMtrend(2, Q = list(NA, NA))` for a level whose growth rate also evolves, or
`SSMtrend(2, Q = list(0, NA))` for a smoother trend. In the joint model each
`NA` becomes `matrix(NA, 2, 2)`.

A coefficient that changes over time. In Route 1, replace `x` in the formula
with `SSMregression(~ x, Q = NA)`. The coefficient then follows a random walk.
In the gap it stays at its last estimate and the interval widens to allow for
drift.

A lead or lag. If `x` moves before `y`, use lagged values of `x` as the
regressor. If you are not sure of the lag, include several and compare by
`holdout_test`.

A changing seasonal pattern. Use `Q = NA` in `SSMseasonal` (or a 2 by 2 `NA`
matrix in the joint model). This adds parameters and needs a longer series.

A common level. If the two series share a single underlying trend, the level
correlation in the joint model will be estimated close to 1. The model can
then be simplified so that one level drives both series, which needs a custom
`updatefn` in `fitSSM`. See the KFAS paper below for how to write one.

More than one related series. Both routes extend directly: more regressors in
Route 1, more columns in `Y` in Route 2. The number of covariance parameters
in the joint model grows quickly, so with several series the regression is
usually the practical choice.

## References

Durbin, J. and Koopman, S. J. (2012). *Time Series Analysis by State Space
Methods*, 2nd edition. Oxford University Press. The seat belt data are a
running example in the book, including a bivariate model of the front and rear
series.

Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the
Kalman Filter*. Cambridge University Press. Chapter 8 covers SUTSE and common
trend models.

Harvey, A. C. and Durbin, J. (1986). The effects of seat belt legislation on
British road casualties: a case study in structural time series modelling.
*Journal of the Royal Statistical Society, Series A*, 149(3), 187-227.

Helske, J. (2017). KFAS: Exponential family state space models in R. *Journal
of Statistical Software*, 78(10), 1-39.
[doi:10.18637/jss.v078.i10](https://doi.org/10.18637/jss.v078.i10)
