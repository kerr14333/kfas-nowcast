

# Filling the recent gap in one series from a related one, with KFAS

You have two related time series. One of them, call it `x`, runs to the
present. The other, `y`, stops some months earlier. The R package
[KFAS](https://cran.r-project.org/package=KFAS) can predict `y` over the
months where only `x` exists. This guide works through an example and shows
how to check whether `x` is helping.

Forecasters call this a ragged edge, and predicting the lagging series up to
the present is often called nowcasting. The guide uses "the gap" for the
months where `y` is missing.

The first sections build two models, test them against a baseline, and show
[a case where both fail](#when-it-goes-wrong). The rest covers [seasonal
patterns that are related](#related-seasonal-patterns), [nine
refinements](#nine-refinements), [an ARIMA version](#the-arima-version),
[taking the seasonal pattern of `y` from
`x`](#borrowing-the-seasonal-pattern-of-x), and a discussion of [why the
models came out as they did](#why-some-models-work-and-others-do-not). If you
want the procedure and not the evidence, read [the short
answer](#the-short-answer) below and then [Using this on your own
data](#using-this-on-your-own-data).

This file is built from `guide.Rmd`, so every table, figure and reported
result in it was produced by running the code, not typed in by hand. The models are also
wrapped up as functions in [`R/models.R`](R/models.R) (`fit_alone`,
`fit_regression`, `fit_sutse`), which the later sections and
[`example.R`](example.R) use.

GitHub and most Markdown viewers that support mathematics will render the
equations. A plain text viewer shows them as LaTeX source.

## The short answer

For readers who want the recommendation before the evidence:

1. Start with the regression of `y` on `x` ([Route 1](#route-1-x-as-a-regressor)).
   It has two variances to estimate, it fits in a fraction of a second, and in
   every test below it was as accurate as any other model except in one
   situation.
2. That situation is an `x` that carries a lot of noise of its own. Then use
   the [split regression](#2-regress-on-the-components-of-x), which gave the
   same accuracy as the [joint model](#route-2-a-joint-model) and is easier
   to fit. Use the joint model itself if `x` has missing values. The sign
   that you are in this situation is that the regression does worse than the
   other two in a holdout test.
3. Keep the seasonal pattern fixed unless you have ten years or more of `y`
   and a holdout test favours a [drifting
   pattern](#related-seasonal-patterns). A pattern that is wrongly held fixed
   was the costliest mistake in the simulations, but one that is wrongly
   allowed to drift cost almost nothing, so with a long series try both.
4. Whatever the model, [test it on a stretch of `y` you
   have](#using-this-on-your-own-data), hidden for as long as your real gap,
   and use `x` only if it beats `y` alone. Then [check `x` for a
   break](#7-watch-x-for-a-break) over the gap, and ask yourself whether
   anything has happened since `y` stopped that would affect one series and
   not the other. No model here survives that.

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
together from month to month, though their seasonal patterns differ: rear-seat
casualties peak in summer and front-seat casualties in December.

Wearing a seat belt in the front became compulsory on 31 January 1983. That
changed the relationship between the two series, and a [later
section](#when-it-goes-wrong) uses it to show the method failing. The main
example avoids the problem by using only the data up to December 1982.

`rear` is treated as the short series. Its last 24 months are hidden and then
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
a seasonal pattern and an irregular term. Writing $y_t$ for the value in month
$t$:

$$
\begin{aligned}
y_t &= \mu_t + \gamma_t + \varepsilon_t, & \varepsilon_t &\sim N(0, \sigma^2_\varepsilon) \\
\mu_{t+1} &= \mu_t + \eta_t, & \eta_t &\sim N(0, \sigma^2_\eta) \\
\gamma_{t+1} &= -\sum_{j=0}^{10} \gamma_{t-j}
\end{aligned}
$$

Here $\mu_t$ is the level, $\gamma_t$ the seasonal effect, $\varepsilon_t$ the
irregular and $\eta_t$ the level disturbance. The last line says that any 12
consecutive seasonal effects sum to zero, which makes the pattern repeat
exactly from year to year.


``` r
alone_model <- SSModel(y ~ SSMtrend(1, Q = NA) + SSMseasonal(12, Q = 0), H = NA)
alone_fit <- fitSSM(alone_model, inits = start_logvar(y, 12), method = "BFGS")
alone_pred <- predict(alone_fit$model, interval = "prediction", level = 0.9)
```

`NA` in `Q` or `H` marks a variance to be estimated. `Q` is the variance of
the disturbance that moves a component from one month to the next
($\sigma^2_\eta$ above), and `H` is the variance of the irregular
($\sigma^2_\varepsilon$). `SSMtrend(1, ...)` is a trend with one
component, the level; `SSMtrend(2, ...)` would add a slope.
`SSMseasonal(12, Q = 0)` fixes the seasonal
pattern so it does not change over time, which saves a variance to estimate.
Whether the pattern should be allowed to change is taken up in [a later
section](#related-seasonal-patterns), which finds that for these data it
makes no difference.

`fitSSM` estimates the `NA` variances by maximum likelihood. It needs starting
values on a log scale, one per `NA`, with `Q` before `H`. `start_logvar` in
`R/models.R` returns two. It takes the changes in the series from one month
to the next, after first subtracting from each value the value a year
earlier so that the seasonal pattern drops out, and returns the log of their
variance divided by 10 for the level and by 4 for the irregular. These are
rough guesses that put the optimiser in the right region. The yearly
subtraction matters more than it looks, and [a later
section](#starting-values-for-a-drifting-pattern) shows what happens without it. The
fitted model is in `alone_fit$model`, and `alone_fit$optim.out$convergence`
is 0 if the optimiser finished normally.

`predict` with no new data returns a value for every time point. Where `y` is
missing, that value is the model's prediction given all the data, and
`interval = "prediction"` adds an interval for the observation itself, noise
included.

Over the gap this model can only hold the last estimated level and repeat the
seasonal pattern. Its interval widens every month, because the variance of
the level grows by the same amount each month that passes without an
observation.

## Route 1: `x` as a regressor

Add `x` to the right-hand side. Only the first equation of the baseline
changes:

$$
y_t = \beta x_t + \mu_t + \gamma_t + \varepsilon_t
$$

The level and the seasonal pattern follow the same equations as before.


``` r
reg_model <- SSModel(y ~ x + SSMtrend(1, Q = NA) + SSMseasonal(12, Q = 0), H = NA)
reg_fit <- fitSSM(reg_model, inits = start_logvar(y, 12), method = "BFGS")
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

Here both series go on the left-hand side. The equations have the same shape
as the baseline, with a pair of values in place of each single value:

$$
\begin{aligned}
\begin{pmatrix} y_t \\ x_t \end{pmatrix} &= \boldsymbol{\mu}_t + \boldsymbol{\gamma}_t + \boldsymbol{\varepsilon}_t, & \boldsymbol{\varepsilon}_t &\sim N(\mathbf{0}, \Sigma_\varepsilon) \\
\boldsymbol{\mu}_{t+1} &= \boldsymbol{\mu}_t + \boldsymbol{\eta}_t, & \boldsymbol{\eta}_t &\sim N(\mathbf{0}, \Sigma_\eta) \\
\boldsymbol{\gamma}_{t+1} &= -\sum_{j=0}^{10} \boldsymbol{\gamma}_{t-j}
\end{aligned}
$$

Each bold symbol holds one entry for `y` and one for `x`, for example
$\boldsymbol\mu_t = (\mu_{y,t}, \mu_{x,t})'$. The link between the series is
in the two covariance matrices:

$$
\Sigma_\eta = \begin{pmatrix} \sigma^2_{\eta,y} & \sigma_{\eta,yx} \\ \sigma_{\eta,yx} & \sigma^2_{\eta,x} \end{pmatrix},
\qquad
\Sigma_\varepsilon = \begin{pmatrix} \sigma^2_{\varepsilon,y} & \sigma_{\varepsilon,yx} \\ \sigma_{\varepsilon,yx} & \sigma^2_{\varepsilon,x} \end{pmatrix}
$$

If both off-diagonal entries were zero, this would be two separate baseline
models and `x` would say nothing about `y`.


``` r
Y <- cbind(y = y, x = x)
sutse_model <- SSModel(
  Y ~ SSMtrend(1, Q = list(matrix(NA, 2, 2))) +
    SSMseasonal(12, Q = matrix(0, 2, 2), type = "distinct"),
  H = matrix(NA, 2, 2))

inits <- c(start_logvar(y, 12)[1], start_logvar(x, 12)[1], 0,
           start_logvar(y, 12)[2], start_logvar(x, 12)[2], 0)
sutse_fit <- fitSSM(sutse_model, inits = inits, method = "BFGS")
sutse_pred <- predict_joint(sutse_fit$model, level = 0.9)
```

Each series gets its own level, its own seasonal pattern
(`type = "distinct"`) and its own irregular. What ties them together is that
`Q` and `H` are now the 2 by 2 covariance matrices $\Sigma_\eta$ and
$\Sigma_\varepsilon$. An `NA` matrix asks KFAS to
estimate both variances and the covariance, so there are six parameters: three
for the level disturbances and three for the irregulars. The starting vector
gives two log-variances and a zero for each matrix, `Q` first. `SSMtrend`
wants its `Q` as a list with one entry per trend component, which is why the
matrix is wrapped in `list()`. The predictions come from `predict_joint` in
`R/models.R` and not straight from `predict`, for a reason given
[below](#what-predict-leaves-out).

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
#> 0.9105904 0.6484206
```

The two levels move almost in step, and the two irregulars are correlated
too. In the gap, the smoother works out how much of the movement in `x` is
level and how much is irregular. It then moves the level of `y` by the amount
the level correlation implies. The irregular of `y` should move by the amount
the irregular correlation implies, which takes an extra step described
[below](#what-predict-leaves-out).

Of the two links the second matters more on these data. The level
disturbances are small next to the irregulars (their standard deviations are
0.015 and 0.097 for `y`), so over a gap of a
year or two most of what there is to predict in `y` is irregular.

That is the practical difference from Route 1. The regression applies one
coefficient to all of `x`. The joint model in effect applies a different
coefficient to each component, the covariance with `x` divided by the variance
of `x`:

$$
\beta_\mu = \frac{\sigma_{\eta,yx}}{\sigma^2_{\eta,x}},
\qquad
\beta_\varepsilon = \frac{\sigma_{\varepsilon,yx}}{\sigma^2_{\varepsilon,x}}
$$


``` r
c(level = Q[1, 2] / Q[2, 2], irregular = H[1, 2] / H[2, 2])
```

```
#>     level irregular 
#> 0.6136545 0.8909964
```

The joint model also accepts missing values in `x`, and its intervals allow
for the fact that `x` is noisy. In return it has more parameters and a
likelihood that is harder to maximise and can have several peaks ([refinement
9](#9-several-starting-values-for-the-joint-model)).

### What `predict` leaves out

For a month where `y` is missing, `predict` in KFAS returns the estimated
level plus seasonal of `y`, which KFAS calls the signal, and nothing for the
irregular. In a univariate model that is right, because the irregular of a
missing month cannot be predicted. In the joint model it is not. `x` is
observed that month, so its irregular can be estimated, and the two
irregulars are correlated. Leaving that out throws away the second of the two
component coefficients above.

KFAS stacks all the components of both series, the two levels and the
seasonal effects, into one vector $\boldsymbol\alpha_t$, called the state.
Each series is a fixed combination of the entries of the state plus its
irregular. Write $\mathbf z_y$ and $\mathbf z_x$ for the two combinations
(they are the rows of the matrix `Z` in the fitted model), so that
$y_t = \mathbf z_y' \boldsymbol\alpha_t + \varepsilon_{y,t}$, and write
$\beta_\varepsilon = \sigma_{\varepsilon,yx} / \sigma^2_{\varepsilon,x}$ for the
irregular coefficient. The smoother returns an estimate
$\hat{\boldsymbol\alpha_t}$ of the state given all the data, and the variance
$V_t$ of that estimate. The full prediction and its variance are

$$
\begin{aligned}
\hat{y}_t &= \mathbf{z}_y' \hat{\boldsymbol{\alpha}}_t + \beta_\varepsilon \left( x_t - \mathbf{z}_x' \hat{\boldsymbol{\alpha}}_t \right) \\
\mathrm{Var}(y_t - \hat{y}_t) &= (\mathbf{z}_y - \beta_\varepsilon \mathbf{z}_x)' V_t (\mathbf{z}_y - \beta_\varepsilon \mathbf{z}_x) + \sigma^2_{\varepsilon,y} - \frac{\sigma^2_{\varepsilon,yx}}{\sigma^2_{\varepsilon,x}}
\end{aligned}
$$

The first line adds $\beta_\varepsilon$ times the estimated irregular of `x`
to the signal. To see where both lines come from, subtract
$\beta_\varepsilon x_t$ from $y_t$:

$$
y_t - \beta_\varepsilon x_t = (\mathbf{z}_y - \beta_\varepsilon \mathbf{z}_x)' \boldsymbol{\alpha}_t + (\varepsilon_{y,t} - \beta_\varepsilon \varepsilon_{x,t})
$$

The new irregular $\varepsilon_{y,t} - \beta_\varepsilon \varepsilon_{x,t}$ is
uncorrelated with $\varepsilon_{x,t}$ by the choice of $\beta_\varepsilon$.
Work out the covariance and put in
$\beta_\varepsilon = \sigma_{\varepsilon,yx} / \sigma^2_{\varepsilon,x}$:

$$
\begin{aligned}
\mathrm{Cov}(\varepsilon_{y,t} - \beta_\varepsilon \varepsilon_{x,t}, \varepsilon_{x,t}) &= \mathrm{Cov}(\varepsilon_{y,t}, \varepsilon_{x,t}) - \beta_\varepsilon \mathrm{Var}(\varepsilon_{x,t}) \\
&= \sigma_{\varepsilon,yx} - \frac{\sigma_{\varepsilon,yx}}{\sigma^2_{\varepsilon,x}} \sigma^2_{\varepsilon,x} = 0
\end{aligned}
$$

This is the same reason the residual from a least squares regression is
uncorrelated with the regressor: $\beta_\varepsilon$ is the slope from
regressing $\varepsilon_{y,t}$ on $\varepsilon_{x,t}$, and subtracting
$\beta_\varepsilon \varepsilon_{x,t}$ removes everything in
$\varepsilon_{y,t}$ that moves in line with $\varepsilon_{x,t}$. The variance of
what remains is

$$
\begin{aligned}
\mathrm{Var}(\varepsilon_{y,t} - \beta_\varepsilon \varepsilon_{x,t}) &= \sigma^2_{\varepsilon,y} - 2 \beta_\varepsilon \sigma_{\varepsilon,yx} + \beta_\varepsilon^2 \sigma^2_{\varepsilon,x} \\
&= \sigma^2_{\varepsilon,y} - \frac{\sigma^2_{\varepsilon,yx}}{\sigma^2_{\varepsilon,x}}
\end{aligned}
$$

So the pair $(y_t - \beta_\varepsilon x_t, x_t)$ follows a joint model with
uncorrelated irregulars, in which the signal is the best prediction of a
missing value. Predicting $y_t - \beta_\varepsilon x_t$ in that model and
adding $\beta_\varepsilon x_t$ back gives the two lines above. `predict_joint`
computes them from the output of `KFS`, the KFAS function that runs the
filter and smoother.

The comparison below scores both sets of predictions on the 24 hidden
months. With two responses `predict` returns one table per series, and `$y`
picks the one for `y`. `as_pred` and `score` are helpers from `R/models.R`:
the first turns a prediction table into a data frame, and the second returns
the root mean squared error over the hidden months, the mean width of the 90%
interval and the share of hidden values inside it. The next section says more
about these measures.


``` r
raw <- as_pred(predict(sutse_fit$model, interval = "prediction", level = 0.9)$y)
rbind(predict = score(raw, as.numeric(y_true), gap),
      predict_joint = score(sutse_pred, as.numeric(y_true), gap))
```

```
#>                     rmse     width     cover
#> predict       0.09426794 0.3502496 0.9166667
#> predict_joint 0.06880999 0.2727999 1.0000000
```

On these data the difference is large, because the irregulars have a
correlation of 0.65 and are much bigger than the level
disturbances. Everything below uses `predict_joint`.

## Results on the hidden 24 months


|Model         |RMSE  |Mean 90% interval width |Coverage |
|:-------------|:-----|:-----------------------|:--------|
|y alone       |0.105 |0.399                   |92%      |
|regression    |0.072 |0.281                   |96%      |
|joint (SUTSE) |0.069 |0.273                   |100%     |

RMSE is the root mean squared error of the predictions against the hidden
values, in log units, so 0.07 is an error of
about 7%. Coverage is the share of
the 24 hidden values that fell inside the 90% interval.

![plot of chunk plot-compare](figures/plot-compare-1.png)

Both routes beat the baseline by a wide margin, and there is little between
them. The baseline's interval widens slowly with the horizon. The other two
stay almost flat, because `x` is observed in every month of the gap. All
three intervals covered more than 90% of the 24 hidden values, which with so
few values is within what chance allows. These results are for a gap of 24
months; [refinement 1](#1-score-each-month-of-the-gap-separately) looks at how
the error depends on the length of the gap.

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
|joint (SUTSE) |0.078     |0.272                   |92%      |



The regression had a lower RMSE than the baseline in 13 of the
13 windows, and the joint model in 13 of them.
Between the two routes it is a tie: the joint model had the lower RMSE in
7 of the 13 windows, and
the two means are the same to three decimals.

On these data the two routes are equally accurate, so the regression, which
is simpler, is the one to use. The coverage figures are close to the nominal 90%, though
with so few windows they are rough.

## When does a second series help?

The seat belt data give one answer for one pair of series.
[`R/simulate.R`](R/simulate.R) asks the question more generally, on simulated
data where the truth is known. Each simulated pair is 150 points long. Both
series are a random-walk level plus noise, and the last 12 points of `y` are
hidden:

$$
\begin{aligned}
y_t &= \mu_{y,t} + \varepsilon_{y,t}, & \mu_{y,t+1} &= \mu_{y,t} + \eta_{y,t} \\
x_t &= \mu_{x,t} + \varepsilon_{x,t}, & \mu_{x,t+1} &= \mu_{x,t} + \eta_{x,t}
\end{aligned}
\qquad \mathrm{corr}(\eta_{y,t}, \eta_{x,t}) = \rho
$$

Two settings vary:

- the correlation $\rho$ between the two level disturbances, from 0
  (unrelated series) to 0.95;
- how noisy `x` is. The standard deviation of $\varepsilon_{x,t}$ is either
  0.25 (a clean
  series) or 2 (a noisy one), against a standard deviation of 1 for the level
  disturbances and for the noise in `y`.

There are 200 simulated pairs for each combination.


| Level correlation|Regression, clean x |Joint, clean x |Regression, noisy x |Joint, noisy x |
|-----------------:|:-------------------|:--------------|:-------------------|:--------------|
|              0.00|1.00                |1.01           |1.00                |1.03           |
|              0.50|0.92                |0.93           |0.97                |0.94           |
|              0.80|0.71                |0.72           |0.92                |0.77           |
|              0.95|0.45                |0.45           |0.88                |0.62           |

Each entry is the model's RMSE over the gap divided by the RMSE of `y` alone
on the same simulated data, so 1.00 means no gain and 0.50 means the error was
halved.

![plot of chunk plot-sim](figures/plot-sim-1.png)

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
nominal 90%. One possible cause is that the intervals treat the estimated
variances as if they were the true ones. [Refinement
8](#8-intervals-that-allow-for-estimated-variances) tests that and finds it
accounts for less than a percentage point, so the shortfall is mostly
unexplained.

Each entry in the table is an average over 200 simulated pairs, and a second
run of the same design on new pairs [later in the guide](#nine-refinements)
gives ratios that differ from these by up to 0.06. Differences between
columns within a row are more reliable than that suggests, because both
models were fitted to the same 200 pairs, but a difference of 0.01 or 0.02
between two models should not be read as a ranking.

Two cautions on carrying this over to real data. First, the simulation
leaves out the link that matters most on the seat belt data. Its irregulars
are independent across the two series, where the seat belt irregulars have a
correlation of 0.65. So it answers the question for series
linked through their levels only. It also has no seasonal pattern, which [a
later section](#related-seasonal-patterns) adds. Second, you usually cannot
tell in advance whether your `x` counts as clean or noisy. A holdout test on
your own data shows which route does better, and the simulation only says
what to expect.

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
|joint (SUTSE) |0.266 |0.262                   |8%       |

![plot of chunk plot-law](figures/plot-law-1.png)

The models that use `x` follow the front-seat series down and miss badly, and
their intervals are narrow, so they are confidently wrong. The baseline,
which ignores `x`, is the best of the three here.

No test on `x` and the earlier values of `y` can settle this. The drop in `x`
in February 1983 is plain to see, and [refinement 7](#7-watch-x-for-a-break)
shows how to flag such a drop automatically. But a drop in `x` is what the
model expects `y` to follow, and without `y` there is no way to check whether
it did. The safeguard is knowledge of the two series. Before relying on `x`,
ask whether anything has happened since `y` stopped that would affect one
series and not the other.

## Related seasonal patterns

Every model so far gives each series a seasonal pattern that never changes,
and nothing connects the pattern of `y` to the pattern of `x`. Two series can
have related seasonality in two different senses, and only one of them
matters for filling a gap.

The first sense is that the patterns have a similar shape: both series peak in
December, say. That does not help. If the pattern is fixed, the history of `y`
has already shown the model what it is, once for every year of data, and `x`
has nothing to add. The exception is a `y` only two or three years long,
which [a later section](#borrowing-the-seasonal-pattern-of-x) takes up.

The second sense is that the patterns change over the years and change
together. Then the pattern of `y` has moved since `y` stopped. Its own history
cannot say where to, but `x` has kept recording the change.

### A seasonal pattern that drifts

To let the pattern change, add a disturbance to the seasonal equation of the
joint model:

$$
\boldsymbol{\gamma}_{t+1} = -\sum_{j=0}^{10} \boldsymbol{\gamma}_{t-j} + \boldsymbol{\omega}_t,
\qquad \boldsymbol{\omega}_t \sim N(\mathbf{0}, \Sigma_\omega),
\qquad
\Sigma_\omega = \begin{pmatrix} \sigma^2_{\omega,y} & \sigma_{\omega,yx} \\ \sigma_{\omega,yx} & \sigma^2_{\omega,x} \end{pmatrix}
$$

Twelve consecutive seasonal effects now sum to $\boldsymbol\omega_t$ and not
to zero, so the pattern shifts a little every month. The matrix
$\Sigma_\omega$ gives three versions of the model:

- **Fixed.** $\Sigma_\omega = 0$. This is the joint model of Route 2.
- **Independent.** $\sigma_{\omega,yx} = 0$. Both patterns drift, each on its
  own. Seeing the pattern of `x` change says nothing about `y`.
- **Linked.** All three entries are estimated. A change in the pattern of `x`
  moves the estimated pattern of `y`, by the seasonal counterpart of the
  component coefficients above:

$$
\beta_\gamma = \frac{\sigma_{\omega,yx}}{\sigma^2_{\omega,x}}
$$

In KFAS the seasonal `Q` changes from a matrix of zeros to a matrix of `NA`:


``` r
linked_model <- SSModel(
  Y ~ SSMtrend(1, Q = list(matrix(NA, 2, 2))) +
    SSMseasonal(12, Q = matrix(NA, 2, 2), type = "distinct"),
  H = matrix(NA, 2, 2))

linked_inits <- c(start_logvar(y, 12)[1], start_logvar(x, 12)[1],        # levels
                  start_logvar_seas(y, 12), start_logvar_seas(x, 12),    # seasonals
                  0, 0,                                                  # the two Q covariances
                  start_logvar(y, 12)[2], start_logvar(x, 12)[2], 0)     # irregulars
linked_fit <- fitSSM(linked_model, inits = linked_inits, method = "BFGS")
linked_pred <- predict_joint(linked_fit$model, level = 0.9)
```

There are nine parameters now. The starting vector lists every variance in `Q`
first, in the order the components appear in the formula, then the
covariances in `Q`, then `H`. For the independent version use
`Q = diag(NA, 2)` in `SSMseasonal` and drop one of the two zeros.
`fit_sutse(y, x, 12, seasonal = "linked")` in `R/models.R` wraps all of this,
and `seasonal = "independent"` gives the other version.

The univariate models take a drifting pattern too, with `Q = NA` in
`SSMseasonal` (`seasonal = "drifting"` in `fit_alone` and `fit_regression`):

$$
\gamma_{t+1} = -\sum_{j=0}^{10} \gamma_{t-j} + \omega_t, \qquad \omega_t \sim N(0, \sigma^2_\omega)
$$

The regression has had a seasonal link all along, though a rigid one. The term
$\beta x_t$ carries the whole of `x` into the prediction, seasonal pattern and
any drift in it included, and scales it by the same $\beta$ as the level. The
seasonal component of `y` then only has to cover the difference between the
pattern of `y` and $\beta$ times the pattern of `x`.

### Starting values for a drifting pattern

Starting values need care once the seasonal pattern can drift. A drifting
seasonal component is flexible enough to imitate month-to-month noise, so the
likelihood has a second, lower peak at which the irregular variance is zero
and the seasonal component has absorbed the noise. Where BFGS ends up depends
on where it starts. [`R/check_starts.R`](R/check_starts.R) fits a level, a
drifting seasonal component and an irregular to 100 simulated series at each
of three drift speeds, from two sets of starting values. The series have an
irregular standard deviation of 0.5, so the true irregular variance is never
near zero. The table gives the share of fits that stopped at the lower peak,
meaning a log-likelihood more than 0.1 below the fit from the other starting
values.


| Seasonal drift (sd of disturbance)|Lower peak, starts from plain monthly changes |Lower peak, starts from changes after yearly differencing |
|----------------------------------:|:---------------------------------------------|:---------------------------------------------------------|
|                                0.1|42%                                           |0%                                                        |
|                                0.3|44%                                           |0%                                                        |
|                                0.6|70%                                           |0%                                                        |

Starting values scaled to the plain monthly changes
$y_t - y_{t-1}$ are dominated by the seasonal swings, come out far too large,
and send the optimiser to the wrong peak in a large share of the fits.
Scaling them to the changes left after each value has had the value a year
before subtracted, $(y_t - y_{t-12}) - (y_{t-1} - y_{t-13})$, fixes it. That
is what `start_logvar(y, 12)` does. A fitted irregular variance of exactly
zero is the sign that a fit has stopped at the lower peak.

### On the seat belt data

The standard deviations of the three kinds of disturbance in the linked model
fitted above:


``` r
Qall <- linked_fit$model$Q[, , 1]
sds <- rbind(level = sqrt(diag(Qall)[1:2]),
             seasonal = sqrt(diag(Qall)[3:4]),
             irregular = sqrt(diag(linked_fit$model$H[, , 1])))
colnames(sds) <- c("y", "x")
signif(sds, 2)
```

```
#>               y       x
#> level     0.015 0.02200
#> seasonal  0.002 0.00092
#> irregular 0.097 0.07100
```



The seasonal disturbances are small next to the level disturbances and tiny
next to the irregular. The estimates imply almost no change in the seasonal
pattern of road casualties over these 14 years, and with no drift `x` has
nothing to add. On the hidden 24 months the linked model and the joint model
with fixed patterns have the same RMSE (0.069 and
0.069). The backtest, which includes all three
versions, agrees:


|Model                    |Mean RMSE |Mean 90% interval width |Coverage |
|:------------------------|:---------|:-----------------------|:--------|
|joint, fixed patterns    |0.078     |0.272                   |92%      |
|joint, independent drift |0.078     |0.272                   |92%      |
|joint, linked drift      |0.079     |0.273                   |92%      |

The three extra parameters made no difference here.

### When does linking the seasonal patterns help?

[`R/simulate_seasonal.R`](R/simulate_seasonal.R) simulates pairs where the
patterns do drift. Each pair is 180 months long with the last 12 months of
`y` hidden. Both series start from the same seasonal pattern and follow

$$
\begin{aligned}
y_t &= \mu_{y,t} + \gamma_{y,t} + \varepsilon_{y,t}, & \gamma_{y,t+1} &= -\sum_{j=0}^{10} \gamma_{y,t-j} + \omega_{y,t} \\
x_t &= \mu_{x,t} + \gamma_{x,t} + \varepsilon_{x,t}, & \gamma_{x,t+1} &= -\sum_{j=0}^{10} \gamma_{x,t-j} + \omega_{x,t}
\end{aligned}
\qquad \mathrm{corr}(\omega_{y,t}, \omega_{x,t}) = \rho_\omega
$$

with random-walk levels as in the earlier simulation. Two settings vary:

- the correlation $\rho_\omega$ between the two seasonal disturbances, from 0
  to 0.95;
- how fast the patterns drift. The standard deviation of the seasonal
  disturbances is 0.1, 0.3 or 0.6.

The irregulars have standard deviation 0.5 and are independent across the two
series. The level disturbances have standard deviation 0.15 and correlation
0.5. The level is kept quiet on purpose. Over a 12-month gap a random-walk
level wanders further every month, while the seasonal effect of a given month
is only ever one year's drift away from its last observed value. With a
livelier level its error swamps the seasonal part, and no treatment of the
seasonal pattern makes a visible difference.

There are 200 simulated pairs for each setting, and five models: `y` alone
and the regression, both with a drifting pattern, and the three versions of
the joint model. Each entry in the table is the model's RMSE over the gap
divided by the RMSE of `y` alone, with a drifting pattern, on the same
simulated pairs.


| Seasonal drift| Seasonal correlation|Regression, drifting |Joint, fixed |Joint, independent |Joint, linked |
|--------------:|--------------------:|:--------------------|:------------|:------------------|:-------------|
|            0.1|                 0.00|1.00                 |1.02         |0.99               |0.99          |
|            0.1|                 0.50|0.99                 |1.03         |1.00               |1.00          |
|            0.1|                 0.80|0.99                 |1.01         |0.99               |0.99          |
|            0.1|                 0.95|0.99                 |1.01         |0.99               |0.98          |
|            0.3|                 0.00|1.00                 |1.34         |0.99               |0.99          |
|            0.3|                 0.50|0.96                 |1.26         |0.97               |0.96          |
|            0.3|                 0.80|0.94                 |1.08         |0.96               |0.94          |
|            0.3|                 0.95|0.90                 |0.98         |0.95               |0.88          |
|            0.6|                 0.00|1.00                 |1.72         |0.99               |1.00          |
|            0.6|                 0.50|0.93                 |1.49         |0.97               |0.94          |
|            0.6|                 0.80|0.84                 |1.14         |0.91               |0.84          |
|            0.6|                 0.95|0.78                 |0.89         |0.89               |0.75          |

![plot of chunk plot-sim-seasonal](figures/plot-sim-seasonal-1.png)

Linking pays when the patterns drift fast and drift together. With the
fastest drift and a seasonal correlation of 0.95 the linked model cuts the
error to 0.75 of the baseline, where the model
with independent drift reaches 0.89. At the
middle drift speed the figures are 0.88 and
0.95. With slow drift every model is within a
few per cent of the baseline whatever the correlation, because a pattern that
hardly moves in a year leaves nothing to learn about it during the gap.

Linking does no harm when it is not needed. With unrelated seasonal
disturbances the linked and independent models score the same.

The costly mistake is a fixed pattern when the truth drifts. With
unrelated disturbances the joint model with fixed patterns has
1.34 times the baseline's error at the middle drift
speed and 1.72 times at the fastest, and its 90%
intervals cover as little as 79%. It
does less badly when the seasonal correlation is high, and the model with
independent drift gains in the same settings. A possible reason, which the
guide has not tested, is that drift the two series share appears as
correlated month-to-month noise in a model with no term for it, and the
irregular correlation then carries some of it across.

The regression with a drifting pattern gets most of the benefit without any
joint modelling: 0.78 in the best case, against
0.75 for the linked model. Its term $\beta x_t$
already carries the drift in the pattern of `x`.

To check for this on your own data, `holdout_test(y, x, period, drifting = TRUE)`
adds the drifting versions to the comparison.

## Nine refinements



This section tries nine refinements to the three models and their testing,
and reports whether each helped. The code is in
[`R/extensions.R`](R/extensions.R) and in options of the functions in
`R/models.R`.

Two tests are used throughout, and both differ from the ones above.
[`R/backtest_extensions.R`](R/backtest_extensions.R) is a finer backtest on
the seat belt data, with 25 windows ending three months apart where the earlier one had 13 ending six
months apart. Each hides 12 months, and the error is recorded separately for
each month of the gap. Its averages are a little different from the earlier
backtest's (0.081 against 0.078 for the
regression), and "the seat belt
backtest" from here on means this one.
[`R/simulate_extensions.R`](R/simulate_extensions.R) repeats the design of
[the first simulation](#when-does-a-second-series-help) on new simulated
pairs, 200 for each setting, so its ratios also differ a little from the
earlier table's.


### 1. Score each month of the gap separately

The tables so far average the error over the whole gap. If your gap is 3
months, the error at month 12 is of no interest, and the models need not rank
the same way at month 3 as at month 12. For a test with end dates $T_1, \dots, T_N$, the RMSE at
horizon $k$ is

$$
\text{RMSE}_k = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \left( \hat{y}_{T_i + k} - y_{T_i + k} \right)^2}
$$

where $T_i + k$ is the $k$-th hidden month of test $i$. How the error should
grow with $k$ follows from the model. For `y` alone, with the level known up
to a variance $P_T$ at the last observed month $T$, the prediction error $k$
months on has variance

$$
\mathrm{Var}(y_{T+k} - \hat{y}_{T+k}) = P_T + k \sigma^2_\eta + \sigma^2_\varepsilon
$$

It grows by $\sigma^2_\eta$ every month. The same formula holds for the
regression, where $\sigma^2_\eta$ is the disturbance variance of the part of
the level of `y` that `x` does not explain. If `x` explains most of the
movement, that variance is small and the error hardly grows.


|Model         |RMSE, months 1-4 |Months 5-8 |Months 9-12 |
|:-------------|:----------------|:----------|:-----------|
|y alone       |0.117            |0.114      |0.114       |
|regression    |0.080            |0.083      |0.080       |
|joint (SUTSE) |0.079            |0.083      |0.080       |

![plot of chunk plot-horizon](figures/plot-horizon-1.png)

On the seat belt data the error does not grow with the horizon for any of the
three models. The fitted level variance is small next to the irregular
variance. Their ratio $\sigma^2_\eta / \sigma^2_\varepsilon$ is
0.027
for `y` alone and
0.011
for the regression, so $k \sigma^2_\eta$ stays small next to
$\sigma^2_\varepsilon$ even at $k = 12$. Most of the error at every horizon
is the irregular of that month. The intervals do widen with the horizon, as
the formula says, but too slowly to show in 25 windows.

The simulated series are the opposite case, with a level variance equal to
the irregular variance. There the error grows, and the second series helps
less at short horizons than long ones. With a clean `x` and a level
correlation of 0.95 the regression's RMSE relative to `y` alone is
0.61 over months 1 to 4 and
0.51 over all 12. Early in the gap the baseline
still knows roughly where the level is, so there is less for `x` to add.

The ranking of the models was the same at short and long horizons in both
tests. On other data it may not be.

`horizon_errors(pred, truth, gap)` returns the error at each month of a gap.

### 2. Regress on the components of `x`

The regression gives all of `x` one coefficient. If `x` is noisy that
coefficient is pulled towards zero. For a regression of the monthly change in
`y` on the monthly change in `x`, in the simulated model, the coefficient
tends to

$$
\frac{\mathrm{Cov}(\Delta y_t, \Delta x_t)}{\mathrm{Var}(\Delta x_t)} = \frac{\rho \sigma^2_\eta}{\sigma^2_\eta + 2 \sigma^2_{\varepsilon,x}}
$$

when the two level disturbances share the variance $\sigma^2_\eta$. With
$\rho = 0.95$ and $\sigma_\eta = 1$ this is 0.84 for the clean `x`
($\sigma_{\varepsilon,x} = 0.25$) and 0.11 for the noisy one
($\sigma_{\varepsilon,x} = 2$), where the level of `y` in truth moves 0.95 for
every 1 the level of `x` moves. The regression in this guide is not the same
estimator, but it is pulled the same way, and that is why it lost to the
joint model when `x` was noisy.

A cheap repair is to split `x` first. Fit the baseline model to `x` on its
own, take its smoothed level $\hat\mu_{x,t}$, seasonal $\hat\gamma_{x,t}$
and irregular $\hat\varepsilon_{x,t} = x_t - \hat\mu_{x,t} - \hat\gamma_{x,t}$,
and give each piece its own coefficient:

$$
y_t = \beta_\mu \hat{\mu}_{x,t} + \beta_\varepsilon \hat{\varepsilon}_{x,t} + \beta_\gamma \hat{\gamma}_{x,t} + \mu_t + \gamma_t + \varepsilon_t
$$

These are the three component coefficients of the joint model, estimated in
two univariate steps. If the seasonal pattern of `x` is fixed,
$\hat\gamma_{x,t}$ repeats exactly, the seasonal component of `y` absorbs
it, and the term is left out. `fit_regression_split(y, x, period)` does the
split and the regression; `seasonal = "drifting"` lets both patterns drift
and brings the $\beta_\gamma$ term in.

The second step treats the estimated pieces as if they were observed, so its
intervals leave out the error in the split.

One case needs guarding against. If the model of `x` estimates one of its
variances at zero, the matching piece is zero apart from rounding error, a
series of numbers around $10^{-8}$. Used as a regressor it gets a coefficient
in the millions and feeds noise into the prediction. `fit_regression_split`
drops any piece with no variation before the second step. Without that guard
the model is erratically bad in some simulated pairs and fine in the rest.


|x     | Level correlation|Regression |Split regression |Joint (SUTSE) |
|:-----|-----------------:|:----------|:----------------|:-------------|
|clean |              0.00|1.01       |1.02             |1.02          |
|clean |              0.50|0.91       |0.91             |0.91          |
|clean |              0.80|0.68       |0.68             |0.68          |
|clean |              0.95|0.51       |0.51             |0.51          |
|noisy |              0.00|1.00       |1.00             |1.00          |
|noisy |              0.50|0.97       |0.96             |0.96          |
|noisy |              0.80|0.91       |0.77             |0.77          |
|noisy |              0.95|0.88       |0.65             |0.65          |

Entries are RMSE over the 12-month gap relative to `y` alone.

The split regression is within 0.01 of the joint model in every setting. With
a clean `x` all three models are within 0.01 of each other. With a noisy `x`
and a level correlation of 0.95, the regression cuts the error to
0.88 of the baseline, and the split regression and
the joint model both cut it to 0.65. The split
regression gets there with two univariate fits, each with two or three
variances to estimate. Its intervals covered
88% to
92% of the hidden values, so the error left
out of the split did no visible harm here.

The next table is the split regression with drifting patterns on the
simulated pairs of [the seasonal
section](#when-does-linking-the-seasonal-patterns-help), with the same
baseline as there.


| Seasonal drift| Seasonal correlation|Regression, drifting |Split regression |Joint, linked |
|--------------:|--------------------:|:--------------------|:----------------|:-------------|
|            0.1|                 0.00|1.00                 |0.99             |0.99          |
|            0.1|                 0.50|0.99                 |1.00             |1.00          |
|            0.1|                 0.80|0.99                 |0.99             |0.99          |
|            0.1|                 0.95|0.99                 |0.98             |0.98          |
|            0.3|                 0.00|1.00                 |0.99             |0.99          |
|            0.3|                 0.50|0.96                 |0.95             |0.96          |
|            0.3|                 0.80|0.94                 |0.94             |0.94          |
|            0.3|                 0.95|0.90                 |0.88             |0.88          |
|            0.6|                 0.00|1.00                 |1.00             |1.00          |
|            0.6|                 0.50|0.93                 |0.94             |0.94          |
|            0.6|                 0.80|0.84                 |0.83             |0.84          |
|            0.6|                 0.95|0.78                 |0.75             |0.75          |

Here too the split regression is within 0.01 of the joint model, this time
the linked one, in every setting. Its coefficient $\beta_\gamma$ on the
seasonal piece of `x` does the job of the seasonal covariance in
$\Sigma_\omega$.

On the seat belt backtest the split regression and the regression have the
same RMSE (0.081 and 0.081), as
expected for an `x` that is not noisy.

The split regression needs enough data for its extra coefficients. With only
3 years of `y` it did worse than the regression in most settings of [a later
simulation](#on-simulated-data-with-a-short-y).

### 3. One level for both series

The joint model gives each series its own level and estimates how the two
are correlated. If that correlation comes out near 1, the two levels are one
level seen twice:

$$
\mu_{y,t} = a + \kappa \mu_{x,t}
\qquad \Longrightarrow \qquad
\Sigma_\eta = \sigma^2_{\eta,x} \begin{pmatrix} \kappa^2 & \kappa \\ \kappa & 1 \end{pmatrix}
$$

The matrix has two free parameters, $\sigma^2_{\eta,x}$ and the loading
$\kappa$, where the joint model has three, and the correlation between the
level disturbances is fixed at 1 (or -1 if $\kappa$ is negative). The default update function of
`fitSSM` cannot build a matrix of this shape, so `fit_common_level` supplies
its own:


``` r
update <- function(pars, model) {
  model$Q[1:2, 1:2, 1] <- tcrossprod(c(pars[2], exp(0.5 * pars[1])))
  U <- matrix(c(exp(0.5 * pars[3]), 0, pars[5], exp(0.5 * pars[4])), 2, 2)
  model$H[, , 1] <- crossprod(U)
  model
}
fitSSM(model, inits = inits, updatefn = update, method = "BFGS")
```

`pars[1]` is $\log \sigma^2_{\eta,x}$ and `pars[2]` is
$\kappa \sigma_{\eta,x}$, the standard deviation of the level disturbance of
`y` carrying the sign of $\kappa$, so that $\Sigma_\eta$ is the vector
$(\kappa \sigma_{\eta,x}, \sigma_{\eta,x})'$ times its own transpose. The
obvious alternative, $\kappa$ itself as `pars[2]`, describes the same model
but cannot be fitted reliably. With it, in about one simulated pair in ten
the optimiser moved to a $\kappa$ of -20 or beyond and stopped at a
likelihood far below the joint model's. The other three parameters build
$\Sigma_\varepsilon = U'U$ from an upper-triangular $U$, which keeps it a
valid covariance matrix whatever values the optimiser tries.

The earlier simulation has no setting in which the two levels are one, so
[`R/simulate_extensions.R`](R/simulate_extensions.R) adds pairs with a level
correlation of exactly 1.


|x     | Level correlation|Joint (SUTSE) |Common level |
|:-----|-----------------:|:-------------|:------------|
|clean |              0.00|1.02          |2.23         |
|clean |              0.50|0.91          |1.68         |
|clean |              0.80|0.68          |1.14         |
|clean |              0.95|0.51          |0.80         |
|noisy |              0.00|1.00          |1.76         |
|noisy |              0.50|0.96          |1.46         |
|noisy |              0.80|0.77          |1.16         |
|noisy |              0.95|0.65          |0.77         |
|clean |              1.00|0.36          |0.36         |
|noisy |              1.00|0.49          |0.50         |



With a level correlation of exactly 1 the common-level model and the joint
model do equally well, so having one parameter fewer made no measurable
difference. Everywhere else the common-level model is worse, and below a
correlation of 0.95 it is worse than not using `x` at all. Its 90% intervals
covered between 68% and 74% of the hidden
values in those settings.

Two levels with a correlation of 0.95 still drift apart, slowly and without
limit. The model says they cannot, so it puts the difference between them
into the irregular, and its prediction for `y` moves with `x` when `y` itself
did not. On the seat belt backtest the common-level model scored
0.082 against 0.081 for the joint
model. The restriction does little damage there because the level moves
little over a year.

Use this model only if you have a reason from outside the data to believe the
two series cannot drift apart.

### 4. A trend with a slope

A random-walk level has no direction, so over the gap the baseline predicts
a flat line. If `y` is growing, add a slope $\nu_t$:

$$
\begin{aligned}
\mu_{t+1} &= \mu_t + \nu_t + \eta_t, & \eta_t &\sim N(0, \sigma^2_\eta) \\
\nu_{t+1} &= \nu_t + \zeta_t, & \zeta_t &\sim N(0, \sigma^2_\zeta)
\end{aligned}
$$

The prediction $k$ months into the gap is then the last level plus $k$ times
the last slope, so any error in the slope is multiplied by $k$ as well. In the code this is `trend = "slope"` in `fit_alone` and
`fit_regression`.

On the seat belt backtest the slope made both models worse: `y` alone went from
0.115 to 0.125 and the regression
from 0.081 to 0.088. The
damage grows with the horizon. The regression
with a slope had an RMSE of 0.083 over
months 1 to 4 and 0.091 over months 5 to
12, where the regression without one stayed flat.

Rear-seat casualties have no steady growth over these years, so the slope is
estimated from noise and then extrapolated. The simulated series have no
slope either, so this test only shows the cost. A series with real growth
that `x` does not share is the case for a slope, and the guide has no such
data.

### 5. More series, and lags

The regression takes any number of explanatory series:

$$
y_t = \sum_{j=1}^{J} \beta_j x_{j,t} + \mu_t + \gamma_t + \varepsilon_t
$$

A lagged copy of a series counts as one more, so $\beta_1 x_t + \beta_2 x_{t-1}$
lets `x` lead `y` by a month. Pass `fit_regression` a matrix with one column
per series. The table has two versions on the seat belt data: front-seat
casualties together with driver casualties (the `drivers` column of
`Seatbelts`), and front-seat casualties together with their own value a month
earlier.


|Regressors                       |RMSE  |Mean 90% interval width |Coverage |
|:--------------------------------|:-----|:-----------------------|:--------|
|front                            |0.081 |0.278                   |92%      |
|front and drivers                |0.082 |0.272                   |88%      |
|front and front lagged one month |0.081 |0.271                   |92%      |

Neither helped. Driver casualties move with the same traffic and weather as
front-seat casualties, so the second series brings little that the first did
not, and the extra coefficient costs some coverage. The lagged value adds
nothing because the two series respond to the same month's conditions, with
no lead.

### 6. Average the two routes

Take the mean of the regression's prediction and the joint model's,
$\bar y_t = \tfrac{1}{2}(\hat y^R_t + \hat y^J_t)$. Writing $e^R$ and $e^J$
for the two prediction errors, the error of the average is their mean, so

$$
\text{MSE}_{\text{avg}} = \tfrac{1}{4} \left( \text{MSE}_R + \text{MSE}_J + 2 \mathrm{E}[e^R e^J] \right) \le \tfrac{1}{2} \left( \text{MSE}_R + \text{MSE}_J \right)
$$

The inequality holds because

$$
\mathrm{E}[e^R e^J] \le \sqrt{\text{MSE}_R \text{MSE}_J} \le \tfrac{1}{2} \left( \text{MSE}_R + \text{MSE}_J \right)
$$

The MSE of the average is never above the mean of the two models' MSEs, and
you do not have to know which model is the better one. It beats the better one,
say the regression, only if

$$
\text{MSE}_J + 2 \mathrm{E}[e^R e^J] < 3 \text{MSE}_R
$$

which needs errors that are similar in size and not strongly correlated. Both
models here lean on the same `x`, so their errors are strongly correlated.

For the interval, the standard deviation of the average is at most the
average of the two standard deviations, $\mathrm{sd}(\bar e) \le \tfrac{1}{2}(s_R + s_J)$.
Averaging the two lower limits and the two upper limits therefore gives an
interval that is wide enough if each input interval is. `average_pred` does
both.


|x     | Level correlation|Regression |Joint (SUTSE) |Average |
|:-----|-----------------:|:----------|:-------------|:-------|
|clean |              0.00|1.01       |1.02          |1.02    |
|clean |              0.50|0.91       |0.91          |0.91    |
|clean |              0.80|0.68       |0.68          |0.68    |
|clean |              0.95|0.51       |0.51          |0.51    |
|noisy |              0.00|1.00       |1.00          |0.99    |
|noisy |              0.50|0.97       |0.96          |0.95    |
|noisy |              0.80|0.91       |0.77          |0.80    |
|noisy |              0.95|0.88       |0.65          |0.70    |

Where the two models are about equally accurate, the average is as good as
either and sometimes ahead of both by 0.01 or 0.02 (noisy `x`, level
correlation 0 and 0.5). Where one model is clearly better, the average gives
up about half the difference. With a noisy `x` and a level correlation of
0.95 it reaches 0.70, between the regression's
0.88 and the joint model's 0.65.
On the seat belt backtest the two routes score the same, and so does their
average (0.081).

The gains are small because the errors of the two models are strongly
correlated. Averaging protects against picking the wrong model. If a holdout
test on your data picks a clear winner, use the winner.

### 7. Watch `x` for a break

Neither route can see a change in the relationship during the gap. What can
be watched is `x`. Fit the baseline model to `x` using only the months before
the gap, then run the Kalman filter through the gap. At each month it
predicts $x_t$ from the months before and reports the prediction error $v_t$
and its variance $F_t$:

$$
v_t = x_t - \mathrm{E}(x_t \mid x_1, \dots, x_{t-1}), \qquad e_t = \frac{v_t}{\sqrt{F_t}}
$$

If `x` is behaving as it did before the gap, the $e_t$ are close to
independent standard normal draws. A value beyond 3 in either direction has
probability 0.0027, so over a 24-month gap the chance of one or more false
alarms is $1 - (1 - 0.0027)^{24} \approx 0.06$.


``` r
calm <- monitor_x(y, x, 12)          # the main example: 1981 and 1982 hidden
law_mon <- monitor_x(y2, x2, 12)     # the seat belt law: 1983 and 1984 hidden
c(calm = max(abs(calm$error)), law = max(abs(law_mon$error)))
```

```
#>     calm      law 
#> 1.882492 4.513942
```

![plot of chunk plot-monitor](figures/plot-monitor-1.png)

In the calm stretch nothing comes near 3. In the stretch with the law the
second month, February 1983, is at -4.51, and several of
the months after it are large and negative as well.

An alarm does not say the predictions of `y` are wrong. A real fall in `x`
that `y` shares looks the same. It says `x` has done something unusual and
someone should find out what before trusting the prediction. The absence of
an alarm does not rule out a break, because a change that affects only `y`
leaves `x` undisturbed.

### 8. Intervals that allow for estimated variances

KFAS computes its intervals as if the fitted variances were the true ones.
Collect the parameters `fitSSM` estimates (the log-variances, and for the
joint model the covariance terms) in a vector $\psi$, with estimate
$\hat\psi$. Treat the uncertainty about $\psi$ as normal, with the usual
large-sample covariance matrix, the inverse of the Hessian of the negative
log-likelihood:

$$
\psi \sim N(\hat{\psi}, \Sigma_\psi), \qquad \Sigma_\psi = \left[ -\frac{\partial^2 \log L(\psi)}{\partial \psi \partial \psi'} \right]^{-1}_{\psi = \hat{\psi}}
$$

For any one value of $\psi$, KFAS gives a prediction $m_t(\psi)$ and a
prediction variance $s^2_t(\psi)$ for each hidden month. Over the uncertainty
in $\psi$ the law of total variance gives

$$
\mathrm{Var}(y_t \mid \text{data}) = \mathrm{E}_\psi \left[ s^2_t(\psi) \right] + \mathrm{Var}_\psi \left[ m_t(\psi) \right]
$$

`predict_uncertain` draws 100 values of $\psi$, computes $m_t$ and $s^2_t$ for
each, and replaces the expectation and variance on the right by the average
and variance over the draws. The first term is roughly the variance KFAS
reports. The second is new, and is the reason the interval widens. A
parameter whose likelihood is nearly flat, which usually means a variance
estimated at zero, is held at its estimate, because the normal approximation
is useless there.


|Data               |Coverage, KFAS interval |Coverage, adjusted |Width, adjusted / KFAS |
|:------------------|:-----------------------|:------------------|:----------------------|
|clean              |89%                     |89%                |1.02                   |
|noisy              |90%                     |91%                |1.02                   |
|seat belt backtest |92%                     |93%                |1.03                   |

The table is for the regression, with nominal coverage 90%. The simulation
rows average over the four level correlations.

The adjustment moves coverage up by under a percentage point in the
simulations and by one point on the seat belt backtest, and widens the
intervals by 2 or 3%. The simulated series have 138 observations and two
variances to estimate, and the estimates are good enough that their error is
a small part of the total. The slight under-coverage seen in the simulations
is therefore mostly unexplained. At this sample size the adjustment changes
little. It may matter more for short series and for models with many
parameters, which the guide has not tested.

### 9. Several starting values for the joint model

The likelihood of the joint model can have more than one peak, and BFGS stops
at whichever peak its starting values lead to. `fit_sutse(..., nstart = 5)`
refits from four more starting points, each the default shifted by standard
normal noise on every parameter, and keeps the fit with the highest
likelihood.



On the 25 seat belt windows the default start was never
beaten by more than 0.001 in
log-likelihood, so the extra starts changed nothing. They did show that the
other peaks are real: in 16 of the windows one or more of
the shifted starts stopped more than 1 below the best log-likelihood, and the
largest shortfall was 151. So the default starting
values, which are scaled to the data, matter: a start chosen without regard
to the scale of the data would often have ended at a lower peak. On your own
data, run the extra starts. If they disagree, keep the best fit and check its
predictions against a simpler model before using them.

### Summary of the refinements

| Refinement | Result in these tests |
|:--|:--|
| 1. Score each month of the gap | No extra fitting needed. Showed that `x` helps less at short horizons in the simulation. |
| 2. Regress on the components of `x` | Matched the joint model in every setting with 150 or more observations, including where the regression was well behind. Worse than the regression with 3 years of `y`. |
| 3. One level for both series | No gain over the joint model when true, and worse than `y` alone when the level correlation was below 0.95. |
| 4. A trend with a slope | Worse on the seat belt data, which have no steady growth. Not tested on data that have. |
| 5. More series, and lags | No gain on the seat belt data. |
| 6. Average the two routes | Between the two models, or equal to the better one. Never more than 0.02 ahead of both. |
| 7. Watch `x` for a break | Flagged the seat belt law in its second month, and gave no false alarm in the calm stretch. |
| 8. Intervals that allow for estimated variances | Coverage up by a point or less, width up 2 to 3%. |
| 9. Several starting values | The default start was never beaten on the seat belt data. Shifted starts often ended at a lower peak. |

Refinements 2 and 7 are the two that changed a result. Refinement 3 is the
one that can make things much worse.

## The ARIMA version

The regression of Route 1 can also be written as a regression with ARIMA
errors, the form used by X-13ARIMA-SEATS and by `arima` in base R:

$$
y_t = \beta x_t + u_t
$$

where the error $u_t$ follows an ARIMA model. `fit_arima` in
`R/extensions.R` fits it with `stats::arima`, which handles the regression
through its `xreg` argument, and predicts the gap from the values of `x`
there. KFAS is not involved, though `arima` runs a Kalman filter of its own
underneath.

### What it has in common with Route 1

Take Route 1 without a seasonal pattern, so that $u_t = \mu_t + \varepsilon_t$
with a random-walk level. Its monthly change is

$$
\Delta u_t = \eta_{t-1} + \varepsilon_t - \varepsilon_{t-1}
$$

This has variance $\sigma^2_\eta + 2 \sigma^2_\varepsilon$, covariance
$-\sigma^2_\varepsilon$ between neighbouring months, and no correlation beyond
that. A series with that property is a moving average of order 1, so

$$
\Delta u_t = a_t + \theta a_{t-1}, \qquad a_t \sim N(0, \sigma^2_a)
$$

which makes $u_t$ an ARIMA(0,1,1). Matching the first autocorrelation of the
two forms, with $q = \sigma^2_\eta / \sigma^2_\varepsilon$ the ratio of level
variance to irregular variance:

$$
\frac{\theta}{1 + \theta^2} = \frac{-1}{q + 2}
\qquad \Longrightarrow \qquad
\theta = \frac{-(q + 2) + \sqrt{q^2 + 4q}}{2}
$$

So $\theta$ runs from $-1$ (no level movement, $q = 0$) up to $0$ (no
irregular, $q \to \infty$). Route 1 without a seasonal is an ARIMA(0,1,1)
regression whose $\theta$ cannot be positive. With a fixed seasonal pattern it
is the same regression with 11 monthly constants added. The seat belt data
show the two forms agreeing:


``` r
ar_dum <- fit_arima(y, x, 12, seasonal = "dummies")
q <- reg_fit$model$Q[1, 1, 1] / reg_fit$model$H[1, 1, 1]
rbind(arima = c(beta = ar_dum$beta, theta = ar_dum$theta),
      kfas = c(beta = beta, theta = (-(q + 2) + sqrt(q^2 + 4 * q)) / 2))
```

```
#>            beta      theta
#> arima 0.7963095 -0.8954459
#> kfas  0.7931499 -0.9005436
```

The two programs do not maximise quite the same likelihood. KFAS treats the
regression coefficient and the seasonal effects as unknown starting values of
the state, and `arima` estimates them as ordinary coefficients, which is the
likely source of the small differences.

### The airline model

The usual seasonal ARIMA model is different. It differences the error twice,
once from month to month and once from year to year:

$$
(1 - B)(1 - B^{12}) u_t = (1 + \theta B)(1 + \Theta B^{12}) a_t
$$

where $B$ shifts a series back one month, $B u_t = u_{t-1}$. This is the
airline model. The yearly difference lets the seasonal pattern drift, and
$\Theta$ sets how fast: at $\Theta = -1$ the pattern is fixed, and the closer
$\Theta$ is to 0 the more weight the latest year gets. In structural terms it
is close to a model with a slope and a drifting seasonal, with two parameters
doing the work of four variances.


``` r
ar_air <- fit_arima(y, x, 12)                  # seasonal = "airline" is the default
c(beta = ar_air$beta, theta = ar_air$theta, Theta = unname(coef(ar_air$model)["sma1"]))
```

```
#>       beta      theta      Theta 
#>  0.8036261 -0.8939375 -0.8310963
```


|Model                                     |RMSE  |Mean 90% interval width |Coverage |
|:-----------------------------------------|:-----|:-----------------------|:--------|
|KFAS regression (Route 1)                 |0.072 |0.281                   |96%      |
|ARIMA(0,1,1) with monthly constants and x |0.072 |0.262                   |96%      |
|Airline model with x                      |0.066 |0.296                   |100%     |
|Airline model, y alone                    |0.119 |0.426                   |88%      |

That is the single 24-month window of the main example. On the finer backtest
(25 windows of 12 months):


|Model                                     |RMSE  |Mean 90% interval width |Coverage |
|:-----------------------------------------|:-----|:-----------------------|:--------|
|KFAS regression (Route 1)                 |0.081 |0.278                   |92%      |
|ARIMA(0,1,1) with monthly constants and x |0.081 |0.252                   |89%      |
|Airline model with x                      |0.085 |0.282                   |89%      |
|Airline model, y alone                    |0.117 |0.395                   |88%      |
|KFAS, y alone                             |0.115 |0.383                   |88%      |

The ARIMA(0,1,1) regression with monthly constants has the same RMSE as Route
1, which is the same model. Its intervals are narrower and cover less often.
`predict` for an `arima` fit treats the regression coefficient and the
monthly constants as known, while KFAS carries them as unobserved components
and counts the uncertainty about them.

The airline model with `x` was the best model on the single window and is a
little behind on the backtest, which is the better evidence. It allows the
seasonal pattern to drift, and the seat belt pattern does not drift, so the
extra flexibility fits noise. Without `x`, the airline model is close to the
KFAS baseline on the backtest and behind it on the single window.

### On simulated data

`R/simulate_arima.R` fits the ARIMA regression to the simulated pairs of [the
refinements](#nine-refinements) and of [the seasonal
section](#when-does-linking-the-seasonal-patterns-help), so the ARIMA and
KFAS columns in each table come from the same pairs. In both tables each
entry is RMSE over the gap relative to the KFAS model of `y` alone (with a
drifting pattern in the second table). First the pairs with no seasonal
pattern, where the ARIMA regression is an ARIMA(0,1,1) with `x`:


|x     | Level correlation|KFAS regression |ARIMA with x |Joint (SUTSE) |ARIMA, y alone |
|:-----|-----------------:|:---------------|:------------|:-------------|:--------------|
|clean |              0.00|1.01            |1.01         |1.02          |1.00           |
|clean |              0.50|0.91            |0.91         |0.91          |1.00           |
|clean |              0.80|0.68            |0.68         |0.68          |1.00           |
|clean |              0.95|0.51            |0.51         |0.51          |1.00           |
|noisy |              0.00|1.00            |1.00         |1.00          |1.00           |
|noisy |              0.50|0.97            |0.97         |0.96          |1.00           |
|noisy |              0.80|0.91            |0.91         |0.77          |1.00           |
|noisy |              0.95|0.88            |0.88         |0.65          |1.00           |

Then the pairs with drifting seasonal patterns:


| Seasonal drift| Seasonal correlation|KFAS regression, drifting |Airline with x |ARIMA, monthly constants, x |Joint, linked |Airline, y alone |
|--------------:|--------------------:|:-------------------------|:--------------|:---------------------------|:-------------|:----------------|
|            0.1|                 0.00|1.00                      |1.03           |1.03                        |0.99          |1.03             |
|            0.1|                 0.50|0.99                      |1.01           |1.01                        |1.00          |1.03             |
|            0.1|                 0.80|0.99                      |1.01           |1.00                        |0.99          |1.03             |
|            0.1|                 0.95|0.99                      |1.02           |1.01                        |0.98          |1.04             |
|            0.3|                 0.00|1.00                      |1.06           |1.34                        |0.99          |1.07             |
|            0.3|                 0.50|0.96                      |0.99           |1.25                        |0.96          |1.04             |
|            0.3|                 0.80|0.94                      |0.97           |1.07                        |0.94          |1.05             |
|            0.3|                 0.95|0.90                      |0.94           |0.97                        |0.88          |1.05             |
|            0.6|                 0.00|1.00                      |1.05           |1.72                        |1.00          |1.05             |
|            0.6|                 0.50|0.93                      |0.96           |1.49                        |0.94          |1.03             |
|            0.6|                 0.80|0.84                      |0.87           |1.14                        |0.84          |1.04             |
|            0.6|                 0.95|0.78                      |0.80           |0.89                        |0.75          |1.02             |

Without a seasonal pattern the ARIMA regression and the KFAS regression give
the same ratios to within 0.01 in every setting, being the same model. With a
noisy `x` both are well behind the joint model. The ARIMA model of `y` alone
scores the same as the KFAS baseline.

With drifting seasonal patterns the airline model with `x` is close to the
KFAS regression with a drifting pattern, 0.80
against 0.78 in the best case, and both are a little
behind the linked joint model. The ARIMA regression with monthly constants
fails in the same way as the joint model with fixed patterns, for the same
reason, with 1.72 times the baseline's error in
the worst case. The airline model without `x` is a few per cent worse than the
KFAS baseline throughout. The simulated series are structural models, so the
KFAS baseline is the true model here and the airline model an approximation
to it.



Coverage of the 90% intervals from the airline model was between
88% and
90%. For
the regression with monthly constants it fell as low as
77% where the pattern drifted. Every
ARIMA fit converged.

The ARIMA regression can stand in for Route 1. It is the same model when the
seasonal pattern is fixed, and the airline version handles a drifting pattern
with two parameters. It has no counterpart to the joint model or the split
regression, and so no way to treat `x` as a noisy measurement.

## Borrowing the seasonal pattern of `x`

A related series can be used in a different way. Take its recent seasonal
pattern, rescale it, and use the result as the seasonal pattern of `y`. This
works if the seasonal swings of one series, once the level is removed, are a
fixed multiple of the swings of the other.

### The model

Remove the level from each series and suppose that what is left of `y` is a
fixed multiple of what is left of `x`:

$$
\gamma_{y,t} = \lambda \gamma_{x,t}
$$

A $\lambda$ of 1 says the two series have the same seasonal swings, 2 says
`y` swings twice as far in every month, and a negative value says `y` is low
when `x` is high. Because the series are in logs, the statement in the
original units is about seasonal factors. If month $m$ multiplies `x` by a
factor $S_{x,m}$, it multiplies `y` by

$$
S_{y,m} = S_{x,m}^{\lambda}
$$

so a month that lifts `x` by 10% lifts `y` by about $10 \lambda$%.

The seasonal pattern of `x` is not observed directly, but the smoother
estimates it. So the model is fitted in two steps, like the split regression
of [refinement 2](#2-regress-on-the-components-of-x). First fit a model with a
drifting seasonal pattern to `x` alone and keep its smoothed seasonal
$\hat\gamma_{x,t}$. Then fit

$$
\begin{aligned}
y_t &= \lambda \hat{\gamma}_{x,t} + \mu_t + \varepsilon_t, & \varepsilon_t &\sim N(0, \sigma^2_\varepsilon) \\
\mu_{t+1} &= \mu_t + \eta_t, & \eta_t &\sim N(0, \sigma^2_\eta)
\end{aligned}
$$

There is no $\gamma_t$ on the right. `y` has a level and an irregular of its
own but no seasonal component, and all of its seasonal movement has to come
through $\lambda$, which plays the part of $\beta_\gamma$ in the split
regression.


``` r
borrow <- fit_borrowed_seasonal(y, x, 12)
borrow$lambda
```

```
#> [1] 1.360935
```

`x` is used here for its seasonal pattern and nothing else. A second version,
`pieces = "all"`, also puts the level and irregular of `x` in as regressors:

$$
y_t = \beta_\mu \hat{\mu}_{x,t} + \beta_\varepsilon \hat{\varepsilon}_{x,t} + \lambda \hat{\gamma}_{x,t} + \mu_t + \varepsilon_t
$$

That is the split regression with a drifting pattern, minus the seasonal
component of `y`.

### How much history the pattern is read from

A simpler version of the idea is to take the last 12 months of `x`, subtract
their average, and call the result the pattern. The smoother does a weighted
version of that. Its estimate
of the seasonal effect of `x` in, say, a March inside the gap is a weighted
average of what past Marches of `x` showed, relative to the level around
them. How fast the weights fall off going back in time is set by the
seasonal disturbance variance $\sigma^2_\omega$ of `x`.

If $\sigma^2_\omega$ is zero the pattern is fixed and every past year gets
the same weight. The larger $\sigma^2_\omega$ is next to the irregular
variance, the more of the weight goes to the latest year, and in the limit
the estimate is the last 12 months alone.

Using the last 12 months on their own is the right thing to do only in that
limit. Otherwise it gives up the averaging over years that removes the
irregular, and the pattern it reads off is one year's noise as much as
anything. The model estimates $\sigma^2_\omega$ and so chooses the weights
from the data.

### Cost and assumption

A seasonal pattern of its own takes 11 numbers to describe, one for each
month but one, where a borrowed pattern takes 1. With 15 years of `y` each of
the 11 is estimated from 15 values and the saving is worth little. With 3
years each is estimated from 3 values, and the saving could matter.

What is assumed is that the two patterns have the same shape. One number can
stretch a pattern or flip it. It cannot move a peak from August to December.
Write the pattern of `y` as the rescaled pattern of `x` plus whatever is left
over:

$$
\gamma_{y,t} = \lambda \gamma_{x,t} + \delta_t
$$

The leftover $\delta_t$ repeats every year, and the model has no term for it.
It can only go into the level, which has to wobble through the year to follow
it, or into the irregular. Either way it comes back as prediction error, and
since the level variance has been inflated to do the following, the intervals
widen too.

### Borrowing on the seat belt data

![plot of chunk rescale-shape](figures/rescale-shape-1.png)

The figure shows the two fixed patterns estimated separately, and the pattern
of `x` rescaled to fit the pattern of `y` as well as one number can. The
shapes are related, with a correlation of 0.87 across the
12 months, and rear-seat casualties swing about 1.43 times as
far as front-seat ones. (That figure comes from fitting one fixed pattern to
the other. The model above estimates $\lambda$ at 1.36 by a
different route, and the two need not agree.) But the fit is loose. Rear-seat
casualties peak in July and August, front-seat casualties in December. The
leftover $\delta_t$ has a standard deviation of 0.093
across the months, about the size of the irregular of `y` alone
(0.097).


|Model                                     |RMSE  |Mean 90% interval width |Coverage |
|:-----------------------------------------|:-----|:-----------------------|:--------|
|y alone                                   |0.105 |0.399                   |92%      |
|regression (Route 1)                      |0.072 |0.281                   |96%      |
|split regression, y keeps its own pattern |0.069 |0.279                   |100%     |
|borrowed pattern                          |0.207 |0.883                   |100%     |
|borrowed pattern, all pieces of x         |0.183 |0.954                   |100%     |

Borrowing the pattern fails here. Both versions are worse than `y` alone.
The level disturbance of `y` has a standard deviation of
0.071 in the borrowed model against
0.016 for `y` alone, because the level is
being used to follow the leftover pattern. The intervals are more than twice
as wide as a result. Adding the other
pieces of `x` does not rescue it. With a level that loose, the coefficient on
the level of `x` cannot be pinned down (-0.04,
against 0.62 in the split regression), so what `x`
knows about the level of `y` is lost along with the seasonal fit.

### On simulated data, with a short `y`

[`R/simulate_short.R`](R/simulate_short.R) tests the case the idea is made
for. It uses the simulated pairs of [the seasonal
section](#when-does-linking-the-seasonal-patterns-help), in which both series
start from the same seasonal pattern and then drift, with the drifts
correlated by $\rho_\omega$. So $\lambda = 1$ and $\delta_t = 0$ at the start,
and the lower $\rho_\omega$ and the faster the drift, the further the two
shapes have parted by the end. It adds pairs with $\rho_\omega = 1$, in which
the two patterns stay identical throughout and the assumption of the model
holds exactly. `x` is observed for all 180 months. `y` is
observed for only the 36 months before the 12-month gap, or for all 168 as a
comparison.


| Seasonal drift| Seasonal correlation|Regression, fixed |Split regression |Borrowed pattern |Borrowed, all pieces |
|--------------:|--------------------:|:-----------------|:----------------|:----------------|:--------------------|
|            0.1|                 0.00|1.02              |1.17             |1.28             |1.41                 |
|            0.1|                 0.50|1.01              |1.13             |1.12             |1.17                 |
|            0.1|                 0.80|1.00              |1.09             |1.01             |1.05                 |
|            0.1|                 0.95|1.00              |1.10             |0.97             |1.02                 |
|            0.1|                 1.00|1.01              |1.14             |0.95             |1.10                 |
|            0.3|                 0.00|1.02              |1.06             |2.27             |2.33                 |
|            0.3|                 0.50|0.97              |1.01             |1.81             |1.85                 |
|            0.3|                 0.80|0.95              |1.08             |1.37             |1.42                 |
|            0.3|                 0.95|0.94              |1.06             |0.98             |1.05                 |
|            0.3|                 1.00|0.94              |1.01             |0.88             |0.95                 |
|            0.6|                 0.00|1.01              |0.98             |2.78             |2.86                 |
|            0.6|                 0.50|0.93              |0.92             |2.18             |2.23                 |
|            0.6|                 0.80|0.81              |0.84             |1.53             |1.57                 |
|            0.6|                 0.95|0.74              |0.79             |0.96             |1.00                 |
|            0.6|                 1.00|0.71              |0.75             |0.67             |0.77                 |

That table is for 3 years of `y`. With 14 years:


| Seasonal drift| Seasonal correlation|Regression, fixed |Split regression |Borrowed pattern |Borrowed, all pieces |
|--------------:|--------------------:|:-----------------|:----------------|:----------------|:--------------------|
|            0.1|                 0.00|0.99              |0.96             |1.31             |1.29                 |
|            0.1|                 0.50|0.98              |0.97             |1.13             |1.13                 |
|            0.1|                 0.80|0.97              |0.95             |1.05             |1.01                 |
|            0.1|                 0.95|0.97              |0.94             |1.00             |0.96                 |
|            0.1|                 1.00|0.95              |0.92             |1.08             |0.92                 |
|            0.3|                 0.00|0.99              |0.73             |1.78             |1.78                 |
|            0.3|                 0.50|0.93              |0.70             |1.42             |1.41                 |
|            0.3|                 0.80|0.80              |0.70             |1.08             |1.08                 |
|            0.3|                 0.95|0.70              |0.64             |0.76             |0.73                 |
|            0.3|                 1.00|0.69              |0.65             |0.68             |0.64                 |
|            0.6|                 0.00|0.97              |0.56             |1.80             |1.81                 |
|            0.6|                 0.50|0.86              |0.54             |1.44             |1.44                 |
|            0.6|                 0.80|0.66              |0.48             |1.00             |0.99                 |
|            0.6|                 0.95|0.51              |0.42             |0.61             |0.61                 |
|            0.6|                 1.00|0.42              |0.39             |0.40             |0.39                 |

Each entry is RMSE over the gap relative to `y` alone with a fixed seasonal
pattern, fitted to the same stretch of `y`. The baseline and the regression
have fixed patterns here because 3 years are too few to estimate how fast a
pattern drifts. That makes these ratios lower than the ones in the seasonal
section, whose baseline had a drifting pattern, and the two sets should not
be compared. "Split regression" has a drifting pattern, and in it `y` keeps a
seasonal component of its own. The two borrowed models do not.



With 3 years of `y` and identical patterns ($\rho_\omega = 1$), borrowing is
the best model in the table. Its RMSE relative to `y` alone is
0.95, 0.88, 0.67 at the three drift speeds, against
1.01, 0.94, 0.71 for the regression and
1.14, 1.01, 0.75 for the split regression. One coefficient
estimated from 36 values does better than 11 estimated from 3 each.

The advantage does not survive much departure from the assumption. At
$\rho_\omega = 0.95$ the borrowed model scores about the same as `y` alone
(0.97, 0.98, 0.96), and the regression is ahead of it
at the two faster drift speeds. Even at a correlation of 0.95 the two
patterns have had 11 years to drift apart by the time `y` starts, and the
leftover $\delta_t$ is no longer small. At 0.8 and below the borrowed model is
no better than `y` alone in any setting, and its error is up to
2.78 times as large.

With 14 years of `y` there is nothing to gain. There is enough data to
estimate a pattern for `y`, and the split regression, which keeps one and
uses the pattern of `x` only for the drift, is as good as the borrowed model
where the patterns are identical and far better where they are not.

Two more results in the 3-year table are worth noting. Putting the other
pieces of `x` in ("all pieces") made the borrowed model worse in every
setting. And the split regression, the best of the univariate models with 14
years, is worse than the regression in most settings with 3. In both cases
the extra coefficients are too many for 36 observations, and the level
correlation in these pairs is only 0.5, so the level of `x` has little to
offer in return.

Borrowing the pattern is therefore a model for a short `y` whose seasonal
shape is known, from outside the data, to be the shape of `x`. A short series
does not have enough history to check the shape, so that knowledge has to
come from elsewhere.

### Using the borrowed pattern

`fit_borrowed_seasonal(y, x, period)` fits the model. Its `lambda` is
$\hat\lambda$, and `parts` holds the estimated seasonal pattern of `x`.
Before relying on it:

1. Estimate the two patterns separately on whatever history you have and plot
   them against each other, as in the figure above. Points close to a line
   through the origin are what the model needs.
2. Compare the level variance with that of `y` alone. A much larger one
   means the level is absorbing a mismatch in shape.
3. Hide the last stretch of `y` you have, fit this model and the regression
   to the rest, and compare them with `score`, as the worked example does.
   (`holdout_test` does not include this model.) Use the borrowed pattern
   only if it wins.

## Why some models work and others do not

This section sets out why the models came out as they did. Each point is
argued from the equations and then checked against the results.

### A second series removes only the error it is correlated with

Over the gap the level of `y` moves by the sum of its disturbances. `x`
reveals the part of each disturbance that it shares, and no more. For two
level disturbances with correlation $\rho$:

$$
\mathrm{Var}(\eta_{y,t} \mid \eta_{x,t}) = \sigma^2_\eta (1 - \rho^2)
$$

So even an `x` whose level is known exactly leaves $\sqrt{1 - \rho^2}$ of the
level error standing: 0.87 at $\rho = 0.5$, 0.60 at 0.8 and 0.31 at 0.95. The
gain depends on $\rho^2$, which is why it is small until the correlation is
high. The ratios in [the first simulation](#when-does-a-second-series-help)
with a clean `x` were 0.92,
0.71 and
0.45. They sit above the bound because
two parts of the error are out of reach of any `x`: the irregular of `y` in
the month being predicted, which was independent of `x` in the simulation,
and the uncertainty about where the level stood when `y` stopped.

The same formula applies to each component separately, with its own
correlation. On the seat belt data the level moves little, and most of the
benefit of `x` comes through the irregulars, whose estimated correlation is
0.65. That link alone would leave
$\sqrt{1 - 0.65^2} = 0.76$
of the irregular error. The regression's RMSE on the backtest is
0.71 of the baseline's, a little
better than that, the level link supplying the rest. (The correlation is an
estimate from one window, so the comparison is rough.) This is also why the
term that `predict` leaves out mattered so much on these data. It is the
irregular link, which carries most of what `x` has to give here.

### A component can only be wrong by as much as it moves

How much a component contributes to the error over the gap depends on how far
it can move in that time, and the components differ in this.

The level is a random walk, so its error variance grows by $\sigma^2_\eta$
every month without limit. A slope is worse: an error in the slope is
multiplied by the number of months. That is the reason the slope hurt on the
seat belt data, and hurt more at long horizons.

The seasonal pattern is bounded where the level is not. The seasonal
equation says that 12 consecutive effects sum to a disturbance,
$\sum_{j=0}^{11} \gamma_{t+1-j} = \omega_t$. Subtract the same equation one
month earlier and all but two terms cancel:

$$
\gamma_{t+1} - \gamma_{t-11} = \omega_t - \omega_{t-1}
\qquad \Longrightarrow \qquad
\mathrm{Var}(\gamma_{t+1} - \gamma_{t-11}) = 2 \sigma^2_\omega
$$

The seasonal effect of a month differs from the same month a year earlier by
a quantity with variance $2 \sigma^2_\omega$, however long the series has been
running. For a gap of a year or less, that is all the seasonal pattern can
contribute. So information about the seasonal pattern is worth having only
when $2 \sigma^2_\omega$ is not small next to the irregular variance. In the
seasonal simulation the irregular variance was 0.25, and $2 \sigma^2_\omega$
was 0.02, 0.18 and 0.72 at the three drift speeds. Linking the patterns did
nothing at the first, a little at the second and a lot at the third, in line
with those numbers. For the seat belt data the fitted $\sigma^2_\omega$ is
close to zero, and the joint models with drifting patterns scored within
0.001 of the one with fixed patterns.

### One coefficient is enough when one component dominates

The regression gives every part of `x` the same coefficient. The joint model
and the split regression give each component its own. Which is right depends
on whether the coefficients differ and on whether it matters.

They differ most when `x` carries noise that `y` does not share. The irregular
coefficient is then zero and the level coefficient is not, and a single
coefficient has to compromise. The formula in
[refinement 2](#2-regress-on-the-components-of-x) shows the compromise going
almost all the way to zero when the noise is large. That is the one setting
where the regression lost clearly, and separating the components, jointly or
in two steps, repaired it.

On the seat belt data the coefficients also differ: the split regression puts
0.62 on the level and
0.89 on the irregular, and the regression
settles on 0.79 for both. Yet the three models score the same. The
level moves so little over a year that the wrong coefficient on it costs
almost nothing, and the single coefficient is close to the right one for the
irregular, which carries most of the predictable variation. The simplest
model was enough there because the data are dominated by one component. The
fitted variances of a joint model, or of `fit_alone` applied to each series,
show whether that is so.

### A false restriction costs more than a spare parameter

Several models here are restricted versions of others: a fixed seasonal
pattern is a drifting one with $\sigma^2_\omega = 0$, the common level is the
joint model with $\rho = 1$, the borrowed pattern is the split regression
with `y`'s own pattern removed. The results are lopsided.

| Choice | Cost when the extra freedom is not needed | Cost when the restriction is false |
|:--|:--|:--|
| Joint model, where `x` is unrelated | 1.03 | |
| Linked seasonal drift, where the drifts are unrelated | 1.00 | |
| Fixed seasonal pattern, where it drifts | | up to 1.72 |
| Common level, where the levels are not one | | up to 2.23 |
| Borrowed seasonal pattern, where the shapes differ | | up to 2.78 |

Entries are RMSE relative to the baseline. In these two cases a covariance
the data did not need cost 3% or less, because an unneeded variance or
covariance is estimated near zero and then does nothing. Spare parameters are
not always that cheap. The slope cost 8 to 9% on the seat belt data, and with
3 years of `y` the split regression's extra coefficients cost 10 to 17% at
slow drift. But a restriction the data did not satisfy cost far more, up to
2.78 times the baseline's error,
because it forces a real movement into the wrong component.

A false restriction can also make the intervals too narrow, when the
variation it rules out is left out of the model's variance. Coverage of the
90% intervals fell to 79% for the fixed
pattern and 68% for the
common level. The borrowed pattern is an exception. Its level variance
inflates to follow the mismatch, so its intervals widen and coverage holds.

The common level shows how the damage arises. Two levels with correlation
$\rho$ drift apart by

$$
\mathrm{Var}\left( (\mu_{y,t+k} - \mu_{x,t+k}) - (\mu_{y,t} - \mu_{x,t}) \right) = 2 \sigma^2_\eta (1 - \rho) k
$$

over $k$ months. At $\rho = 0.95$ and $\sigma_\eta = 1$ that is $0.1 k$. Over
the 138 observed months of a simulated pair the two levels move apart by a
standard deviation of 3.7, against an irregular standard deviation of 1, and
the model can only treat that movement as irregular.

A restriction helps when there is too little data to estimate what it
replaces. The borrowed pattern was the best model with 3 years of `y` and
identical shapes, and gave nothing with 14. So prefer the freer model unless
the series is short. When it is short, base the restriction on knowledge of
the series, because the fit cannot check it.

### A failed computation looks like a failed model

A model can do badly for a reason that has nothing to do with the model. Four
such failures are described in the sections above, and each one produces a
table that reads as a finding.

1. A joint model that loses to the regression where the irregulars are
   correlated may be missing the irregular term that `predict` [leaves
   out](#what-predict-leaves-out).
2. A restricted model that does far worse than the model it is a special case
   of may have been fitted in a parametrisation the optimiser [cannot
   handle](#3-one-level-for-both-series).
3. Erratic results from a model with a drifting seasonal pattern may come
   from [starting values](#starting-values-for-a-drifting-pattern) that sent
   the optimiser to the lower peak.
4. A regression on estimated components that is bad in some samples and fine
   in others may have a component that is [zero apart from rounding
   error](#2-regress-on-the-components-of-x).

The common symptom is a model doing worse than another model that it contains
or equals. Two checks follow from that.

- A model that contains another as a special case must have a likelihood at
  least as high (`-fit$optim$value` is the log-likelihood of a fit from the
  functions here). If it does not, the optimiser has failed.
- Two forms of the same model must agree. Route 1 and the ARIMA(0,1,1)
  regression gave the same RMSE to three decimals and coefficients within
  0.01 of each other.

A third sign needs judgement. A variance fitted at exactly zero, or a
correlation at exactly 1, may be the truth, as with the seasonal variance on
the seat belt data, or a boundary the optimiser has run into, as with the
irregular variance in the starting-value study. Refitting from other starting
values tells them apart.

### What none of this fixes

Every model here predicts `y` from `x` using a relationship estimated before
the gap. If the relationship changes during the gap, the better the model
used `x`, the worse it does. The [seat belt law](#when-it-goes-wrong) is the
example, and there the baseline that ignores `x` was the best model. No
statistic computed from `x` and the earlier `y` can rule that out. [Watching
`x`](#7-watch-x-for-a-break) catches the changes that show in `x`.



## Using this on your own data

[`example.R`](example.R) is a template. Put your series where it says and run
it. Everything it needs is loaded by `source("R/models.R")`, which also loads
KFAS, and `source("R/extensions.R")` adds the refinements.

1. Put the two series on the same dates and frequency as `ts` objects, for
   example `ts(values, start = c(2010, 1), frequency = 12)`, and pad `y` with
   `NA` to the length of `x`. The models here need both series at the same
   frequency.
2. Plot them. Take logs if the swings grow with the level. If the series are
   on very different scales, logs or a rescaling will also help the optimiser.
3. Run `holdout_test`, which hides the last stretch of `y` that you do have
   and scores the baseline and the two routes on it. Use a hidden stretch about as long as
   your real gap. Add `drifting = TRUE` if the seasonal pattern may have
   changed over the years. If the regression trails the joint model, try
   `fit_regression_split`, and if you would sooner work with ARIMA models,
   `fit_arima`.
4. One holdout is weak evidence. If `y` is long enough, repeat the test at
   several earlier cut-off points, as `R/backtest.R` does for the seat belt
   data, and look at how often each model beats the baseline.
5. If a model that uses `x` beats the baseline consistently, refit it on all
   the data and read the predictions for the gap, as shown below. If not, use
   the baseline.
6. Run `monitor_x(y, x, period)` and look into any month where `x` is more
   than about 3 standard errors from what its own past predicted. Ask as well
   whether anything has happened since `y` stopped that would affect one
   series and not the other. [No model here survives
   that](#when-it-goes-wrong).
7. Check the fit. With `fit <- fit_regression(y, x, period)` or
   `fit_sutse(y, x, period)`, `fit$optim$convergence` should be 0 (the
   functions warn if it is not). `fit$beta` is the regression coefficient, and
   `cov2cor(fit$Q)` and `cov2cor(fit$H)` are the joint model's correlations. A
   coefficient whose sign contradicts what you know of the series, a level
   correlation of exactly 1 or -1, or a variance of exactly zero is a sign
   that the model is over-fitted or the optimiser has stopped at a boundary.
8. If you modelled logs, take `exp()` of the prediction and of both ends of
   the interval to get back to the original scale. The back-transformed
   prediction is a median, slightly below the mean.

The two calls that do most of the work, on the worked example (`y` is
`rear` with 1981 and 1982 missing, `x` is `front`):


``` r
round(holdout_test(y, x, period = 12, h = 24), 3)
```

```
#>             rmse width cover
#> alone      0.101 0.413 0.958
#> regression 0.081 0.285 0.917
#> sutse      0.079 0.277 0.917
```

`holdout_test` has hidden the last 24 observed months of `y` (1979 and 1980),
fitted the three models to what is left, and scored each on the hidden
months. Rows are models, and the columns are the measures used throughout
the guide. Here both routes beat `y` alone, so either can be used for the
real gap:


``` r
fit <- fit_regression(y, x, period = 12)
fit$optim$convergence                  # 0 means the optimiser finished normally
```

```
#> [1] 0
```

``` r
missing <- which(is.na(y))
head(cbind(time = time(x)[missing], fit$pred[missing, ]), 4)
```

```
#>         time      fit      lwr      upr
#> 145 1981.000 5.622384 5.488558 5.756211
#> 146 1981.083 5.617666 5.483020 5.752312
#> 147 1981.167 5.682666 5.547772 5.817561
#> 148 1981.250 5.841093 5.705615 5.976572
```

Every fitting function returns `pred`, a data frame with one row per month
and the prediction and interval for `y` in that month. The rows where `y` was
missing are the predictions for the gap.

## Variations

A changing seasonal pattern, a slope, a common level, several regressors and
lags are covered in the sections above. Three further changes were not
tested.

A smoother trend, or a slope in the joint model. [Refinement
4](#4-a-trend-with-a-slope) uses `SSMtrend(2, Q = list(NA, NA))` in the
univariate models. `SSMtrend(2, Q = list(0, NA))` gives a smoother trend. In
the joint model each `NA` becomes `matrix(NA, 2, 2)`.

A coefficient that changes over time. In Route 1, replace `x` in the formula
with `SSMregression(~ x, Q = NA)`. The coefficient then follows a random walk.
In the gap it stays at its last estimate and the interval widens to allow for
drift.

More than two series in the joint model. Route 2 extends by adding columns to
`Y`. The number of covariance parameters grows quickly, so with several
series the regression, which takes a matrix of them, is usually the practical
choice.

## Conclusions

How closely the two series are related matters more than which route links them.
In the simulations a level correlation of 0.5 cut the error by less than a
tenth, and the large gains came at 0.8 and above. On the seat belt data the
gain came mostly from correlated irregulars, and there the simple regression
cut the error to 0.71 of the
baseline's.

I would start with the regression and move to the split regression if `x` is
noisy and there are many years of `y`. In these tests the joint model was
never clearly more accurate than the split regression, and it was harder to
fit. Its main advantages are that it copes with missing values in `x` and
shows how the components of the two series are related.

I would not force the two series to share a level or a seasonal pattern
unless something other than the data says they do. Those restrictions gained
little when they were true and did the most damage when they were false.

A holdout test shows whether `x` helped in the past. It cannot show that the
relationship held during the gap, and the seat belt law is a reminder of how
wrong the predictions can be, with narrow intervals, when it did not. That
judgement has to come from someone who knows the series.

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

Box, G. E. P. and Jenkins, G. M. (1976). *Time Series Analysis: Forecasting
and Control*, revised edition. Holden-Day. The source of the airline model.

Helske, J. (2017). KFAS: Exponential family state space models in R. *Journal
of Statistical Software*, 78(10), 1-39.
[doi:10.18637/jss.v078.i10](https://doi.org/10.18637/jss.v078.i10)
