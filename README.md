# kfas-nowcast

You have two related time series, and one of them stops before the other.
This repository shows how to predict the missing recent stretch of the shorter series from the
longer one with the R package [KFAS](https://cran.r-project.org/package=KFAS),
and how to test whether the longer series is helping.

Start with [guide.md](guide.md). It works through a real example (front-seat and
rear-seat road casualties from R's `Seatbelts` data), compares two ways of
linking the series against a baseline that ignores the second series, looks
at what changes when the two seasonal patterns are related, and shows a case
where the method fails. The models are written out as equations as well as
code.

## What is here

| File | What it does |
|---|---|
| [`guide.md`](guide.md) | The guide, with code, output and figures. |
| `guide.Rmd` | Source of the guide. |
| `run_all.R` | Reruns the scripts and rebuilds the guide. |
| [`example.R`](example.R) | Template to adapt to your own two series. |
| [`R/models.R`](R/models.R) | The three models, scoring, and a holdout test. |
| [`R/extensions.R`](R/extensions.R) | Refinements: split regression, common level, borrowed seasonal pattern, ARIMA regression, break monitor, wider intervals. |
| `R/backtest.R` | Rolling backtest on the seat belt data. |
| `R/backtest_extensions.R` | Finer backtest of the refinements, scored month by month. |
| `R/simulate.R` | Simulation of when a second series helps. |
| `R/simulate_seasonal.R` | Simulation of when linking the seasonal patterns helps. |
| `R/simulate_extensions.R` | Simulation of the refinements. |
| `R/simulate_arima.R` | Simulation of the ARIMA regression. |
| `R/simulate_short.R` | Simulation of borrowing a seasonal pattern when `y` is short. |
| `R/check_starts.R` | Check of how starting values affect a drifting seasonal fit. |
| `R/dgp.R` | The simulated series the simulations share. |
| `results/` | Saved output of the backtest and simulations. |
| [`practice/`](practice/README.md) | Twelve more pairs of series to practise on, without answers. |

## Running it

You need R with the `KFAS` and `knitr` packages:

```r
install.packages(c("KFAS", "knitr"))
```

From the repository root:

```
Rscript example.R                 # the template, on the seat belt data
Rscript run_all.R --skip-sim      # backtest, then rebuild guide.md
Rscript run_all.R                 # the same, and rerun the simulations first
```

The simulations are slow, about two hours in all on a 16-core machine.
`R/simulate.R` takes about 20 minutes on one core and
`R/simulate_seasonal.R` about 40 minutes on 14; the others take 5 to 15
minutes each. Their results are saved in `results/`, so `--skip-sim` is
enough unless you change a script or a model.

Built and checked with R 4.4.1 and KFAS 1.5.1 on Windows.

## Short version

Pad the short series with `NA` out to the present. Then either add the long
series as a regressor:

```r
library(KFAS)
model <- SSModel(y ~ x + SSMtrend(1, Q = NA) + SSMseasonal(12, Q = 0), H = NA)
source("R/models.R")    # for start_logvar
fit <- fitSSM(model, inits = start_logvar(y, 12), method = "BFGS")
pred <- predict(fit$model, interval = "prediction", level = 0.9)
```

or model both series together with correlated components (see the guide).
`pred` has a prediction and interval for every time point, including the ones
where `y` was `NA`.

In the guide's simulation the regression did as well as the joint model when
the long series was clean, and the joint model did better when the long
series was noisy. A regression on the level, seasonal and irregular of the
long series, each with its own coefficient, matched the joint model and is
easier to fit. Neither route helped much unless the two series' underlying
levels were strongly correlated. Linking the seasonal patterns of the two
series helped only when the patterns drifted quickly and together.

Every model here fails if the relationship between the two series changes
during the gap, and no test on the observed data can detect that.

One warning for anyone adapting the joint model: for a missing value KFAS's
`predict` leaves out what the irregular of the other series says about it.
`predict_joint` in `R/models.R` puts it back, and the guide explains why.
