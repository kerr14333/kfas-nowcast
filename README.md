# kfas-nowcast

Two related time series, one of which stops before the other. This repository
shows how to predict the missing recent stretch of the shorter series from the
longer one with the R package [KFAS](https://cran.r-project.org/package=KFAS),
and how to test whether the longer series is helping.

**Read [guide.md](guide.md).** It works through a real example (front-seat and
rear-seat road casualties from R's `Seatbelts` data), compares two ways of
linking the series against a baseline that ignores the second series, and
shows a case where the method fails.

## What is here

| File | What it does |
|---|---|
| [`guide.md`](guide.md) | The guide, with code, output and figures. |
| `guide.Rmd` | Source of the guide. |
| `run_all.R` | Reruns the scripts and rebuilds the guide. |
| [`example.R`](example.R) | Template to adapt to your own two series. |
| [`R/models.R`](R/models.R) | The three models, scoring, and a holdout test. |
| `R/backtest.R` | Rolling backtest on the seat belt data. |
| `R/simulate.R` | Simulation of when a second series helps. |
| `results/` | Saved output of the backtest and simulation. |

## Running it

You need R with the `KFAS` and `knitr` packages:

```r
install.packages(c("KFAS", "knitr"))
```

From the repository root:

```
Rscript example.R                 # the template, on the seat belt data
Rscript run_all.R --skip-sim      # backtest, then rebuild guide.md
Rscript run_all.R                 # the same, and rerun the simulation first
```

The simulation fits 4,800 models and takes about 20 minutes. Its results are
saved in `results/simulation.csv`, so `--skip-sim` is enough unless you change
`R/simulate.R`.

Built and checked with R 4.4.1 and KFAS 1.5.1 on Windows.

## Short version

Pad the short series with `NA` out to the present. Then either add the long
series as a regressor:

```r
library(KFAS)
model <- SSModel(y ~ x + SSMtrend(1, Q = NA) + SSMseasonal(12, Q = 0), H = NA)
fit <- fitSSM(model, inits = log(var(diff(y), na.rm = TRUE) / c(10, 2)), method = "BFGS")
pred <- predict(fit$model, interval = "prediction", level = 0.9)
```

or model both series together with correlated components (see the guide).
`pred` has a prediction and interval for every time point, including the ones
where `y` was `NA`.

In the guide's simulation the regression did as well as the joint model when
the long series was clean, and the joint model did better when the long
series was noisy. Neither helped much unless the two series' underlying
levels were strongly correlated. Both fail if the relationship between the
series changes during the gap, which is the one thing the data cannot tell
you.
