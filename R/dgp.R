# Simulated pairs of series used by the simulation scripts.

# Two local-level series whose level disturbances have correlation `rho`.
# The irregulars are independent.
simulate_pair <- function(n, rho, sd_level = 1, sd_y = 1, sd_x = 1) {
  e1 <- rnorm(n)
  e2 <- rho * e1 + sqrt(1 - rho^2) * rnorm(n)
  list(y = cumsum(sd_level * e1) + rnorm(n, sd = sd_y),
       x = cumsum(sd_level * e2) + rnorm(n, sd = sd_x))
}

# A seasonal component in the form KFAS uses: each new value is minus the sum
# of the previous period - 1 values, plus a disturbance.
simulate_seasonal <- function(start, omega, period = 12) {
  g <- c(start[-1], numeric(length(omega)))
  for (t in seq_along(omega)) {
    g[period - 1 + t] <- -sum(g[t:(t + period - 2)]) + omega[t]
  }
  g[-(1:(period - 1))]
}

# Two monthly series, each a random-walk level plus a drifting seasonal
# pattern plus an irregular. The seasonal disturbances have correlation
# `rho_seas` and the level disturbances `rho_level`.
simulate_seasonal_pair <- function(n, rho_seas, sd_seas, rho_level = 0.5,
                                   sd_level = 0.15, sd_irr = 0.5,
                                   sd_pattern = 2, period = 12) {
  e1 <- rnorm(n)
  e2 <- rho_level * e1 + sqrt(1 - rho_level^2) * rnorm(n)
  w1 <- rnorm(n)
  w2 <- rho_seas * w1 + sqrt(1 - rho_seas^2) * rnorm(n)
  # Both series start from the same seasonal pattern, which sums to zero.
  start <- rnorm(period, sd = sd_pattern)
  start <- start - mean(start)
  list(y = cumsum(sd_level * e1) + simulate_seasonal(start, sd_seas * w1) +
         rnorm(n, sd = sd_irr),
       x = cumsum(sd_level * e2) + simulate_seasonal(start, sd_seas * w2) +
         rnorm(n, sd = sd_irr))
}
