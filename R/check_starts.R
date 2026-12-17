# How much do starting values matter for a model with a drifting seasonal?
#
# Fits a level + drifting seasonal + irregular model to simulated series
# (the x series of R/simulate_seasonal.R, 100 for each drift speed) from two
# sets of starting values: one scaled to the plain month-to-month changes,
# and the one R/models.R uses, scaled to the changes after the seasonal
# pattern has been differenced out. Writes results/starting_values.csv.

source("R/models.R")
source("R/dgp.R")

n <- 180
jobs <- expand.grid(rep = 1:100, sd_seas = c(0.1, 0.3, 0.6))

one <- function(j) {
  set.seed(20261220 + 1000 * j)
  x <- ts(simulate_seasonal_pair(n, 0.5, jobs$sd_seas[j])$x, frequency = 12)
  model <- SSModel(x ~ SSMtrend(1, Q = NA) + SSMseasonal(12, Q = NA), H = NA)
  plain <- log(stats::var(diff(x)) / c(10, 200, 2))
  aware <- c(start_logvar(x, 12)[1], start_logvar_seas(x, 12), start_logvar(x, 12)[2])
  f1 <- fitSSM(model, inits = plain, method = "BFGS")
  f2 <- fitSSM(model, inits = aware, method = "BFGS")
  data.frame(sd_seas = jobs$sd_seas[j], rep = jobs$rep[j],
             loglik_plain = -f1$optim.out$value, loglik_aware = -f2$optim.out$value,
             irregular_plain = f1$model$H[1, 1, 1], irregular_aware = f2$model$H[1, 1, 1])
}

library(parallel)
cl <- makeCluster(max(1, detectCores() - 2))
invisible(clusterEvalQ(cl, {source("R/models.R"); source("R/dgp.R")}))
clusterExport(cl, c("jobs", "n"))
out <- do.call(rbind, parLapplyLB(cl, seq_len(nrow(jobs)), one))
stopCluster(cl)
write.csv(out, "results/starting_values.csv", row.names = FALSE)

out$plain_worse <- out$loglik_aware - out$loglik_plain > 0.1
out$aware_worse <- out$loglik_plain - out$loglik_aware > 0.1
out$plain_zero <- out$irregular_plain < 1e-4
out$aware_zero <- out$irregular_aware < 1e-4
print(aggregate(cbind(plain_worse, aware_worse, plain_zero, aware_zero) ~ sd_seas, out, mean))
