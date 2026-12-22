# Read one practice pair as two ts objects on the same dates.
#   source("practice/read_pair.R")
#   p <- read_pair("gasoline")
#   plot(cbind(y = p$y, x = p$x))
read_pair <- function(name, dir = "practice/data") {
  path <- file.path(dir, paste0(name, ".csv"))
  if (!file.exists(path)) {
    stop(path, " not found. Run: Rscript practice/get_data.R ", name)
  }
  d <- read.csv(path)
  if (is.character(d$date)) {            # monthly, dates like 1990-08-01
    first <- as.integer(strsplit(d$date[1], "-")[[1]])
    make <- function(v) ts(v, start = first[1:2], frequency = 12)
  } else {                               # years, or a plain count
    make <- function(v) ts(v, start = d$date[1])
  }
  list(y = make(d$y), x = make(d$x))
}
