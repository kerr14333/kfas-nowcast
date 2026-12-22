# Download the practice pairs and write one CSV per pair to practice/data.
# Run from the repository root:
#   Rscript practice/get_data.R                  # every pair
#   Rscript practice/get_data.R gasoline co2     # only these
#
# Each CSV has columns date, y, x. Values are as published: no logs, no
# seasonal adjustment, no filling in. No API keys are needed.
# Needs the curl package, plus rvest for air_travel, and KFAS and astsa for
# the pairs taken from those packages.

out_dir <- "practice/data"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ---- helpers ---------------------------------------------------------------

fetch <- function(url, agent = "curl/8.0") {
  path <- tempfile()
  for (try in 1:3) {
    res <- tryCatch(
      curl::curl_fetch_disk(url, path,
        handle = curl::new_handle(useragent = agent, timeout = 90)),
      error = function(e) list(status_code = conditionMessage(e)))
    if (identical(as.integer(res$status_code), 200L)) return(path)
    if (identical(as.integer(res$status_code), 404L)) break
    Sys.sleep(2)
  }
  stop("could not download ", url, " (", res$status_code, ")", call. = FALSE)
}

month_start <- function(d) as.Date(format(as.Date(d), "%Y-%m-01"))

fred <- function(id) {
  d <- read.csv(fetch(paste0("https://fred.stlouisfed.org/graph/fredgraph.csv?id=", id)),
                na.strings = c("", "."))
  data.frame(date = as.Date(d[[1]]), value = as.numeric(d[[2]]))
}

# Average daily or weekly values by month, leaving out a last month that is
# not over yet. `step` is the number of days between observations.
monthly_mean <- function(d, step) {
  d <- d[!is.na(d$value), ]
  last <- max(d$date)
  if (month_start(last + step) == month_start(last)) {
    d <- d[month_start(d$date) < month_start(last), ]
  }
  aggregate(value ~ date, transform(d, date = month_start(date)), mean)
}

# National row of a Zillow metro file, one column per month.
zillow <- function(file) {
  d <- read.csv(fetch(paste0("https://files.zillowstatic.com/research/public_csvs/", file)),
                check.names = FALSE)
  d <- d[d$RegionName == "United States", ]
  months <- grep("^\\d{4}-\\d{2}-\\d{2}$", names(d), value = TRUE)
  data.frame(date = month_start(months), value = as.numeric(unlist(d[1, months])))
}

# Private employment in one state and industry from the QCEW, in thousands.
# The open data files start in 2014.
qcew <- function(area, industry) {
  rows <- list()
  for (year in 2014:as.integer(format(Sys.Date(), "%Y"))) for (q in 1:4) {
    url <- sprintf("https://data.bls.gov/cew/data/api/%d/%d/area/%s.csv", year, q, area)
    path <- tryCatch(fetch(url), error = function(e) {
      if (grepl("(404)", conditionMessage(e), fixed = TRUE)) NULL else stop(e)
    })
    if (is.null(path)) next       # quarter not published yet
    d <- read.csv(path, colClasses = c(area_fips = "character",
                                       industry_code = "character"))
    d <- d[d$own_code == 5 & d$industry_code == industry, ]
    if (nrow(d) != 1) stop("expected one row in ", url)
    jobs <- unlist(d[paste0("month", 1:3, "_emplvl")])
    if (d$disclosure_code %in% "N") jobs[] <- NA
    rows[[length(rows) + 1]] <- data.frame(
      date = as.Date(sprintf("%d-%02d-01", year, 3 * (q - 1) + 1:3)),
      value = jobs / 1000)
  }
  do.call(rbind, rows)
}

# Put two monthly series on one unbroken run of months, from the first month
# both exist to the last month either does. Months without a value are NA.
join_months <- function(y, x) {
  y <- y[!is.na(y$value), ]
  x <- x[!is.na(x$value), ]
  date <- seq(max(min(y$date), min(x$date)), max(y$date, x$date), by = "month")
  data.frame(date = date, y = y$value[match(date, y$date)],
             x = x$value[match(date, x$date)])
}

ts_months <- function(z) {
  start <- as.Date(sprintf("%d-%02d-01", start(z)[1], start(z)[2]))
  data.frame(date = seq(start, by = "month", length.out = length(z)),
             value = as.numeric(z))
}

# ---- the pairs -------------------------------------------------------------

pairs <- list(
  lung_deaths = function() join_months(ts_months(datasets::fdeaths),
                                       ts_months(datasets::mdeaths)),

  sales = function() data.frame(date = 1:150, y = as.numeric(datasets::BJsales),
                                x = as.numeric(datasets::BJsales.lead)),

  global_temp = function() {
    e <- new.env()
    data("GlobalTemp", package = "KFAS", envir = e)
    data.frame(date = as.integer(time(e$GlobalTemp)),
               y = as.numeric(e$GlobalTemp[, "Folland"]),
               x = as.numeric(e$GlobalTemp[, "HL"]))
  },

  fish = function() join_months(ts_months(astsa::rec), ts_months(astsa::soi)),

  gasoline = function() join_months(fred("CUUR0000SETB01"),
                                    monthly_mean(fred("GASREGW"), 7)),

  home_prices = function() join_months(fred("CSUSHPINSA"),
    zillow("zhvi/Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_month.csv")),

  rent = function() join_months(fred("CUUR0000SEHA"),
    zillow("zori/Metro_zori_uc_sfrcondomfr_sm_month.csv")),

  air_travel = function() {
    days <- lapply(2019:as.integer(format(Sys.Date(), "%Y")), function(year) {
      this_year <- year == as.integer(format(Sys.Date(), "%Y"))
      url <- paste0("https://www.tsa.gov/travel/passenger-volumes",
                    if (!this_year) paste0("/", year))
      page <- rvest::read_html(fetch(url, agent = "Mozilla/5.0"))
      d <- as.data.frame(rvest::html_table(rvest::html_element(page, "table")))
      data.frame(date = as.Date(d[[1]], "%m/%d/%Y"),
                 value = as.numeric(gsub(",", "", d[[2]])))
    })
    days <- do.call(rbind, days)
    join_months(fred("ENPLANE"), monthly_mean(days[!duplicated(days$date), ], 1))
  },

  job_openings = function() join_months(fred("JTUJOL"),
                                        monthly_mean(fred("IHLIDXNSAUS"), 1)),

  jobs_md_construction = function() join_months(qcew("24000", "1012"),
                                                fred("SMU24000002000000001")),

  jobs_wy_restaurants = function() join_months(qcew("56000", "722"),
                                               fred("SMU56000007072200001")),

  co2 = function() {
    base <- "https://gml.noaa.gov/"
    mlo <- read.csv(fetch(paste0(base, "webdata/ccgg/trends/co2/co2_mm_mlo.csv")),
                    comment.char = "#")
    spo <- read.table(fetch(paste0(base, "aftp/data/trace_gases/co2/flask/surface/",
                                   "txt/co2_spo_surface-flask_1_ccgg_month.txt")))
    mlo$average[mlo$average < 0] <- NA
    join_months(
      data.frame(date = as.Date(sprintf("%d-%02d-01", spo$V2, spo$V3)), value = spo$V4),
      data.frame(date = as.Date(sprintf("%d-%02d-01", mlo$year, mlo$month)),
                 value = mlo$average))
  }
)

# ---- run -------------------------------------------------------------------

wanted <- commandArgs(trailingOnly = TRUE)
if (length(wanted) == 0) wanted <- names(pairs)
unknown <- setdiff(wanted, names(pairs))
if (length(unknown)) stop("no such pair: ", paste(unknown, collapse = ", "))

failed <- character()
for (name in wanted) {
  d <- tryCatch(pairs[[name]](), error = function(e) {
    message(name, ": ", conditionMessage(e))
    NULL
  })
  if (is.null(d)) { failed <- c(failed, name); next }
  write.csv(d, file.path(out_dir, paste0(name, ".csv")), row.names = FALSE, quote = FALSE)
  cat(sprintf("%-22s %4d rows, %s to %s\n", name, nrow(d),
              format(d$date[1]), format(d$date[nrow(d)])))
}
if (length(failed)) stop("failed: ", paste(failed, collapse = ", "))
