# Practice pairs

Twelve pairs of related series to try the methods in the [guide](../guide.md)
on. There are no worked answers here.

`y` is the series to predict and `x` is the one to predict it from. Each file
in `data/` has the columns `date`, `y` and `x`, as published: no logs, no
seasonal adjustment, no filling in. To load a pair, from the repository root:

```r
source("R/models.R")
source("practice/read_pair.R")
p <- read_pair("gasoline")
plot(cbind(y = p$y, x = p$x))
```

## Complete pairs

Both series are fully observed, so hide the end of `y` yourself.

| Name | `y` | `x` | Frequency |
|---|---|---|---|
| `lung_deaths` | UK deaths from lung disease, women | The same, men | Monthly, 1974-1979 |
| `sales` | Sales (Box and Jenkins) | Their leading indicator | 150 periods |
| `global_temp` | Global temperature, Folland series | Global temperature, HL series | Yearly, 1880-1987 |
| `fish` | Fish recruitment in the Pacific | Southern Oscillation Index | Monthly, 1950-1987 |

## Pairs that are still being published

`y` comes out later than `x`, so most of these files end with months where `y`
is `NA`. For `gasoline` and `rent` the lag is only days or weeks, and when the
data were last downloaded both series had reached the same month.

| Name | `y` | `x` | Starts |
|---|---|---|---|
| `gasoline` | Consumer price index for gasoline | Retail pump price, monthly mean of weekly prices | 1990 |
| `home_prices` * | Case-Shiller national home price index | Zillow home value index | 1996 |
| `rent` * | Consumer price index for rent | Zillow observed rent index | 2015 |
| `air_travel` | Airline passengers, thousands a month | TSA checkpoint count, daily mean | 2019 |
| `job_openings` | JOLTS job openings, thousands | Indeed job postings index, monthly mean of daily values | 2020 |
| `jobs_md_construction` | QCEW private employment, Maryland construction, thousands | CES employment, same | 2014 |
| `jobs_wy_restaurants` | QCEW private employment, Wyoming food services, thousands | CES employment, same | 2014 |
| `co2` | CO2 at the South Pole, ppm | CO2 at Mauna Loa, ppm | 1975 |

\* Proprietary data, so the file is not in the repository. Run
`Rscript practice/get_data.R home_prices rent` to download both.

## Before you start

- `y` has missing months in the middle as well in `co2` (1980-81 and 2001)
  and `rent` (October 2025). `x` is complete in every file.
- `jobs_wy_restaurants` stops a quarter before `jobs_md_construction` because
  the latest quarter was withheld to protect confidentiality.
- The files hold today's revised figures, not what was published at the time.
  This matters most for the two `jobs_` pairs: past CES employment is
  re-based each year to counts that come mostly from the same source as the
  QCEW, so a test on older months can make `x` look better than it would have
  been in real time.

## For each pair

1. Plot both series. Before fitting anything, write down which components you
   think they share, and whether you expect `x` to help.
2. Decide on logs, the seasonal pattern and the length of the holdout.
3. Hide the end of `y`, fit, and compare with `y` alone.
4. Go back to what you wrote down. If you were wrong, work out why.

## Refreshing the data

`Rscript practice/get_data.R` downloads everything again, or name the pairs
you want. No API keys are needed.

## Sources

`lung_deaths` and `sales` come from R's `datasets` package, `global_temp`
from KFAS, and `fish` from astsa. Consumer prices, JOLTS and CES employment
(US Bureau of Labor Statistics), pump prices (US Energy Information
Administration), airline passengers (US Bureau of Transportation Statistics)
and the Case-Shiller index (S&P) are downloaded through FRED. QCEW employment
is from the BLS open data files, checkpoint counts from the TSA, and CO2 from
the NOAA Global Monitoring Laboratory. The postings index is from
[Indeed Hiring Lab](https://github.com/hiring-lab/job_postings_tracker),
licensed CC BY 4.0, averaged here by month. Zillow data are from Zillow
Research.
