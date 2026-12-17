---
tags:
  - finance
  - banking
  - tabular
  - ledger
  - time-series-forecasting
---

# Ledger Forecast-200M

Ledger Forecast-200M estimates the next four quarterly reports for a US bank from two years of complete or partial financials. A dense network with 200 million weights corrects a linear forecast.

Start here for forecasting. In the 2025 test the neural correction helped most when we revealed only a few amounts. With only the latest full year, the linear forecast performed better.

## Try the sample

Use a C11 compiler. Download [`ledger.c`](https://huggingface.co/jonbaldie/ledger-forecast-200m/resolve/main/ledger.c), [`forecast.bin` (800 MB)](https://huggingface.co/jonbaldie/ledger-forecast-200m/resolve/main/forecast.bin) and [`history.csv`](https://huggingface.co/jonbaldie/ledger-forecast-200m/resolve/main/history.csv) into one directory. Run these commands there.

```sh
cc -O3 -std=c11 ledger.c -lm -o ledger
./ledger forecast forecast.bin < history.csv
./ledger forecast-intervals forecast.bin < history.csv
```

`forecast` returns 128 estimates for the next calendar year. `forecast-intervals` appends 128 lower bounds followed by 128 upper bounds. The nominal 90% ranges apply to individual amounts.

The sample uses only December assets, deposits and equity for 2023 and 2024. The first forecast is March 2025 assets, in thousands of US dollars. It comes to **$150.48 million**. The bank reported **$156.28 million**.

## Prepare your own input

One headerless CSV row holds 256 entries for two consecutive calendar years, older year first. At least one amount is required. `?` means unknown. `0` means reported zero.

The 32 [FDIC fields](https://api.fdic.gov/banks/docs/risview_properties.yaml) repeat for March, June, September, and December. Amounts are in thousands of US dollars. Income and expenses are year to date.

```text
ASSET CHBAL SC LNLSNET LNATRES BKPREM INTAN ORE
LNRE LNCI LNCON LNAG LNRECONS LNRERES LNREMULT LNRENRES
DEP DEPNIDOM EQ LIAB COREDEP NALNLS P3LNLS P9LNLS
INTINC EINTEXP NIM NONII NONIX ELNATR ITAX NETINC
```

## Forecasts for 431 held-out banks in 2025

[FDIC BankFind](https://banks.data.fdic.gov/bankfind-suite/financialreporting/report) reports provided 53,482 three-year training examples from 5,699 US banks. Training targets span 2012 through 2023. Training included random gaps and complete histories. Selection and calibration used separate banks in 2024.

Scores show mean squared error across 128 transformed, standardized amounts per bank. Lower is better.

| Visible history | Linear | Forecast-200M |
| --- | ---: | ---: |
| 1 to 16 random amounts per year | 0.265915 | 0.246735 |
| December assets, deposits, and equity in both years | 0.423570 | 0.386115 |
| Latest complete year alone | 0.088703 | 0.090936 |
| Both complete years | 0.090058 | 0.089472 |

The linear baseline uses the same inputs with the neural correction disabled.

The test simulated gaps in complete reports for one year. Forecasts can miss abrupt changes and violate accounting identities.

These results cover US banks. We have not tested other companies.

[Evaluation record](https://github.com/jonbaldie/ledger-200m/blob/main/research/records/evaluation_forecast.json) for [`forecast.bin` (SHA-256 starting with `d99378a6f6af`)](https://huggingface.co/jonbaldie/ledger-forecast-200m/resolve/main/forecast.sha256) · [CLI guide](https://github.com/jonbaldie/ledger-200m/blob/main/docs/USAGE.md) · [Training instructions](https://github.com/jonbaldie/ledger-200m/blob/main/research/README.md)
