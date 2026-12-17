---
tags:
  - finance
  - banking
  - tabular
  - ledger
  - time-series-forecasting
  - mixture-of-experts
---

# Ledger Forecast-3B

Ledger Forecast-3B estimates the next four quarterly reports for a US bank. Its 15 experts hold 3 billion weights. The router uses the available fields and a principal component score to select one expert with 200 million weights.

Use this model to study sparse histories. It beat Forecast-200M with just December assets, deposits and equity for both years. With two complete years, it made larger errors.

## Try the sample

Use a C11 compiler with 64-bit file offsets and a 64-bit `long`. Download [`ledger.c`](https://huggingface.co/jonbaldie/ledger-forecast-3b/resolve/main/ledger.c), [`forecast3b.bin` (12 GB)](https://huggingface.co/jonbaldie/ledger-forecast-3b/resolve/main/forecast3b.bin) and [`history.csv`](https://huggingface.co/jonbaldie/ledger-forecast-3b/resolve/main/history.csv) into one directory. Run these commands there.

```sh
cc -O3 -std=c11 ledger.c -lm -o ledger
./ledger forecast forecast3b.bin < history.csv
./ledger forecast-intervals forecast3b.bin < history.csv
```

`forecast` returns 128 estimates for the next calendar year. `forecast-intervals` appends 128 lower bounds followed by 128 upper bounds. The nominal 90% ranges apply to individual amounts.

The sample uses only December assets, deposits and equity for 2023 and 2024. The first forecast is March 2025 assets, in thousands of US dollars. It comes to **$150.01 million**. The bank reported **$156.28 million**.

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

[FDIC BankFind](https://banks.data.fdic.gov/bankfind-suite/financialreporting/report) reports provided 53,482 three-year training examples from 5,699 US banks. Training targets span 2012 through 2023. Each expert starts from Ledger Forecast-200M and trains on a subset of examples with 2023 targets. Selection and calibration used separate banks in 2024.

Scores show mean squared error across 128 transformed, standardized amounts per bank. Lower is better.

| Visible history | Original 200M | Forecast-3B |
| --- | ---: | ---: |
| 1 to 16 random amounts per year | 0.246735 | 0.246016 |
| December assets, deposits, and equity in both years | 0.386115 | 0.381370 |
| Both complete years | 0.089472 | 0.092030 |

With 1 to 16 amounts per year, the 95% interval for error reduction spanned −0.04% to 0.61%.

The test simulated gaps in complete reports for one year. Forecasts can miss abrupt changes and violate accounting identities.

These results cover US banks. We have not tested other companies.

[Evaluation record](https://github.com/jonbaldie/ledger-200m/blob/main/research/records/evaluation_forecast3b.json) for [`forecast3b.bin` (SHA-256 starting with `cebef9f52d0c`)](https://huggingface.co/jonbaldie/ledger-forecast-3b/resolve/main/forecast3b.sha256) · [CLI guide](https://github.com/jonbaldie/ledger-200m/blob/main/docs/USAGE.md) · [Training instructions](https://github.com/jonbaldie/ledger-200m/blob/main/research/README.md)
