---
tags:
  - finance
  - banking
  - tabular
  - ledger
  - imputation
---

# Ledger Masked-200M

Ledger Masked-200M fills gaps in one year of quarterly US bank reports. It preserves every supplied amount. A dense network with 200 million weights corrects a linear estimate using the visible amounts and their positions.

Use it to estimate missing amounts within a year. With three December figures, the model beat its linear baseline. With January through September available, the linear estimate was slightly better.

## Try the sample

Use a C11 compiler. Download [`ledger.c`](https://huggingface.co/jonbaldie/ledger-masked-200m/resolve/main/ledger.c), [`masked.bin` (800 MB)](https://huggingface.co/jonbaldie/ledger-masked-200m/resolve/main/masked.bin) and [`partial.csv`](https://huggingface.co/jonbaldie/ledger-masked-200m/resolve/main/partial.csv) into one directory. Run these commands there.

```sh
cc -O3 -std=c11 ledger.c -lm -o ledger
./ledger impute masked.bin < partial.csv
./ledger intervals masked.bin < partial.csv
```

`impute` returns 128 amounts. `intervals` appends 128 lower bounds followed by 128 upper bounds. The nominal 90% ranges apply to individual missing amounts.

The sample uses only December 2025 assets, deposits and equity. The first estimate is March 2025 assets, in thousands of US dollars. It comes to **$132.74 million**. The bank reported **$156.28 million**.

## Prepare your own input

One headerless CSV row holds 128 entries for one bank and calendar year. At least one amount is required. `?` means unknown. `0` means reported zero.

The 32 [FDIC fields](https://api.fdic.gov/banks/docs/risview_properties.yaml) repeat for March, June, September, and December. Amounts are in thousands of US dollars. Income and expenses are year to date.

```text
ASSET CHBAL SC LNLSNET LNATRES BKPREM INTAN ORE
LNRE LNCI LNCON LNAG LNRECONS LNRERES LNREMULT LNRENRES
DEP DEPNIDOM EQ LIAB COREDEP NALNLS P3LNLS P9LNLS
INTINC EINTEXP NIM NONII NONIX ELNATR ITAX NETINC
```

## Completion on 432 held-out banks in 2025

[FDIC BankFind](https://banks.data.fdic.gov/bankfind-suite/financialreporting/report) reports provided 65,586 complete bank-years from 6,179 US banks from 2010 through 2023. Training hides selected entries. The 2024 reports provide separate groups for model selection and calibration.

The scores are mean squared errors over hidden, transformed, standardized amounts. The linear baseline omits the neural correction. Lower is better.

| Visible amounts | Linear | Masked-200M |
| --- | ---: | ---: |
| December assets, deposits, and equity | 0.42934 | 0.39040 |
| All entries through September | 0.04928 | 0.04953 |

Real omissions may differ from simulated gaps. Estimates can violate accounting identities. The evaluation covers one year.

These results cover US banks. We have not tested other companies.

[Evaluation record](https://github.com/jonbaldie/ledger-200m/blob/main/research/records/evaluation_mask.json) for [`masked.bin` (SHA-256 starting with `8a203a2c0854`)](https://huggingface.co/jonbaldie/ledger-masked-200m/resolve/main/masked.sha256) · [CLI guide](https://github.com/jonbaldie/ledger-200m/blob/main/docs/USAGE.md) · [Training instructions](https://github.com/jonbaldie/ledger-200m/blob/main/research/README.md)
