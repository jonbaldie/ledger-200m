---
tags:
  - finance
  - banking
  - tabular
  - ledger
  - autoencoder
  - dimensionality-reduction
---

# Ledger-200M

Ledger-200M compresses four quarterly reports for one US bank into 64 numbers. An autoencoder with 200 million weights corrects the reconstruction from principal component analysis (PCA).

Use the code when you can tolerate reconstruction error. Keep the original figures for accounting.

## Try the sample

Use a C11 compiler. Download [`ledger.c`](https://huggingface.co/jonbaldie/ledger-200m/resolve/main/ledger.c), [`model.bin` (800 MB)](https://huggingface.co/jonbaldie/ledger-200m/resolve/main/model.bin) and [`example.csv`](https://huggingface.co/jonbaldie/ledger-200m/resolve/main/example.csv) into one directory. Run these commands there.

```sh
cc -O3 -std=c11 ledger.c -lm -o ledger
./ledger encode model.bin < example.csv > code.csv
./ledger decode model.bin < code.csv
./ledger reconstruct model.bin < example.csv
```

`encode` returns the 64-number code. `reconstruct` returns 128 estimates in input order. Decoding with a different checkpoint can silently change amounts.

The sample uses the complete 2025 reports. The first reconstruction is March 2025 assets, in thousands of US dollars. It comes to **$150.79 million**. The bank reported **$156.28 million**.

## Prepare your own input

One headerless CSV row holds all 128 amounts for one bank and calendar year.

The 32 [FDIC fields](https://api.fdic.gov/banks/docs/risview_properties.yaml) repeat for March, June, September, and December. Amounts are in thousands of US dollars. Income and expenses are year to date.

```text
ASSET CHBAL SC LNLSNET LNATRES BKPREM INTAN ORE
LNRE LNCI LNCON LNAG LNRECONS LNRERES LNREMULT LNRENRES
DEP DEPNIDOM EQ LIAB COREDEP NALNLS P3LNLS P9LNLS
INTINC EINTEXP NIM NONII NONIX ELNATR ITAX NETINC
```

## Reconstruction on 432 held-out banks in 2025

[FDIC BankFind](https://banks.data.fdic.gov/bankfind-suite/financialreporting/report) reports provided 65,586 complete bank-years from 6,179 US banks from 2010 through 2023. The dense autoencoder trains for four passes.

Mean squared error was 0.00104027 across 128 transformed, standardized amounts per bank. Rank-64 PCA scored 0.00145769. Ledger reduced error by 28.64%.

Compression loses information. Decoded amounts can change sign or violate accounting identities. The original reports remain authoritative.

These results cover US banks. We have not tested other companies.

[Evaluation record](https://github.com/jonbaldie/ledger-200m/blob/main/research/records/evaluation.json) for [`model.bin` (SHA-256 starting with `45aa2634a836`)](https://huggingface.co/jonbaldie/ledger-200m/resolve/main/model.sha256) · [CLI guide](https://github.com/jonbaldie/ledger-200m/blob/main/docs/USAGE.md) · [Training instructions](https://github.com/jonbaldie/ledger-200m/blob/main/research/README.md)
