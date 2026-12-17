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

## Numeric input

One headerless CSV row holds all 128 amounts for one bank and calendar year.

The 32 [FDIC fields](https://api.fdic.gov/banks/docs/risview_properties.yaml) repeat for March, June, September, and December. Amounts are in thousands of US dollars. Income and expenses are year to date.

```text
ASSET CHBAL SC LNLSNET LNATRES BKPREM INTAN ORE
LNRE LNCI LNCON LNAG LNRECONS LNRERES LNREMULT LNRENRES
DEP DEPNIDOM EQ LIAB COREDEP NALNLS P3LNLS P9LNLS
INTINC EINTEXP NIM NONII NONIX ELNATR ITAX NETINC
```

## C11 inference

```sh
cc -O3 -std=c11 ledger.c -lm -o ledger
./ledger encode model.bin < example.csv > code.csv
./ledger decode model.bin < code.csv
./ledger reconstruct model.bin < example.csv
```

`encode` returns the 64-number code. `reconstruct` returns 128 estimates in input order. Decoding with a different checkpoint can silently change amounts.

## Reconstruction on 432 held-out banks in 2025

[FDIC BankFind](https://banks.data.fdic.gov/bankfind-suite/financialreporting/report) reports provided 65,586 complete bank-years from 6,179 US banks from 2010 through 2023. The dense autoencoder trains for four passes.

Mean squared error was 0.00104027 across 128 transformed, standardized amounts per bank. Rank-64 PCA scored 0.00145769. Ledger reduced error by 28.64%.

Compression loses information. Decoded amounts can change sign or violate accounting identities. The original reports remain authoritative.

[Source code and training instructions](https://github.com/jonbaldie/ledger200/blob/main/USAGE.md)
