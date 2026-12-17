---
tags:
  - finance
  - banking
  - tabular
  - ledger
  - autoencoder
  - dimensionality-reduction
  - mixture-of-experts
---

# Ledger-3B

Ledger-3B compresses four quarterly reports for one US bank into 64 numbers. A mixture of 15 autoencoders holds 3 billion weights. The first principal component selects one expert. Encoding uses 100 million weights and decoding uses another 100 million.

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
./ledger encode model3b.bin < example.csv > code.csv
./ledger decode model3b.bin < code.csv
./ledger reconstruct model3b.bin < example.csv
```

`encode` returns the 64-number code. `reconstruct` returns 128 estimates in input order. Decoding requires the same checkpoint. Rounding the first code value can change the expert. The 12 GB file requires 64-bit offsets and a 64-bit `long`.

## Reconstruction on 432 held-out banks in 2025

[FDIC BankFind](https://banks.data.fdic.gov/bankfind-suite/financialreporting/report) reports provided 65,586 complete bank-years from 6,179 US banks from 2010 through 2023. Each expert starts from Ledger-200M and trains for three more passes on its assigned rows.

Mean squared error was 0.00102936 across 128 transformed, standardized amounts per bank. Ledger-200M scored 0.00104027. The 1.05% reduction includes the effect of extra training.

Compression loses information. Decoded amounts can change sign or violate accounting identities. The original reports remain authoritative.

[Source code and training instructions](https://github.com/jonbaldie/ledger200/blob/main/USAGE.md)
