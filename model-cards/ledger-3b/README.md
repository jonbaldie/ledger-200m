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

Choose this model if a 1.05% reduction in average reconstruction error over Ledger-200M justifies a 12 GB download. Median absolute percentage errors for assets and net income increased slightly.

## Try the sample

Use a C11 compiler with 64-bit file offsets and a 64-bit `long`. Download [`ledger.c`](https://huggingface.co/jonbaldie/ledger-3b/resolve/main/ledger.c), [`model3b.bin` (12 GB)](https://huggingface.co/jonbaldie/ledger-3b/resolve/main/model3b.bin) and [`example.csv`](https://huggingface.co/jonbaldie/ledger-3b/resolve/main/example.csv) into one directory. Run these commands there.

```sh
cc -O3 -std=c11 ledger.c -lm -o ledger
./ledger encode model3b.bin < example.csv > code.csv
./ledger decode model3b.bin < code.csv
./ledger reconstruct model3b.bin < example.csv
```

`encode` returns the 64-number code. `reconstruct` returns 128 estimates in input order. Decoding requires the same checkpoint. Rounding the first code value can change the expert.

The sample uses the complete 2025 reports. The first reconstruction is March 2025 assets, in thousands of US dollars. It comes to **$151.36 million**. The bank reported **$156.28 million**.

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

[FDIC BankFind](https://banks.data.fdic.gov/bankfind-suite/financialreporting/report) reports provided 65,586 complete bank-years from 6,179 US banks from 2010 through 2023. Each expert starts from Ledger-200M and trains for three more passes on its assigned rows.

Mean squared error was 0.00102936 across 128 transformed, standardized amounts per bank. Ledger-200M scored 0.00104027. The 1.05% reduction includes the effect of extra training.

Compression loses information. Decoded amounts can change sign or violate accounting identities. The original reports remain authoritative.

These results cover US banks. We have not tested other companies.

[Evaluation record](https://github.com/jonbaldie/ledger-200m/blob/main/research/records/evaluation3b.json) for [`model3b.bin` (SHA-256 starting with `67b9995b1d57`)](https://huggingface.co/jonbaldie/ledger-3b/resolve/main/model3b.sha256) · [CLI guide](https://github.com/jonbaldie/ledger-200m/blob/main/docs/USAGE.md) · [Training instructions](https://github.com/jonbaldie/ledger-200m/blob/main/research/README.md)
