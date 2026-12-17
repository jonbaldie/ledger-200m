# Run Ledger on a bank statement

## Build the command-line tool

Use a C11 compiler and the system math library. Run `make` from the repository root and run the examples below from the same directory. The checksum commands use `shasum`.

Git tracks checksums but excludes the weights. Use the [model list](../model-cards/README.md) to download the matching `.bin` file and place it in the repository root or [train a model](../research/README.md). Both 3B models require 64-bit file offsets and a 64-bit `long`.

Run `make test-models` with `sh` and `awk` to check the sample results for every original checkpoint you downloaded. [Experimental weight edits](WEIGHT_EDITS.md) have separate checksums.

## Compress a complete year

Keep each 64-number code with its checkpoint. Decoding with a different checkpoint can silently change the amounts.

```sh
shasum -a 256 -c checksums/model3b.sha256
./ledger encode model3b.bin < examples/example.csv > code.csv
./ledger decode model3b.bin < code.csv > restored.csv
./ledger reconstruct model3b.bin < examples/example.csv
```

`reconstruct` combines encoding and decoding. For Ledger-200M, substitute `model.bin` and `checksums/model.sha256` throughout. Each input line produces one output line. The 2:1 ratio counts scalar values at equal precision. CSV file sizes vary.

## Fill missing amounts

Keep all 128 positions. Put a question mark (`?`) in each unknown position. Enter at least one reported number. Use `0` only for reported zeros.

```sh
shasum -a 256 -c checksums/masked.sha256
./ledger impute masked.bin < examples/partial.csv
./ledger intervals masked.bin < examples/partial.csv
```

`impute` returns the 128 amounts, preserving supplied numbers. `intervals` appends 128 lower and then 128 upper estimates in the same order. [The worked example](../examples/completion.csv) labels the outputs and compares them with the original report in dollars. The CLI uses thousands of dollars throughout.

## Forecast a subsequent year

On one CSV line, put the older year's 128 entries first, followed by the latest year's 128 entries. Mark unknowns with `?`. Keep all 256 positions, even if an entire year is missing. Provide at least one number.

```sh
shasum -a 256 -c checksums/forecast.sha256
./ledger forecast forecast.bin < examples/history.csv
./ledger forecast-intervals forecast.bin < examples/history.csv
```

`forecast` returns 128 estimates for the following year. `forecast-intervals` appends lower and upper estimates in two blocks of 128. The [worked forecast](../examples/forecast.csv) compares the six-input example with 2025 reports in dollars. The CLI uses thousands of dollars.

Use the same history to compare the 15-expert forecast with the dense model.

```sh
shasum -a 256 -c checksums/forecast3b.sha256
./ledger forecast forecast3b.bin < examples/history.csv
./ledger forecast-intervals forecast3b.bin < examples/history.csv
```

[The comparison](../examples/forecast3b.csv) includes all 128 amounts in dollars, the original dense model, the MoE and a dense model trained on the same additional examples. Each forecast uses one 200M network. The 3B checkpoint occupies 12 GB on disk and switching experts loads another 800 MB of weights.

## Prepare your own input

Omit headers. Use one year per row for compression and imputation, two for forecasting. Follow the [FDIC definitions](https://api.fdic.gov/banks/docs/risview_properties.yaml). Enter amounts in thousands of U.S. dollars. Use all 32 fields in the order below for March, then June, September, and December. Keep the reported year-to-date income and expense values. Separate all entries with commas. Omit dates and bank identifiers.

```text
ASSET CHBAL SC LNLSNET LNATRES BKPREM INTAN ORE
LNRE LNCI LNCON LNAG LNRECONS LNRERES LNREMULT LNRENRES
DEP DEPNIDOM EQ LIAB COREDEP NALNLS P3LNLS P9LNLS
INTINC EINTEXP NIM NONII NONIX ELNATR ITAX NETINC
```

The compression commands require complete statements. The executable cannot detect a wrong field order or currency unit.

`examples/example.csv` contains the four 2025 reports for FDIC certificate 81, the first test bank in certificate order. In each decoded row, column 97 is December assets and column 128 is annual net income.

## Interpret the result

Treat the decoded values as estimates. Exact zeros, signs, and accounting identities can change. Keep the original statements for reporting. Only the forecast models predict a later year. All evaluations cover U.S. banks.

See the [200M results](MODEL.md), [3B comparison](MODEL3B.md), [masked evaluation](MASKED.md), [forecast evaluation](FORECAST.md), and [3B forecast comparison](FORECAST3B.md).
