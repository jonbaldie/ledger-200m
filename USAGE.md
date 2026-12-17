# Run and train Ledger

## Build the command-line tool

Run `make` from the repository root. The build requires a C11 compiler and the system math library.

Git tracks checksums but excludes the weights. Download the matching `.bin` file from the [model list](model-cards/README.md) and place it in the repository root or [train a model](#reproduce-training-and-evaluation). Both 3B models require 64-bit file offsets and a 64-bit `long`.

See [weight edits](WEIGHT_EDITS.md) to try the experimental checkpoints.

## Compress a complete year

Keep each 64-number code with its checkpoint. Decoding with a different checkpoint can silently change the amounts.

```sh
shasum -a 256 -c model3b.sha256
./ledger encode model3b.bin < example.csv > code.csv
./ledger decode model3b.bin < code.csv > restored.csv
./ledger reconstruct model3b.bin < example.csv
```

The last command combines both operations. For Ledger-200M, substitute `model.bin` and `model.sha256` throughout. Each input line produces one output line. The 2:1 ratio counts scalar values at equal precision. CSV file sizes vary.

## Fill missing amounts

Keep all 128 positions. Put a question mark (`?`) in each unknown position. Enter at least one reported number. Use `0` only for reported zeros.

```sh
shasum -a 256 -c masked.sha256
./ledger impute masked.bin < partial.csv
./ledger intervals masked.bin < partial.csv
```

`impute` returns the 128 amounts, preserving supplied numbers. `intervals` appends 128 lower and then 128 upper estimates in the same order. [The worked example](completion.csv) labels the outputs and compares them with the original report in dollars. The CLI uses thousands of dollars throughout.

## Forecast a subsequent year

On one CSV line, put the older year's 128 entries first, followed by the latest year's 128 entries. Mark unknowns with `?`. Keep all 256 positions, even if an entire year is missing. Provide at least one number.

```sh
shasum -a 256 -c forecast.sha256
./ledger forecast forecast.bin < history.csv
./ledger forecast-intervals forecast.bin < history.csv
```

The first command returns 128 estimates for the following year. The second appends lower and upper estimates in two blocks of 128. The [worked forecast](forecast.csv) compares the six-input example with 2025 reports in dollars. The CLI uses thousands of dollars.

Use the same history to compare the 15-expert forecast with the dense model.

```sh
shasum -a 256 -c forecast3b.sha256
./ledger forecast forecast3b.bin < history.csv
./ledger forecast-intervals forecast3b.bin < history.csv
```

[The comparison](forecast3b.csv) includes all 128 amounts in dollars, the original dense model, the MoE and a dense model trained on the same additional examples. Each forecast uses one 200M network. The 3B checkpoint occupies 12 GB on disk and switching experts loads another 800 MB of weights.

## Prepare your own input

Omit headers. Use one year per row for compression and imputation, two for forecasting. Follow the [FDIC definitions](https://api.fdic.gov/banks/docs/risview_properties.yaml). Enter amounts in thousands of U.S. dollars. Use all 32 fields in the order below for March, then June, September, and December. Keep the reported year-to-date income and expense values. Separate all entries with commas. Omit dates and bank identifiers.

```text
ASSET CHBAL SC LNLSNET LNATRES BKPREM INTAN ORE
LNRE LNCI LNCON LNAG LNRECONS LNRERES LNREMULT LNRENRES
DEP DEPNIDOM EQ LIAB COREDEP NALNLS P3LNLS P9LNLS
INTINC EINTEXP NIM NONII NONIX ELNATR ITAX NETINC
```

The compression commands require complete statements. The executable cannot detect a wrong field order or currency unit.

`example.csv` contains the four 2025 reports for FDIC certificate 81, the first test bank in certificate order. In each decoded row, column 97 is December assets and column 128 is annual net income.

## Interpret the result

Treat the decoded values as estimates. Exact zeros, signs, and accounting identities can change. Keep the original statements for reporting. Only the forecast models predict a later year. All evaluations cover U.S. banks.

See the [200M results](MODEL.md), [3B comparison](MODEL3B.md), [masked evaluation](MASKED.md), [forecast evaluation](FORECAST.md), and [3B forecast comparison](FORECAST3B.md).

## Reproduce training and evaluation

Training uses Python 3.12 and MLX on Apple silicon. Use a separate checkout because training replaces checkpoints and evaluation updates the saved results.

Set up the environment with `uv`.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
```

For Forecast-200M alone, follow the [forecast training steps](FORECAST.md#reproduce). For all models, run the full sequence below.

```sh
.venv/bin/python fetch.py
.venv/bin/python prepare.py
.venv/bin/python train.py
make
.venv/bin/python verify.py
.venv/bin/python train3b.py
.venv/bin/python verify3b.py
.venv/bin/python train_mask.py
.venv/bin/python verify_mask.py
.venv/bin/python forecast.py
.venv/bin/python train_forecast.py
.venv/bin/python verify_forecast.py
.venv/bin/python train_forecast3b.py
.venv/bin/python verify_forecast3b.py
```

The fetcher reuses local files in `raw/` and checks all 64 hashes against `source.sha256`. FDIC may revise a report or change row order. If the hashes change, compare the download with the original snapshot before using it as a new dataset. Seeded training can vary across hardware and library builds.

Masked training needs the prepared panel and the four 2023 reports in `raw/`. Forecast training builds its own panel from all 64 source files. Training Forecast-3B requires the trained dense forecast checkpoint. To recheck all six checkpoints, run `make` and the five verification scripts above. Keep `panel.npz`, `forecast.npz`, the source files, checkpoints and recorded training metadata. Inference only needs the executable and the selected weights.
