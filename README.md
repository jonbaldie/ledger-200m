# Ledger

Ledger estimates US bank financials from quarterly FDIC reports. You can forecast a year, fill gaps in a statement or compress 128 amounts into 64 numbers. Inference runs locally in C11.

## Forecast a year from six amounts

The [sample](examples/history.csv) gives a bank’s assets, deposits and equity for December 2023 and December 2024. Ledger Forecast-200M estimated **$150.48 million** in assets for March 2025. The bank reported **$156.28 million**. [Compare all 128 estimates with the reports](examples/forecast.csv).

To try it, download [`forecast.bin` (800 MB)](https://huggingface.co/jonbaldie/ledger-forecast-200m/resolve/main/forecast.bin) into the repository root. With Make, a C11 compiler and `awk`, run these commands there.

```sh
make
./ledger forecast forecast.bin < examples/history.csv | awk -F, '{printf "March assets: $%.2f million\n", $1 / 1000}'
```

```text
March assets: $150.48 million
```

Omit the pipe to see all four quarters in thousands of US dollars. Forecasts can miss abrupt changes and violate accounting identities.

## Choose a model

- [Forecast-200M](model-cards/ledger-forecast-200m/README.md) predicts four quarters from two years of complete or partial reports.
- [Masked-200M](model-cards/ledger-masked-200m/README.md) estimates missing amounts within a year and preserves the figures you supply.
- [Ledger-200M](model-cards/ledger-200m/README.md) compresses a complete year for approximate reconstruction.

[Compare all six checkpoints](model-cards/README.md) · [Prepare your own input](docs/USAGE.md#prepare-your-own-input) · [Reproduce the research](research/README.md)
