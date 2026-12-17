# Ledger

Ledger is a collection of neural models for US bank financial statements. The models learn from quarterly FDIC reports and work directly with numbers. Inference runs in pure C.

- **Forecast** the next four quarters from two years of partial financials.
- **Fill gaps** in a single year while keeping the reported amounts unchanged.
- **Compress** a complete year of 128 amounts into 64 numbers for approximate reconstruction.

The [model cards](model-cards/README.md) describe each model and its limits.

## Try a forecast

The [sample input](history.csv) contains one bank's assets, deposits, and equity for December 2023 and December 2024. Ledger Forecast-200M uses those six amounts to estimate all four quarters of 2025. [Compare the forecast with the reported amounts](forecast.csv) without installing anything.

Download [`forecast.bin`](https://huggingface.co/jonbaldie/ledger-forecast-200m/resolve/main/forecast.bin) (800 MB) to the repository root or [train Forecast-200M](USAGE.md#reproduce-training-and-evaluation). The example requires Make and a C11 compiler.

```sh
make
./ledger forecast forecast.bin < history.csv
```

The command prints 32 estimates per quarter in thousands of US dollars. The linked comparison uses dollars.

The [usage guide](USAGE.md) covers the other commands, the CSV field order, and training.
