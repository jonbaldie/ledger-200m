# Ledger model cards

Each checkpoint links to its Hugging Face page. Run the examples from a directory containing `ledger.c`, the checkpoint and the sample CSV.

| Model card | Task | Checkpoint | Sample |
| --- | --- | --- | --- |
| [Ledger-200M](ledger-200m/README.md) | Compress a complete year | [`model.bin`](https://huggingface.co/jonbaldie/ledger-200m) | `example.csv` |
| [Ledger-3B](ledger-3b/README.md) | Compress with one of 15 experts | [`model3b.bin`](https://huggingface.co/jonbaldie/ledger-3b) | `example.csv` |
| [Ledger Masked-200M](ledger-masked-200m/README.md) | Fill gaps within a year | [`masked.bin`](https://huggingface.co/jonbaldie/ledger-masked-200m) | `partial.csv` |
| [Ledger Forecast-200M](ledger-forecast-200m/README.md) | Forecast the next year | [`forecast.bin`](https://huggingface.co/jonbaldie/ledger-forecast-200m) | `history.csv` |
| [Ledger Forecast-3B](ledger-forecast-3b/README.md) | Forecast with one of 15 experts | [`forecast3b.bin`](https://huggingface.co/jonbaldie/ledger-forecast-3b) | `history.csv` |
| [Ledger Forecast-200M control](ledger-forecast-200m-control/README.md) | Measure the effect of extra training | [`forecast_control.bin`](https://huggingface.co/jonbaldie/ledger-forecast-200m-control) | `history.csv` |

The [FDIC distribution record](../fdic-distribution.json) covers the source data. The weights have no specified license.
