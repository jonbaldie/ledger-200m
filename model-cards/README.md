# Choose a Ledger checkpoint

For a first forecast, try [Forecast-200M](ledger-forecast-200m/README.md). It takes two years of partial reports and predicts the next four quarters. Each model card includes download links, C11 commands and an example result.

| Task | Model card | Hugging Face | Sample input |
| --- | --- | --- | --- |
| Forecast a year | [Forecast-200M](ledger-forecast-200m/README.md) | [forecast.bin](https://huggingface.co/jonbaldie/ledger-forecast-200m) | [Two years](../examples/history.csv) |
| Fill gaps within a year | [Masked-200M](ledger-masked-200m/README.md) | [masked.bin](https://huggingface.co/jonbaldie/ledger-masked-200m) | [Partial year](../examples/partial.csv) |
| Compress a complete year | [Ledger-200M](ledger-200m/README.md) | [model.bin](https://huggingface.co/jonbaldie/ledger-200m) | [Full year](../examples/example.csv) |
| Test specialist forecasters | [Forecast-3B](ledger-forecast-3b/README.md) | [forecast3b.bin](https://huggingface.co/jonbaldie/ledger-forecast-3b) | [Two years](../examples/history.csv) |
| Measure the effect of extra training | [Forecast-200M control](ledger-forecast-200m-control/README.md) | [forecast_control.bin](https://huggingface.co/jonbaldie/ledger-forecast-200m-control) | [Two years](../examples/history.csv) |
| Test specialist compressors | [Ledger-3B](ledger-3b/README.md) | [model3b.bin](https://huggingface.co/jonbaldie/ledger-3b) | [Full year](../examples/example.csv) |

Each 200M download is about 800 MB. Each 3B model stores 15 experts in 12 GB and uses one per row. Forecast-3B [performed worse with two complete years](../docs/FORECAST3B.md#comparison-on-the-same-431-banks) than the original Forecast-200M.

The [FDIC distribution record](../research/records/fdic-distribution.json) covers the source data. The weights have no specified license.
