# Ledger Forecast-3B

Forecast the next bank-year from two partial years of financials with a mixture of 15 neural networks. One expert runs per row. Each expert has 200,000,000 weights, for 3,000,000,000 total. The router, conditional estimates and interval calibration use additional fixed statistics.

## Comparison on the same 431 banks

**Keep the dense model as the default.** The MoE's strongest result came from knowing just assets, deposits and equity in December of both years. It reduced error by 1.23% against the original dense model and 1.57% against the continued dense model in that setting. Its advantage disappeared with most other patterns, and it made larger errors with two complete years.

The primary test reveals 1 to 16 random values in each of 2023 and 2024. The MoE reduced error by **0.29%** against the original dense model, with a 95% paired interval from −0.04% to 0.61%. That leaves the difference unresolved. Against the dense control with the same extra training examples, the MoE had **0.64% higher** error (0.20% to 1.09% higher).

| Visible history | Original 200M | MoE 3B | Continued 200M | MoE error reduction vs original, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Random 1 to 16 per year | 0.246735 | 0.246016 | 0.244446 | 0.29% (−0.04 to 0.61) |
| Both December triples | 0.386115 | 0.381370 | 0.387441 | 1.23% (0.79 to 1.69) |
| Latest December triple | 0.383232 | 0.381507 | 0.381996 | 0.45% (−0.04 to 0.94) |
| Random 33 to 255 total | 0.104538 | 0.105414 | 0.105917 | −0.84% (−1.28 to −0.41) |
| Latest complete year alone | 0.090936 | 0.090679 | 0.091953 | 0.28% (−0.11 to 0.65) |
| Both complete years | 0.089472 | 0.092030 | 0.090843 | −2.86% (−3.53 to −2.21) |

Scores are mean squared error across all 128 standardized, transformed target amounts, averaged equally by bank. Lower scores are better. All three C runs used identical input strings for every case and the same targets. The original scores reproduce the [dense evaluation](../research/records/evaluation_forecast.json). The intervals resample 431 paired banks with replacement 5,000 times. Secondary comparisons are exploratory, without adjustment for multiple tests.

Five more sparse draws used the original evaluation seeds and MLX reference. The MoE scored 0.247746 on average, compared with 0.248759 for the original and 0.247515 for the continued control. Averaging each bank's errors across draws before resampling, the MoE improved by 0.41% (0.16% to 0.65%) against the original and by −0.09% (−0.50% to 0.31%) against the control. The extra examples alone may account for the small sparse gain.

The main sparse test gave 89.82% coverage for nominal 90% MoE ranges and 89.81% for the original. For December assets the MoE's median absolute error rose from $30.86M to $32.10M. For annual net income it fell from $1.374M to $1.359M. The aggregate score can mask differences in individual fields.

All 15 experts received test inputs, between 86 and 244 rows each. All 120 matrices changed during specialization. The largest absolute difference between C and MLX across transformed MoE estimates and range endpoints was below 0.000002.

This is one retrospective test year and one training run for each model. The banks and targets were held out of fitting, but the dense results on this set were already known. The [source limitations](FORECAST.md#data-and-time-split) apply here too. Masks are simulated, filings may have been revised, and the test requires three complete years. Forecasts can violate accounting identities.

## Use it

Download [`forecast3b.bin` (12 GB)](https://huggingface.co/jonbaldie/ledger-forecast-3b/resolve/main/forecast3b.bin) into the repository root. Run these commands there with Make, a C11 compiler, 64-bit file offsets, a 64-bit `long` and `shasum`.

```sh
make
shasum -a 256 -c checksums/forecast3b.sha256
./ledger forecast forecast3b.bin < examples/history.csv
./ledger forecast-intervals forecast3b.bin < examples/history.csv
```

Use the same [256 input positions](USAGE.md#prepare-your-own-input) as the dense forecaster. Put the older year first. Enter amounts in thousands of USD, `?` for unknowns and numeric zeros for reported zeros. Each row needs at least one amount. `forecast` emits 128 estimates. `forecast-intervals` appends the 128 lower and 128 upper endpoints. The [example](../examples/forecast3b.csv) shows dollars and actual reports for certificate 81, based on just the December assets, deposits and equity in [2023 and 2024](../examples/history.csv).

The C11 executable reads one 800 MB expert and keeps it until the next route change. A 64-bit `long` is required. The 12 GB model can be expensive to read for unsorted streams. The verifier sorts by predicted expert and restores the original order before scoring. Only the inputs determine the route.

## How routing works

Each expert starts from [Ledger Forecast-200M](FORECAST.md). The statistical forecast, training transforms and layer widths stay fixed. The router groups histories by the observed positions. Inside each group, the router uses the first principal component of the conditionally completed history. It divides by the training standard deviation, clips to ±6 and compares the result with quantiles fitted on the first training pass. The score uses no certificate, date or target value. A score equal to a threshold routes to the higher bin.

| Visible history, in priority order | Zero-based expert indices |
| --- | --- |
| December assets, deposits and equity in both years only | 0 to 2 |
| Same triple in the latest year only | 3 and 4 |
| Other inputs with at most 32 values | 5 to 8 |
| All 256 values | 9 and 10 |
| All 128 latest values and no older values | 11 and 12 |
| Other inputs | 13 and 14 |

The binary format starts with `LEDGERF3`, then the same normalization arrays, basis, component scales and covariance as [the dense file](FORECAST.md#reproduce). Six newly calibrated sets of 128 range multipliers follow. Nine little-endian binary32 thresholds follow those, in groups of 2, 1, 3, 1, 1 and 1. The final 15 blocks each hold an expert's eight matrices in dense order.

## Training and controls

The starting checkpoint learned from 53,482 windows at 5,699 banks using the same [FDIC snapshot](../checksums/source.sha256). The latest training target is 2023. Fine-tuning reuses the 3,678 windows ending in 2023. Each pass creates 29,424 examples. Each bank contributes the six patterns above, another random sparse pair and one sparse single year. The fixed patterns repeat, while the random masks change between passes.

Train all eight matrices of each expert independently with Adam and the dense model's scaled robust loss. Use batches of up to 768, with learning rates 0.00003 and 0.000015. Choose a single pass for all 15 experts by minimizing mean squared scaled residuals over all six patterns for the same 232 selection banks in 2024. Refit 90th percentile absolute scaled errors by field and mask group on the other 232 banks in 2024.

The continued dense control starts from the same weights and sees the exact same two sets of examples. It has one optimizer and shuffles across all routes. Each expert has a separate optimizer. Per pass the dense control takes 39 updates, while the experts take 2 to 4 updates each, totaling 46. Each model selects its own pass. This controls for extra examples, without fully isolating parameter count or computation.

Both runs selected pass two. On the six 2024 selection patterns the starting dense model scored 0.9106, the MoE scored 0.9113 and the continued dense model scored 0.8840. These are mean squared errors scaled by conditional variance. The earlier dense model card reports five selection patterns, so the pattern mix differs from this comparison.

## Reproduce

Start with the [dense forecast artifacts](FORECAST.md#reproduce), including its evaluation and example. Use Python 3.12 and the repository's pinned NumPy and MLX versions on Apple silicon. Allow at least 40 GB of extra disk space for both candidate passes and final checkpoints. Run from a separate checkout. Training replaces local checkpoints, metadata and hashes.

```sh
.venv/bin/python research/train_forecast3b.py
make
.venv/bin/python research/verify_forecast3b.py
```

Use `forecast_control.bin` with the same C commands to run the continued dense model. See the [training record](../research/records/training_forecast3b.json) and [comparison](../research/records/evaluation_forecast3b.json).
