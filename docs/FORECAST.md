# Ledger Forecast-200M

Ledger forecasts the next four quarterly reports for one bank. The input contains up to 256 amounts for the two preceding calendar years. The output contains all 128 amounts for the next year. The model has no access to bank names, certificate numbers, future reports or economic forecasts.

## Run a six-number example

Download [`forecast.bin` (800 MB)](https://huggingface.co/jonbaldie/ledger-forecast-200m/resolve/main/forecast.bin) into the repository root. Run these commands there with Make, a C11 compiler and `shasum`.

```sh
make
shasum -a 256 -c checksums/forecast.sha256
./ledger forecast forecast.bin < examples/history.csv
./ledger forecast-intervals forecast.bin < examples/history.csv
```

Each row of [examples/history.csv](../examples/history.csv) contains two consecutive years in [Ledger field order](USAGE.md#prepare-your-own-input), oldest first. Enter amounts in thousands of USD. Use a question mark for each unknown value and a numeric zero for a reported zero. A completely missing older year still takes 128 question marks. The CLI rejects rows without any known amount.

The example uses only December assets, deposits and equity for 2023 and 2024. In a one-based CSV these are columns 97, 113, 115 and 225, 241, 243. The forecast row contains March through December 2025 in the same quarterly order. Income and expense values remain year to date. `forecast-intervals` adds 128 lower and 128 upper endpoints. [The labeled output](../examples/forecast.csv) converts the results to dollars and includes the reported values for comparison.

The first eligible test certificate is 81. Its supplied amounts were $155.755M in assets, $112.250M in deposits and $16.640M in equity for 2023, followed by $149.533M, $116.766M and $18.803M for 2024.

| December 2025, millions of USD | Forecast | Empirical range | Reported |
| --- | ---: | ---: | ---: |
| Assets | 153.352 | 137.217 to 171.341 | 141.012 |
| Net loans | 96.190 | 61.662 to 149.456 | 84.745 |
| Deposits | 117.836 | 105.778 to 131.231 | 115.749 |
| Equity | 19.281 | 16.298 to 22.800 | 21.602 |
| Annual net income | 1.374 | 0.263 to 6.376 | 0.473 |

The forecast missed the decline in assets and overestimated net income by about $901,000. The reported amounts all fall within these five ranges, some of which are wide.

## Data and time split

[FDIC Institution Financial and Regulatory Data](../research/records/fdic-distribution.json) supplies the same public-domain snapshot as [Ledger-200M](MODEL.md#data-provenance). The [64 file hashes](../checksums/source.sha256) identify the exact releases used. Join the same certificate across three consecutive years. Require all 32 fields for all 12 quarters before hiding history. Earlier and later training windows can overlap for the same bank. Each certificate stays in one partition, using the SHA-256 hash of its decimal representation modulo 10.

| Role | Target years | Buckets | Banks | Windows |
| --- | --- | --- | ---: | ---: |
| Fit | 2012 to 2023 | 0 to 7 | 5,699 | 53,482 |
| Select checkpoint | 2024 | 8 | 232 | 232 |
| Calibrate ranges | 2024 | 8 | 232 | 232 |
| Test | 2025 | 9 | 431 | 431 |

The holdout measures one historical year using a snapshot downloaded after that year. Filings can contain revisions, and a certificate split can leave related banks in different partitions. Complete triples favor surviving banks. Simulated missingness may differ from real omissions. Use the estimates for exploration. The model can miss rare events and violate accounting identities or sign constraints.

## How much the older year helps

For sparse histories, the value of the earlier year depended on what it added. Across five additional random draws, revealing 1 to 16 older values alongside 1 to 16 latest values reduced error by **25.7%** compared with hiding those older values (95% paired interval 23.0% to 28.4%). The two-year model beat the linear forecast on the same inputs by **6.5%** (5.3% to 7.7%). The five model errors ranged from 0.2411 to 0.2570.

That first comparison gives the model more data. In a follow-up check, move the older positions into the latest year and fill duplicate positions with other randomly chosen latest-year fields until the counts match. The two-year input had **2.2% higher** error than this equally sized latest-year input (0.7% to 3.6% higher). Repeating just the same December triple in the older year also increased error by 0.75% (0.13% to 1.40%). When choosing what to collect, the results favor additional current figures if those are available.

The five draws use the MLX reference and average errors within each bank before bootstrapping. They vary the mask on one checkpoint and one test year. They do not measure variation across training runs or economic cycles.

## 2025 results from the C executable

Each row below covers 431 banks and all 128 target positions per bank. The score is mean squared error after the training target transform, averaged equally across banks and cells. Lower is better. Unlike checkpoint selection, this score gives no extra weight to targets with low conditional variance. The linear baseline sets the neural correction to zero. The copy baseline fills missing historical amounts with the same conditional estimates and carries the latest year's raw amounts forward.

| Visible history | Ledger | Linear | Copy | Error reduction vs linear, 95% interval | Range coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both December triples | 0.3861 | 0.4236 | 0.4350 | 8.8% (6.7 to 11.1) | 88.6% |
| Latest December triple | 0.3832 | 0.4184 | 0.4281 | 8.4% (6.4 to 10.5) | 88.2% |
| Random 1 to 16 per year | 0.2467 | 0.2659 | 0.2743 | 7.2% (6.0 to 8.5) | 89.8% |
| Both complete years | 0.0895 | 0.0901 | 0.1349 | 0.7% (−0.7 to 2.0) | 91.3% |
| Latest complete year alone | 0.0909 | 0.0887 | 0.1349 | −2.5% (−4.0 to −1.1) | 89.6% |
| Random 33 to 255 total | 0.1045 | 0.1035 | 0.1316 | −1.0% (−2.6 to 0.5) | 90.6% |

Resample whole banks in 5,000 paired bootstrap draws. Intervals crossing zero leave the difference unresolved. The neural correction was beneficial for the three sparse patterns. It increased error for the latest complete year alone. With both December triples, median absolute errors were $12.65M for December assets and $1.56M for annual net income. Median errors can differ from the aggregate ranking. For deposits in this case the linear forecast did slightly better, $12.39M versus $12.65M.

[The evaluation](../research/records/evaluation_forecast.json) also records field-level errors, range widths, changes from the initialized weights in all eight matrices, and numerical agreement with the MLX reference. The largest absolute difference between C and the reference across all transformed point and range values was below 0.000002.

## How it learns

Each of the 384 quarter and field positions has its own training scale, mean and standard deviation. Apply the inverse hyperbolic sine to each amount divided by its scale, then standardize. The scale is one tenth of the median absolute amount with a floor of 10 in thousands of dollars.

Fit a joint covariance on training windows and add 0.0001 to the diagonal. Given the visible historical positions, compute conditional linear estimates for every missing position and a conditional standard deviation for each target. For the neural input, project the completed history onto its 256 training principal components, whiten and clip to ±6, then append 256 visibility flags encoded as ±1. The joint fit includes training targets. Each neural example draws its input values solely from the visible history. The conditioning code receives just the historical block and its mask at prediction time.

The dense network uses widths 512, 5000, 9808, 5000, 64, 5000, 9808, 5000 and 128. The eight matrices contain 200,000,000 trainable weights. Hidden layers use SiLU except for the linear 64-value bottleneck. For each target, add 0.3 times the network output times the conditional standard deviation to the conditional estimate, then invert the transform. The statistical fit and range coefficients are separate from the weight count.

Train from scratch with Adam and a smooth robust loss, averaging twice the square root of one plus squared scaled residual, minus two. Share each mask across groups of 16 shuffled training rows. Use paired December triples 20% of the time, a latest triple 10%, random sparse pairs 35%, one sparse year 10%, random partial histories 15%, full pairs 5% and full latest years 5%. Resample each pass. A sparse pair reveals 1 to 16 uniformly sampled positions in each year. A partial history reveals 33 to 255 positions across both years.

Run three passes on all training windows. Restart Adam from the best checkpoint for six further passes on the 3,678 windows ending in 2023, with four rows per mask. Choose the lowest 2024 mean squared error divided cell by cell by conditional variance across five fixed scenarios. They include the two triple patterns, sparse pairs, a single sparse year and partial histories. Pass nine won with 0.9362 scaled validation error, compared with 1.0829 using only the linear estimates. The [training record](../research/records/training_forecast.json) contains validation scores, rates, seed and model hash.

Fit a separate 90th percentile of absolute scaled errors per output on the other half of the 2024 banks for each of the six test patterns. Exact paired and latest triples have separate ranges. Other inputs with up to 32 values use sparse-pair calibration. Complete histories and complete latest years alone each have their own calibration. Remaining inputs use partial-history calibration. These are empirical marginal ranges. Coverage varies across amounts, masks and years. They do not give a joint probability for the entire statement.

## Reproduce

Use the [training environment](../research/README.md#set-up-the-training-environment) and run the following from a separate checkout. Training replaces the local forecast checkpoint. Inference uses C11 and the system math library.

```sh
.venv/bin/python research/fetch.py
.venv/bin/python research/forecast.py
.venv/bin/python research/train_forecast.py
make
.venv/bin/python research/verify_forecast.py
```

The checkpoint starts with `LEDGERF1`. The remaining arrays are little-endian binary32 in row-major order. They hold three 384-value normalization arrays, a 256 by 256 basis, 256 component scales, a 384 by 384 covariance, six by 128 range multipliers and eight output-major weight matrices.
