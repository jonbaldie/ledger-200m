# Ledger Masked-200M

Use this model to estimate missing entries in a US bank's four quarterly reports. It keeps every supplied amount unchanged. It can accept just one number, though estimates from so little evidence can be poor.

## Try the three-number example

Download [`masked.bin` (800 MB)](https://huggingface.co/jonbaldie/ledger-masked-200m/resolve/main/masked.bin) into the repository root. Run `make` there with a C11 compiler. Then run the [inference commands](USAGE.md#fill-missing-amounts). The [partial row](../examples/partial.csv) contains the December assets, deposits and equity for FDIC certificate 81 in 2025. They are 141012, 115749 and 21602 in thousands of dollars. Each of the other 125 positions contains `?`. The model receives no date or certificate.

For December net income alone, print columns 128, 256 and 384. The numbers are the estimate, lower endpoint and upper endpoint, all in thousands of dollars.

```sh
./ledger intervals masked.bin < examples/partial.csv | awk -F, '{print $128, $256, $384}'
```

Use [examples/completion.csv](../examples/completion.csv) to compare all 128 amounts in **dollars**. The final column contains the full report for comparison. Only the three rows marked `supplied` were visible to the model. Keep the original observations and missingness flags when using results downstream.

### How much does context matter?

This bank reported $473,000 of annual net income. The C executable produced the following results, rounded to the nearest dollar.

| Visible information | Estimated annual net income | Empirical range |
| --- | ---: | ---: |
| December assets, deposits and equity | $1,464,830 | $321,993 to $6,215,003 |
| The first three quarters | $469,942 | $292,262 to $732,252 |
| All amounts except annual net income | $485,181 | $301,694 to $757,267 |

The sparse estimate is more than three times the reported income. The close Q4 estimate is one example. The other 127 values in the last case include accounting components directly related to income.

To try the second row, replace December with 32 question marks. Set `n=127` to hide just annual net income.

```sh
awk -v n=96 -F, 'BEGIN {OFS=","} {for(i=n+1;i<=128;i++) $i="?"; print}' examples/example.csv |
  ./ledger intervals masked.bin | awk -F, '{print $128, $256, $384}'
```

## What the model learns

The model uses the [same FDIC panel](MODEL.md#data-provenance) as the compression models. It trains all 200,000,000 neural weights from scratch. The fixed statistics come from the 65,586 training bank-years. The code keeps an observation mask alongside the amounts. It hides targets before it constructs any input features.

First, a linear regression estimates every unknown entry from the observed entries. For standardized amounts `x`, the training covariance `C` includes a diagonal term of 0.00001. Let `O` index observed entries and `H` hidden entries. The baseline and residual scales use the following equations.

```text
B = solve(C[O,O], C[O,H])
base[O] = x[O]
base[H] = x[O] B
sd[H] = sqrt(diag(C[H,H] - C[H,O] B))
```

Next, the neural network learns corrections to the regression. The first 128 inputs are the principal component scores of the baseline divided by their training standard deviations and clipped to ±6. The next 128 are +1 for observed entries and −1 for hidden entries. The model uses these layer widths.

```text
encoder   256  5000  9872  5000   64
decoder    64  5000  9872  5000  128
```

Each half applies SiLU after its first three matrices. The estimated standardized amount is `base + 0.3 × sd × decoder(encoder(input))` for each missing position. The inverse standardization and hyperbolic sine restore the original units. The 64 numbers describe a correction. Reconstruction also needs the observed amounts and mask.

## Training and calibration

The first four passes reshuffle the full training panel. Every group of up to 16 rows shares a new random mask so the rows can reuse the covariance solve. The sampler chooses 17 to 125 visible positions (35%), a missing quarter (20%), one field hidden in all quarters (15%), just the December triple (10%), 1 to 16 visible positions (15%) or a single missing amount (5%). These percentages are sampling probabilities.

After two passes, the neural correction still increased the selection error. A diagnostic on the selection banks suggested that recent residuals were more useful than equally many older residuals. A second stage therefore starts from the best of the four general passes. It trains for six passes on the 3,700 training rows from 2023 alone, reshuffling and changing masks every four rows. It uses a fresh optimizer and seed 862. The best score across both stages determines the checkpoint. Neither stage trains on 2024 or 2025 reports.

MLX trains with Adam, batches of up to 512, seed 861 and a pseudo-Huber loss on hidden errors divided by their conditional standard deviations. Hidden cells have equal weight within a row. Rows have equal weight. [Training history](../research/records/training_mask.json) gives the learning rates and scores. Selection uses the lowest average scaled squared error across six fixed mask scenarios on 232 banks from 2024.

The other 233 banks from 2024 set empirical 90% ranges. For each mask group and column, the model stores the upper sample quantile at 90% of absolute scaled errors. Groups cover the exact December triple, a missing quarter, a missing field across all quarters, other sparse inputs and remaining masks. The last group uses calibration masks with 17 to 125 visible positions. A single missing value uses that group's range too. The endpoints reverse the amount transform after adding or subtracting the calibrated radius.

Coverage measures the fraction of individual hidden cells inside their ranges. It can vary across banks, columns, years and patterns of missing data. A range does not cover an entire statement with 90% probability. Supplied values have equal lower and upper endpoints because the CLI copies them through.

## Storage

The checkpoint starts with the eight bytes `LEDGERM1`. Little-endian float32 values follow in the [original statistics order](MODEL.md#checkpoint-format), then the 128 × 128 covariance, five rows of 128 range multipliers and the eight network matrices in forward order. Matrices store output rows contiguously. The file occupies 800,135,688 bytes. [Pure C inference](../ledger.c) uses a partial Cholesky factorization to compute the linear estimate and conditional scales.

## Limits

The network estimates amounts independently of any requirement that balance sheets add up exactly. It can produce negative amounts and inconsistent subtotals. These figures are unsuitable as a substitute for the original accounts. The training masks are artificial. Real omissions may have different causes. Missing Q4 is a retrospective completion test on revised historical data. There is no prospective forecasting evaluation.

## Held-out results

The [verification script](../research/verify_mask.py) ran the C executable on all 432 test banks from 2025 once per scenario. The model received only visible amounts and question marks. Each bank contributes the mean squared error over its hidden standardized amounts. This test metric uses the original standardized coordinates. The selection metric also divides each error by the conditional standard deviation.

The comparator uses the same visible values and conditional regression, with the neural correction disabled. Positive reductions favor the neural model. The 95% intervals use 5,000 paired resamples of banks with masks fixed. They exclude variation across training seeds, masking draws and years. Coverage is the observed fraction of hidden amounts inside the model's nominal 90% ranges.

| Hidden information | Linear MSE | Masked MSE | Error reduction | 95% interval | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| All except December assets, deposits and equity | 0.42934 | 0.39040 | 9.07% | 7.01% to 11.21% | 88.58% |
| All except 1 to 16 random entries | 0.34986 | 0.32011 | 8.50% | 6.82% to 10.16% | 89.65% |
| Scattered gaps, 17 to 125 visible | 0.09480 | 0.09166 | 3.31% | 1.92% to 4.73% | 89.77% |
| One field throughout the year | 0.25294 | 0.24267 | 4.06% | 0.33% to 7.87% | 87.56% |
| All of Q4 | 0.04928 | 0.04953 | −0.51% | −1.20% to 0.18% | 89.58% |
| One entry | 0.03624 | 0.03587 | 1.01% | −4.05% to 6.27% | 90.28% |

The neural correction showed no clear gain for Q4 or a single missing amount. The complete masked model reduced Q4 error by 26.41% relative to copying Q3, a simpler baseline that ignores year-to-date accumulation. Median absolute annual net income error across banks was $452,959 with the first three quarters visible and $1,403,777 with only the December triple.

The [evaluation record](../research/records/evaluation_mask.json) includes hidden cell counts, interval widths and comparisons with the training mean. All eight weight matrices changed. C preserved every observed number. The largest absolute difference between C and the reference calculation for standardized estimates and range endpoints was below 0.0000021.
