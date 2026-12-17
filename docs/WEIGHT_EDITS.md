# Testing the strength of Ledger's neural corrections

The Forecast-200M control consistently improved when we multiplied the final weight matrix by **0.881213**. This reduces the learned correction by about 12% while preserving the linear forecast. The other edits had mixed results. All six original checkpoints remain unchanged.

## Try an edit

Download [the original control checkpoint](https://huggingface.co/jonbaldie/ledger-forecast-200m-control) into the repository root. Allow 800 MB for the copy. Run these commands there with Python 3.11 or later, NumPy, Make and a C11 compiler.

```sh
python3 research/edit_weights.py forecast_control.bin
make
./ledger forecast forecast_control.bin < examples/history.csv
./ledger forecast edits/forecast_control.bin < examples/history.csv
```

Substitute any [original checkpoint](../model-cards/README.md) in the first command. The script verifies the original and edited SHA-256 hashes against [the patches](../research/records/weight-edits.json). It refuses to overwrite a different file. For a 3B model, allow 12 GB for the copy. Use the [command for that model](USAGE.md) with its edited path.

## Results on held-out banks

Each cell gives the percentage reduction in mean squared error relative to that model's original checkpoint, with a 95% paired bootstrap interval in brackets. Positive values mean lower error. We score standardized amounts, with equal weight for each bank and input pattern. For missing values, only hidden amounts count. Reconstruction uses the equivalent principal component coordinates.

| Model | 2023 | 2025 |
| --- | ---: | ---: |
| Ledger-200M | −3.09 [−4.85, −1.73] | +0.78 [−0.38, +1.97] |
| Ledger-3B | −2.72 [−4.48, −1.29] | +0.94 [−0.25, +2.20] |
| Masked-200M | −0.11 [−0.43, +0.21] | +0.71 [+0.41, +1.02] |
| Forecast-200M | +0.41 [−0.10, +0.93] | +1.02 [+0.58, +1.49] |
| Forecast-200M control | +0.35 [+0.14, +0.56] | +0.90 [+0.70, +1.09] |
| Forecast-3B | +0.30 [−0.30, +0.93] | +0.93 [+0.48, +1.42] |

Only the control cleared the preset requirement of a positive lower bound in both years. Its error fell for all six input patterns in each year. The comparison concerns each checkpoint's own baseline. It does not rank the six models.

The 2023 and 2025 tests used 456 and 432 banks respectively, or 455 and 431 for forecasts. All belong to certificate hash bucket 9, excluded from training and edit selection. The 2023 period overlaps the training years. Many banks appear in both tests. Each interval uses 5,000 resamples of banks and covers one comparison at a time. These exploratory results cannot establish gains across other populations or market conditions.

## Forecasts for January through September 2026

We kept all three forecast edits fixed and ran the C executable with 2024 and 2025 histories. We scored the first 96 of 128 predicted amounts against the [FDIC reports](https://banks.data.fdic.gov/bankfind-suite/financialreporting/report) for 418 eligible banks in bucket 9. Each model improved on each of the six input patterns. This check covers three quarters and overlaps earlier tests by bank.

| Model | MSE reduction and 95% interval | Coverage of 90% intervals, original → edited |
| --- | ---: | ---: |
| Forecast-200M | +1.43% [+0.82, +2.11] | 89.97% → 89.93% |
| Forecast-200M control | +1.43% [+1.19, +1.66] | 89.50% → 89.61% |
| Forecast-3B | +1.51% [+0.76, +2.39] | 89.92% → 89.91% |

[The transfer results](../research/records/transfer.json) include the three report hashes, errors by pattern and interval coverage. Coverage counts individual amounts inside the predicted range.

## How the edits work

We found no nonfinite parameters or all-zero rows in the 6.8 billion original weights. We tested whether the neural correction systematically overshoots or undershoots its target.

1. Split the 2024 selection banks in half. Use the first half to estimate a single least-squares multiplier and a second set of multipliers by financial field or principal component. Pool the four quarters for each field and share gains across experts. Shrink each group toward one with a penalty equal to one quarter of the mean group correction energy. Limit multipliers to the range 0 to 2.
2. Choose the edit with lower error on the other half. Save the selected experiment even when the original scores better. Multiply each output row of the final matrix by its multiplier. Leave the encoder, other layers, routing and data transforms unchanged.
3. Recalculate the 90% interval widths for masked and forecast models on their separate 2024 calibration banks. Evaluate the saved binaries on both test sets without adjusting the edits.

To repeat the study, set up the [training environment](../research/README.md#set-up-the-training-environment) and run `.venv/bin/python research/fetch.py` to get the FDIC reports. The script reads the data transforms from each checkpoint. Place all six original checkpoints in the root. Start with an empty `edits/` directory and allow 28 GB for the edited copies. Run `.venv/bin/python research/study_weights.py` to write the binaries and `edits/weight-edits.json`. Each case in the JSON lists original and edited MSE in that order. Numerical results from refitting can vary with the hardware. Use `research/edit_weights.py` for exact copies.

With the original and edited forecast checkpoints in place, run `make` and then `.venv/bin/python research/verify_transfer.py` to check the 2026 forecasts. This downloads the three additional reports, checks the hashes and writes `edits/transfer.json`.
