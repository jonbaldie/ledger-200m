# Reproduce the Ledger models

Training and evaluation use Python 3.12 and MLX on Apple silicon. To [run a downloaded checkpoint](../docs/USAGE.md), you only need the C executable.

Use a separate checkout. Training replaces checkpoints and checksums. Evaluation writes reports and examples. Run all commands from the repository root with Make, a C11 compiler, `curl` and `uv` installed.

## Set up the training environment

```sh
uv venv --python 3.12
uv pip install -r research/requirements.txt
```

## Reproduce training and evaluation

For Forecast-200M alone, follow the [forecast training steps](../docs/FORECAST.md#reproduce). For all models, run the full sequence below. The six final checkpoints occupy about 27 GB. Allow extra space for the [compression experts](../docs/MODEL3B.md#training-and-storage) and [forecast candidates](../docs/FORECAST3B.md#reproduce).

```sh
.venv/bin/python research/fetch.py
.venv/bin/python research/prepare.py
.venv/bin/python research/train.py
make
.venv/bin/python research/verify.py
.venv/bin/python research/train3b.py
.venv/bin/python research/verify3b.py
.venv/bin/python research/train_mask.py
.venv/bin/python research/verify_mask.py
.venv/bin/python research/forecast.py
.venv/bin/python research/train_forecast.py
.venv/bin/python research/verify_forecast.py
.venv/bin/python research/train_forecast3b.py
.venv/bin/python research/verify_forecast3b.py
```

The fetcher reuses local files in `raw/` and checks all 64 hashes against `checksums/source.sha256`. FDIC may revise a report or change row order. If the hashes change, compare the download with the original snapshot before using it as a new dataset. Seeded training can vary across hardware and library builds.

Masked training needs the prepared panel and the four 2023 reports in `raw/`. Forecast training builds its own panel from all 64 source files. Training Forecast-3B requires the trained dense forecast checkpoint. To recheck all six checkpoints, run `make` and the five verification scripts above. Keep `panel.npz`, `forecast.npz`, the source files, checkpoints and recorded training metadata. Inference only needs the executable and the selected weights.

## Test a weight edit

[Apply a saved patch](../docs/WEIGHT_EDITS.md#try-an-edit) to an original checkpoint with NumPy, or repeat the study using the FDIC snapshot. The study compares original and edited checkpoints on the same banks.
