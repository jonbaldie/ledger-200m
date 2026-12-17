# Ledger-3B

Ledger-3B is a mixture of 15 autoencoders for complete bank-years. It compresses 128 amounts to 64 numbers, then reconstructs the 128 amounts. Use the [inference commands](USAGE.md#compress-a-complete-year) with `model3b.bin`. No bank identifier, expert ID, or per-bank statistics accompany the code.

## What changed

Each encoder and decoder pair has the [original dense architecture](MODEL.md#architecture). Each bank-year uses one pair. The 15 pairs contain exactly 3,000,000,000 trainable weights. Encoding uses 100,000,000 of them. Decoding uses another 100,000,000. The fixed normalization statistics, principal directions and 14 routing thresholds are separate.

The router uses the first principal component of the standardized amounts. This score correlates with the natural logarithm of December assets at 0.976 on the training rows. Sorting the training scores and splitting at the midpoints between adjacent groups gives each expert 4,372 or 4,373 examples.

The encoder counts thresholds less than or equal to the first score, rounded to float32. It uses that expert and confines the first code value to the same interval. The lower bound is inclusive. The upper bound is the largest float32 below the next threshold. The decoder repeats the threshold count on the first code value. This keeps the route in the 64 numbers. Rounding a saved code to fewer digits or editing its first value can switch experts. Hard routing can introduce discontinuities near a threshold.

A shared encoder with 29 decoder experts would also satisfy the active weight budget. Separate pairs let all eight matrices per expert adapt and give each expert more training rows. The cost is that codes belong to a specific model version.

## Training and storage

The [original panel and certificate split](MODEL.md#data-provenance) are unchanged. Each expert starts with the [existing Ledger-200M weights](../checksums/model.sha256). Its own optimizer then updates all layers on its assigned training rows. The gate is fixed, so each group can train independently. Only one expert needs optimizer state at a time.

The training run uses MLX, bias-corrected Adam and shuffled batches of up to 512. Expert indices start at zero. Each random seed is 713 plus the index. All experts use three passes at learning rates 0.000015, 0.000010 and 0.000005. The final checkpoint uses the third pass for every expert. [Training history](../research/records/training3b.json) includes counts, validation scores and hashes.

Run `.venv/bin/python research/train3b.py` from the repository after preparing the panel and the dense checkpoint. Allow 24 GB of additional disk space for a first run. Completed experts live in `.moe-cache/` while training. The trainer checks the configuration and expert hashes on restart. An incomplete expert restarts from Ledger-200M. Use one trainer per checkout. Move the cache before starting a different run. If the cache contains expert files but lacks its configuration, the trainer stops. The recorded checkpoint predates stricter restart checks and the inclusion of `research/prepare.py` in the source hashes.

The file starts with `LEDGER03`, followed by the same 16,896 float32 statistics as Ledger-200M, the 14 ascending float32 thresholds and 15 consecutive expert bodies. All floats are little-endian. Each body contains the eight weight matrices in the original order. The file contains 12,000,067,648 bytes.

The pure C11 executable seeks to the selected expert and holds its 800 MB of weights. Changing experts requires a new read. The active weight count excludes disk reads. Rows that alternate between experts can take longer to process. Run the checksum command before use. The loader checks the header and length on opening and validates each expert as it loads.

## Evaluation

Validation mean squared error fell from 0.00089731 at initialization to 0.00088841 after training. Twelve of the 15 groups improved. All groups contributed their third pass, including the three whose validation scores got worse.

The [verification script](../research/verify3b.py) compares the C executable's results on the same 432 banks from 2025. Each bank contributes the average squared error across all 128 standardized amounts. Lower is better. The comparison with Ledger-200M combines the effects of specialization and three extra training passes. It cannot isolate the value of the larger parameter count.

For a separate check of specialization, the script keeps the fitted thresholds and constrains the first code value as usual, then uses expert `(i + 7) % 15` for group `i` in both directions. Both sides of this comparison use MLX. The intervals below use 5,000 paired resamples of banks. They describe variation across banks for these checkpoints and this test year. They exclude variation across training runs.

| Comparator | Comparator MSE | Ledger-3B MSE | Error reduction | 95% interval | Banks improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank-64 PCA | 0.00145769 | 0.00102936 | 29.38% | 23.69% to 35.92% | 401 |
| Ledger-200M | 0.00104027 | 0.00102936 | 1.05% | 0.38% to 1.78% | 248 |
| Shifted experts | 0.00103888 | 0.00102936 | 0.92% | 0.12% to 1.73% | 250 |

The average gain over Ledger-200M is small. Median absolute percentage error rose from 1.04% to 1.08% for quarter-end assets and from 0.96% to 0.98% for annual net income. The corresponding 95th percentiles fell from 4.78% to 4.76% and from 5.17% to 4.85%. For the [example bank](../examples/example.csv), the decoder estimated December assets at $146.807 million against a reported $141.012 million. Keep original reports for accounting.

The [evaluation record](../research/records/evaluation3b.json) shows that 2,999,987,168 float32 values changed from initialization across all 120 matrices. All 15 experts served test banks. The largest absolute differences between C and MLX were 0.00000174 or less for the 64-number codes and 0.00000430 or less for standardized reconstructions. Separate checks covered 42 decoder inputs at or next to thresholds, 42 encoder inputs near thresholds, switches between experts, malformed thresholds and truncated files.
