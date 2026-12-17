# Ledger-200M reconstruction

Ledger-200M compresses a complete year of US bank reports into 64 numbers. [Try the C commands](USAGE.md#compress-a-complete-year) to reconstruct the original 128 amounts. The reconstruction is lossy.

## What the model learns

[Theta](https://arxiv.org/abs/2612.25075) trains an autoencoder on network weights. It learns a continuous code that its decoder can turn back into weights. Ledger applies the same reconstruction task to financial reports. A bank-year takes the place of a network window. The training targets are the original amounts after an invertible transform. The loss uses no labels, text, market prices, or future returns.

Bank reports have a fixed order and relatively few values. Ledger uses two dense neural networks with a linear path based on principal component analysis (PCA). It borrows Theta's objective and twofold reduction in dimension. It uses no transformer, language model, or pretrained Theta weights.

## Data provenance

The [FDIC BankFind API](https://api.fdic.gov/banks/docs) supplied 377,390 quarterly reports across 64 dates. The [FDIC catalog](https://www.fdic.gov/data.json) marks the CSV distribution for Institution Financial and Regulatory Data as unrestricted and public domain. See [the distribution record](../research/records/fdic-distribution.json) and [source checksums](../checksums/source.sha256). The source files are a snapshot retrieved on 16 December 2026. Revisions may appear in that snapshot. These are historical reports as available at download time.

A record needs four reports under the same certificate and all 32 amounts in each report. This excludes incomplete histories and biases coverage toward institutions that reported throughout the calendar year. Certificate splits can still include related banks or merger partners.

| Partition | Calendar years | SHA-256 bucket | Certificates | Bank-years |
| --- | --- | --- | ---: | ---: |
| Train | 2010 to 2023 | 0 to 7 | 6,179 | 65,586 |
| Validation | 2024 | 8 | 465 | 465 |
| Test | 2025 | 9 | 432 | 432 |

The bucket is the integer SHA-256 digest of the decimal certificate number modulo 10. All other year and bucket combinations are unused. [Panel counts](../research/records/panel.json) show exclusions by year. Normalization and PCA use training records alone.

## Architecture

Each input slot has a scale equal to one tenth of the median absolute training amount, with a floor of 10 in thousands of dollars. The encoder applies the inverse hyperbolic sine to the scaled amounts, then standardizes each slot using its training mean and standard deviation. This handles negative income and reduces the influence of bank size. Let `c` be the 128 principal component scores, ordered by decreasing training variance. Let `s` be their standard deviations with a floor of 0.001.

```text
E widths    128  5000  9904  5000   64
D widths     64  5000  9904  5000  128

z = c[:64] + 0.01 * E(c / s)
d = concatenate(z, zeros(64)) + 0.05 * D(z / s[:64])
```

Both networks use SiLU after each of their first three matrices. The final projection in each is linear. The two small multipliers keep the initial corrections close to the PCA solution. The decoder reverses the principal component rotation, standardization and amount transform. The only information that crosses from encoder to decoder is the 64-number code.

Each network has 5,000 × (128 + 2 × 9,904 + 64) = 100,000,000 trainable weights and zero biases. Every example uses both networks. Fixed statistics and principal directions are separate. PCA alone sets both learned corrections to zero.

## Training

MLX trains all eight matrices with Adam on shuffled batches of up to 512 bank-years. The seed is 713. Each weight starts as a zero-mean normal draw with variance equal to the reciprocal of its input width. The learning rate starts at 0.00012 and halves each epoch. The optimizer minimizes 1,000 times the mean squared error across the 128 scores. Reports omit the multiplier. The orthogonal rotation preserves squared error in standardized coordinates up to rounding.

[Training history](../research/records/training.json) records online batch loss and validation loss after each epoch. The checkpoint with the lowest validation loss wins. The test set has no role in selection.

## Checkpoint format

The file begins with the eight ASCII bytes `LEDGER01`. Little-endian float32 arrays follow in this order.

| Array | Shape |
| --- | --- |
| Scale, mean, standard deviation | 128 each |
| Principal directions, one per row | 128 × 128 |
| Principal component standard deviations | 128 |
| Encoder then decoder weights, in forward order | output width × input width per matrix |

The model file has 800,067,592 bytes. The C implementation uses double precision for intermediate calculations. Code vectors belong to this checkpoint. Retraining can change the basis and neural weights.

## Test results

The C executable encoded and decoded all 432 bank-years from the 2025 test set. The table measures mean squared error across 55,296 standardized values. Lower is better.

| Method | Values in the code | Test error |
| --- | ---: | ---: |
| Training mean | 0 | 1.269929 |
| PCA | 64 | 0.001458 |
| Ledger 200M | 64 | 0.001040 |

The neural corrections reduced error by 28.6% compared with PCA and improved 397 of 432 bank-years. A paired bootstrap over banks gave a 95% interval of 23.0% to 34.9% for the reduction. The 5,000 resamples describe uncertainty across these banks for one trained checkpoint. They do not measure training-seed variation or performance in other years.

| Reconstructed amount | Observations | Median absolute percentage error | 95th percentile |
| --- | ---: | ---: | ---: |
| Quarter-end assets | 1,728 | 1.04% | 4.78% |
| Annual net income | 432 | 0.96% | 5.17% |

Each percentage uses the absolute reported amount as denominator. All annual net income values in this test were nonzero. The [evaluation file](../research/records/evaluation.json) also reports each field's absolute error as a share of assets. That measure uses a different denominator for income.

In the example, December assets were $141.012 million. The reconstruction gave $147.062 million. Annual net income was $473,000. The reconstruction gave about $474,290. Errors of this size make the code unsuitable as a replacement for original accounts.

[Verification](../research/verify.py) checks the checkpoint digest, matrix counts, and changes from initialization. It runs both C commands and compares their outputs with the MLX forward pass. Maximum absolute differences were 0.00000229 for codes and 0.00000401 for standardized reconstructions. All eight matrices changed. A separate check compares the combined command with the two separate commands on three banks. Invalid input and truncated weights must fail.
