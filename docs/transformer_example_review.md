# Review of the official Transformer classification example

From reading the example (keras-io commit `09fead8`) and checking it on the real data. **[tested]** items
are covered by `tests/test_models.py`.

| # | Observation | Evidence |
|---|---|---|
| 1 | **The current code does not learn FordA.** Test accuracy 0.516; one class predicted for all 1,320 series. | `results/transformer/transformer_baseline/seed0/` |
| 2 | **`channels_last` pooling leaves one value per series**, its mean. Each FordA series is standardized, so that mean is 0 (about 1e-8 at most). | tested (pooled value = series mean); mean checked on the FordA training set |
| 3 | **LayerNorm over one channel outputs a constant**, so attention and the feed-forward layers cannot affect the prediction beyond an offset. | tested; on the trained model of item 1, the offset has std 2e-5 over the test set. Control: with 2 channels the attention gradient is non-zero (0.28) |
| 4 | **The published output comes from different code.** Page summary: 93,130 parameters, pooled shape (None, 500). Current code: 29,258 and (None, 1). | tested (both parameter counts); commit `a52a1c5f` (Jan 2024) changed the pooling and not the output |
| 5 | **A plain MLP on the raw series reaches the published level.** Test 0.870 ± 0.001 over 3 seeds, against 0.862 on the page. | `results/mlp/mlp_baseline/` |
| 6 | **Training set shuffled without a seed**, so the validation split differs on every run. | by reading; this repo seeds it |

## How this repo handles it

- `configs/transformer/baseline.json` keeps the example's current code. Its run is kept as evidence.
- `configs/transformer/channels_first.json` changes **only** the pooling, to reproduce the published run.
  Result: 0.860 test accuracy (published: 0.862), as predicted before the run.
- `configs/mlp/baseline.json` is the same classification head without the encoder.

## What is not claimed

- Not that attention is useless on FordA, only that this example's blocks cannot use it.
- Not that the MLP beats the Transformer: the runs differ in number of seeds, and the published run is
  a single one.

## Notes on item 3

`LayerNormalization` normalizes over the last axis. With one channel, the mean *is* the value and the
variance is 0, so the output is `gamma * 0 + beta`. In practice it is exact up to floating-point rounding.
Projecting the input to several channels before the first block would remove the problem, but it is a
different model from the example, so it is listed as future work rather than run here.
