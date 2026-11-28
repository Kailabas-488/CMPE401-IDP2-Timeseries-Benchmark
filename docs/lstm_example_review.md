# Review of the official LSTM weather-forecasting example

These points come from reading the example's code (keras-io commit `09fead8`). Items
marked **[tested]** are confirmed by `tests/test_jena.py`. Items marked **[verify]** still
need to be confirmed on the real data in notebook 02. Every item is a *candidate* for
the README's observations; keep only what you have confirmed.

| # | Observation | Status | Why it matters | How this repo handles it |
|---|---|---|---|---|
| 1 | **No test set.** The validation set is used for early stopping and checkpoint selection, and its loss is the only number reported. | by reading | The reported loss is optimistically biased: the same data picks the model and scores it. | `holdout` protocol: train / val / test; test is reported once. |
| 2 | **The best checkpoint is saved but never loaded.** `EarlyStopping` has no `restore_best_weights`, so predictions come from the final epoch. | by reading | If validation loss rises in the last epochs, the plotted model is not the best one. | Holdout config sets `restore_best_weights: true`. `metrics.json` records which weights were evaluated. |
| 3 | **Horizon is 13 h, not 12 h.** The label is `past + future = 792` rows after the window *start*. The last input row is at +714, so the label is 78 rows = 13 h after the last observation. | tested | Label and description disagree. The plotting code also puts the prediction at 12 steps. | Documented. `label_lead_hours` is saved with every run. |
| 4 | **Training labels spill into the validation period.** The last training windows take labels from up to 78 rows (13 h) after `train_split`. | tested | Small (78 rows of 420k), but it is leakage across the boundary. | The holdout protocol keeps inputs *and* labels inside each split. |
| 5 | **The text says "normalize to [0, 1]"**, but the code applies z-score standardization (mean 0, std 1). | by reading | Documentation error. | Documented. |
| 6 | **Training windows are not shuffled** (`timeseries_dataset_from_array` defaults to `shuffle=False`), so each epoch sees batches in chronological order. | by reading | Consecutive batches are highly correlated, which can slow or bias SGD. | `data.shuffle_train` option (candidate improvement). |
| 7 | **Wind-speed sentinel values.** 18 rows have `wv = -9999`, all on 13 Jul 2015, 09:10–12:00 (rows 343,578–343,595). (`max. wv`, which is not a model input, has 20.) | **checked once on the real data; confirm in notebook 02** | They lie after `train_split` (row 300,693), so the normalization statistics, which come from training rows only, are **not** affected. They only enter validation inputs: 730 of 118,352 windows (0.6 %). In a 2-epoch check, setting them to 0 moved validation RMSE by about 0.001 °C. A large raw outlier with almost no effect on the result: worth one sentence in the README, too small for a Task 2 modification. | `data_quality_report()` and a before/after table in notebook 02; `data.clean_wind` option. |
| 8 | **No reference point.** The loss is reported only as normalized MSE, with no comparison to a naive forecast. | by reading | Without one, a val loss of about 0.1 is uninterpretable. | Persistence and 24-hour naive baselines, and RMSE / MAE in °C. |
| 9 | **Single run, no seed.** Results vary run to run. | by reading | Differences between configurations can be pure noise. | Seeded runs, mean ± std over 3 seeds. |

Items 1, 2, 4, 8 and 9 are *evaluation* fixes. They make the comparison fair, and they
apply equally to the baseline and to every modification. Item 6 changes what the model learns from, so it can count as a Task 2 modification.
Item 7 turned out too small to be one (see above).
