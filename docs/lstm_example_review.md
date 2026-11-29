# Review of the official LSTM weather-forecasting example

From reading the example (keras-io commit `09fead8`) and checking it on the real data. **Confirmed** items have
evidence below; **[tested]** ones are also covered by `tests/test_jena.py`.

| # | Observation | Status and evidence | Why it matters | How this repository handles it |
|---|---|---|---|---|
| 1 | **No test set.** The validation set is used for early stopping and checkpoints, and its loss is the only number reported. | Confirmed by reading. | The reported loss is optimistically biased. | `holdout` protocol with a separate test period. |
| 2 | **The best checkpoint is saved but never loaded.** `EarlyStopping` does not restore weights, so the last epoch is evaluated. | Confirmed by reading; measured in notebook 02: last epoch 0.1412, best epoch 0.1376. | The evaluated model need not be the best one. | The holdout config restores the best weights; `metrics.json` records which were evaluated. |
| 3 | **The horizon is 13 h, not 12 h.** The label is 78 rows after the last input row. | Confirmed [tested]; notebook 02 prints 78 rows = 13.0 h. | Description and plot disagree with the label. | Documented; `label_lead_hours` is saved with every run. |
| 4 | **Training labels extend into the validation period.** | Confirmed [tested]; on the real data 78 of 299,979 training windows have their label at or after the split row. | Small leakage across the boundary. | The holdout protocol keeps inputs and labels inside each split. |
| 5 | **The text says "normalize to [0, 1]"**, the code standardizes (mean 0, std 1). | Confirmed by reading. | Documentation error. | Documented. |
| 6 | **Training windows are not shuffled**, so batches follow the calendar. | Confirmed by reading; effect measured in notebook 03: shuffling lowers validation RMSE by 12.5 % (3 seeds). | Correlated batches. The *reason* for the gain was not isolated. | `data.shuffle_train`. |
| 7 | **Wind-speed sentinel values.** 18 rows have `wv = -9999` (13 Jul 2015 09:10–12:00, rows 343,578–343,595); `max. wv`, not an input, has 20. | Confirmed in notebook 02. They are after the training rows, so normalization is unaffected; they reach 732 of 118,352 validation windows (0.6 %). Setting them to 0 changes validation RMSE from 3.2443 to 3.2412 °C. | A large raw outlier with almost no effect. In the holdout split they are in the validation period only. | `data_quality_report()`, `data.clean_wind` option (not used). |
| 8 | **No reference point.** Only a normalized MSE is reported. | Confirmed: "same time yesterday" has MSE 0.1534, the example's LSTM 0.1412 (seed 0). | A loss of 0.14 is hard to interpret without one. | Persistence and daily naive baselines, errors in °C. |
| 9 | **Single run, no seed.** | Confirmed: baseline seeds 0, 1 and 2 were best at epochs 2, 2 and 10 (holdout protocol). | Differences can be noise. | Seeds 0, 1 and 2, mean ± std. |
| 10 | **The published loss depended on one epoch.** In the page's log epochs 3–6 do not improve; with patience 5, a non-improving epoch 7 would have ended training. It improved, and the loss continued to 0.1267 at epoch 10. | Confirmed by reading the page's output; seed 0 here stopped at epoch 7 with 0.1412. | One run is a weak reference. | Several seeds. |

Items 1, 2, 4, 8 and 9 are evaluation fixes: they apply equally to the baseline and to every modification.
Item 6 changes what the model sees during training, so it counts as a Task 2 modification. Item 7 is too
small to be one.

Corrections to earlier versions of this file: the number of affected validation windows is 732 (not 730), and the
effect of replacing the −9999 values is 0.003 °C (not 0.001 °C, which came from a 2-epoch check).
