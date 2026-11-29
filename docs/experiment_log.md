# Experiment log

Every training run, in the order it finished, with its hardware and main result. Generated from the
`metrics.json` and `env.json` files under `results/`. Times are UTC; the local date was 28 November 2026 (MST)
for all runs.

| Finished (UTC) | Task | Experiment | Seed | Hardware | Code | Epochs run / best | s / epoch | Key result |
|---|---|---|---|---|---|---|---|---|
| 2026-11-28 23:43 | lstm | `lstm_baseline_original` | 0 | Colab CPU | `b56fb27` | 7 / 2 | 125.77 | val RMSE 3.244 °C |
| 2026-11-29 00:23 | transformer | `transformer_baseline` | 0 | Colab T4 | `b56fb27` | 17 / 7 | 16.52 | test accuracy 0.516 |
| 2026-11-29 00:35 | mlp | `mlp_baseline` | 0 | laptop CPU | `55810df` | 150 / 148 | 0.06 | test accuracy 0.870 |
| 2026-11-29 00:35 | mlp | `mlp_baseline` | 1 | laptop CPU | `55810df` | 150 / 143 | 0.06 | test accuracy 0.870 |
| 2026-11-29 00:35 | mlp | `mlp_baseline` | 2 | laptop CPU | `55810df` | 150 / 150 | 0.06 | test accuracy 0.869 |
| 2026-11-29 00:43 | lstm | `baseline` | 0 | Colab CPU | `b56fb27` | 7 / 2 | 100.96 | val RMSE 3.287 °C, test 3.129 °C |
| 2026-11-29 00:55 | lstm | `baseline` | 1 | Colab CPU | `b56fb27` | 7 / 2 | 97.55 | val RMSE 3.237 °C, test 3.097 °C |
| 2026-11-29 01:13 | lstm | `baseline` | 2 | Colab CPU | `b56fb27` | 10 / 10 | 101.23 | val RMSE 3.229 °C, test 3.080 °C |
| 2026-11-29 01:24 | lstm | `past_2days` | 0 | Colab CPU | `b56fb27` | 10 / 10 | 65.40 | val RMSE 3.073 °C, test 2.937 °C |
| 2026-11-29 01:36 | lstm | `past_2days` | 1 | Colab CPU | `b56fb27` | 10 / 8 | 65.02 | val RMSE 3.063 °C, test 2.920 °C |
| 2026-11-29 01:46 | lstm | `past_2days` | 2 | Colab CPU | `b56fb27` | 10 / 9 | 61.85 | val RMSE 3.117 °C, test 2.983 °C |
| 2026-11-29 02:01 | lstm | `shuffle_train` | 0 | Colab CPU | `b56fb27` | 7 / 2 | 115.60 | val RMSE 2.820 °C, test 2.539 °C |
| 2026-11-29 02:12 | lstm | `shuffle_train` | 1 | Colab CPU | `b56fb27` | 6 / 1 | 101.57 | val RMSE 2.848 °C, test 2.583 °C |
| 2026-11-29 02:23 | lstm | `shuffle_train` | 2 | Colab CPU | `b56fb27` | 6 / 1 | 110.74 | val RMSE 2.865 °C, test 2.575 °C |
| 2026-11-29 02:40 | lstm | `lr_3e-4` | 0 | Colab CPU | `b56fb27` | 10 / 10 | 93.78 | val RMSE 2.916 °C, test 2.685 °C |
| 2026-11-29 02:56 | lstm | `lr_3e-4` | 1 | Colab CPU | `b56fb27` | 10 / 10 | 93.61 | val RMSE 2.903 °C, test 2.685 °C |
| 2026-11-29 03:13 | lstm | `lr_3e-4` | 2 | Colab CPU | `b56fb27` | 10 / 8 | 99.69 | val RMSE 2.923 °C, test 2.701 °C |
| 2026-11-29 03:33 | lstm | `hidden_64` | 0 | Colab CPU | `b56fb27` | 6 / 1 | 191.75 | val RMSE 3.446 °C, test 3.323 °C |
| 2026-11-29 04:05 | lstm | `hidden_64` | 1 | Colab CPU | `b56fb27` | 10 / 10 | 189.79 | val RMSE 3.189 °C, test 2.978 °C |
| 2026-11-29 04:28 | lstm | `hidden_64` | 2 | Colab CPU | `b56fb27` | 7 / 2 | 189.07 | val RMSE 3.373 °C, test 3.261 °C |
| 2026-11-29 05:24 | transformer | `transformer_channels_first` | 0 | Colab T4 | `55810df` | 141 / 131 | 14.85 | test accuracy 0.860 |

## Surprises and decisions

- **Transformer, current code: test accuracy 0.516.** One class for all test series. Traced to pooling and
  LayerNorm on one channel; see [transformer_example_review.md](transformer_example_review.md).
- **`channels_first` gave 0.860**, as predicted before the run (about 0.86).
- **LSTM baseline stopped after 7 epochs** (best: epoch 2). The baseline seed 2 was best at epoch 10, so this
  depends on the seed.
- **`stacked_2x32` was replaced before any sweep run** by `lr_3e-4`, because notebook 02's validation loss was best at
  epoch 2, which did not point to a model that is too small. `hidden_64` was kept as a control.
- **`past_2days` contradicted its hypothesis** (about the same): its validation RMSE was 5.1 % lower.
- **The MLP reference was trained after the 0.516 result**, to see what the published accuracy depends on.
