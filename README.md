# Time-Series Modelling Benchmark: Transformer Classification and LSTM Forecasting

> CMPE 401 Instructor-defined Project 2
> Name: Yi-An Su

This project reproduces two official Keras time-series examples, investigates where they do and do not
behave as published, and improves one of them in a small controlled benchmark.

| | Task | Dataset | Model | Official example |
|---|---|---|---|---|
| **A** | Classification | FordA (engine sensor) | Transformer encoder | [keras.io](https://keras.io/examples/timeseries/timeseries_classification_transformer/) |
| **B** | Forecasting | Jena Climate (weather) | LSTM | [keras.io](https://keras.io/examples/timeseries/timeseries_weather_forecasting/) |

## Key findings

1. **The LSTM was improved by 17 % on the test set with one change.** Shuffling the training
   windows lowers test RMSE from 3.102 ± 0.025 °C to **2.566 ± 0.024 °C** (3 seeds). A lower learning
   rate and a shorter input also help. Doubling the hidden size does not.
2. **The baseline LSTM is only slightly better than a trivial forecast.** Predicting "same temperature as
   24 hours before the target" gives 3.26 °C, so the baseline is 5 % better on test; the shuffled model is
   21 % better. The official example has no such reference point.
3. **The published Transformer example cannot learn FordA as written.** The code on the page scores 0.516
   test accuracy and assigns every series to one class. The 0.862 on the page was produced by an earlier
   version. Restoring that version's pooling gives 0.860. The cause is identified and covered by tests.
4. **The published accuracy is not evidence that attention helps.** An MLP without attention reaches
   0.870 ± 0.001. On one-channel input, the example's encoder blocks can only add a constant.

## Where each requirement is answered

| Requirement | Where |
|---|---|
| Classification vs. forecasting | [Section 3](#3-classification-vs-forecasting) |
| Transformer vs. LSTM | [Section 5](#5-models) |
| Dataset, input, output, training, metrics | Sections [3](#3-classification-vs-forecasting), [4](#4-datasets), [5](#5-models) |
| **Task 1**: run, train and record observations for both baselines | [Section 6](#6-task-1-baseline-reproduction) |
| **Task 2**: at least three modifications to one model | [Section 7](#7-task-2-lstm-improvements) |
| **Task 3**: benchmark-style summary | [Section 8](#8-task-3-benchmark-summary) |
| **Task 4**: questions | [Section 9](#9-task-4-questions) |
| Reproducing the results, trained models | Sections [2](#2-quick-start), [10](#10-reproducibility) |

---

## 1. Repository structure

```
├── notebooks/
│   ├── 01_transformer_baseline.ipynb         # Task 1A: the Transformer example's current code
│   ├── 01b_transformer_channels_first.ipynb  # Task 1A: the version behind the published numbers
│   ├── 02_lstm_baseline.ipynb                # Task 1B: the LSTM example, with data and error checks
│   └── 03_lstm_experiments.ipynb             # Tasks 2-3: controlled improvement study
├── src/tsbench/       # shared code used by every notebook
│   ├── forda.py, jena.py   # data loading, windows, split protocols, naive baselines
│   ├── models.py           # Transformer, MLP reference, configurable LSTM
│   ├── experiment.py       # one run = one (config, seed) → one results folder
│   └── results.py, plots.py, session.py, utils.py
├── configs/           # every experiment is a JSON file, or overrides of one
├── scripts/run.py     # command-line runner (same code as the notebooks)
├── tests/             # 33 tests: data pipeline, models, end-to-end runs, Colab sync
├── results/           # metrics, histories, trained models and figures of every run
└── docs/              # code reviews of both examples, experiment log, Colab workflow
```

The notebooks share one package, so every experiment runs the same data, training and evaluation code and
two runs differ only in the setting being tested.

## 2. Quick start

**VS Code with a Colab server.** Open a notebook, choose *Select Kernel → Colab → New Colab Server* (T4 GPU
for 01 and 01b, CPU for 02 and 03) and *Run All*. The server clones this repository and pushes each
finished run back. Setup: [docs/colab_workflow.md](docs/colab_workflow.md).

**Local** (Python 3.11+)
```bash
pip install -r requirements.txt
pytest                                   # about 30 s, no downloads
python scripts/run.py lstm configs/lstm/baseline_original.json --seeds 0
python scripts/run.py lstm configs/lstm/baseline_holdout.json --seeds 0 1 2 --name shuffle_train --set data.shuffle_train=true
python scripts/run.py transformer configs/transformer/baseline.json --seeds 0
python scripts/run.py transformer configs/transformer/channels_first.json --seeds 0
python scripts/run.py mlp configs/mlp/baseline.json --seeds 0 1 2
```
Finished runs are skipped. Pass `--output some_folder` to rerun without touching `results/`.

**Trained models.** Each run folder `results/<task>/<experiment>/seed<k>/` contains the evaluated model as
`model.keras`; load it with `keras.models.load_model(path)`.

## 3. Classification vs. forecasting

| | Classification (FordA) | Forecasting (Jena) |
|---|---|---|
| Question | Does this whole series show the engine fault? | What will the temperature be 13 hours after the last input? |
| Input | 500 time steps × 1 sensor channel | 120 hourly steps × 7 weather variables |
| Output | probability of each of 2 classes | one real number (temperature) |
| Loss | sparse categorical cross-entropy | mean squared error |
| Metrics | accuracy, confusion matrix | MSE (normalized), RMSE and MAE in °C |
| Split | fixed train/test; 20 % of the shuffled train set for validation | by time: train on the past, evaluate on later periods |
| Trivial reference | always predict the larger class (0.516 on test) | persistence; same time yesterday |

The two tasks fail in different ways. In classification each series is a separate example, so shuffling
before splitting is safe. In forecasting, neighbouring windows overlap almost entirely and the future must
not inform the past, so the split has to be in time, normalization statistics must come from the training
period only, and no window may cross a split boundary. (Shuffling the *training* windows, as in section 7,
changes only the order in which they are seen.) Temperature is also strongly autocorrelated, so a low
error means little until it is compared with a forecast that uses no model.

## 4. Datasets

**FordA** (UCR archive): 3,601 training and 1,320 test series of engine-sensor readings, each 500 steps and 1
channel. The label says whether a specific engine fault is present ({−1, 1} mapped to {0, 1}). The classes
are roughly balanced (train 1,846 / 1,755; test 681 / 639). Every series is already standardized to mean 0
and standard deviation 1, which matters in section 6A.

**Jena Climate** (Max Planck Institute for Biogeochemistry, 2009–2016): 420,551 rows, one every 10 minutes,
14 variables. The example uses 7 of them: pressure, temperature, saturation vapour pressure, vapour-pressure
deficit, specific humidity, air density and wind speed. Values are standardized with training-period mean
and standard deviation.

![Jena temperature](results/figures/jena_temperature.png)

*Data quality (notebook 02).* Wind speed contains 18 values of −9999, all on 13 July 2015 (rows
343,578–343,595). They lie after the training period, so they do not affect normalization or training, but
they reach 732 of 118,352 validation windows (0.6 %) in the example's protocol. Replacing them with 0 changes
the validation RMSE of the trained model from 3.2443 to 3.2412 °C. A large outlier in the raw data, with almost
no effect on the result.

## 5. Models

| | A. Transformer classifier | B. LSTM forecaster |
|---|---|---|
| Structure | 4 encoder blocks → global average pooling → Dense(128) → Dropout(0.4) → softmax | LSTM(32) → Dense(1) |
| Encoder block | self-attention (4 heads, key dim 256) → LayerNorm → residual → Conv1D feed-forward (4) → LayerNorm → residual | – |
| Parameters | 29,258 (current code) / 93,130 (version behind the published output) | 5,153 |
| Optimizer | Adam, 1e-4 | Adam, 1e-3 |
| Batch size | 64 | 256 |
| Epochs | up to 150, early stopping (patience 10), best weights restored | up to 10, early stopping (patience 5), final weights |

```mermaid
flowchart LR
  subgraph T["A. Transformer: every step sees every other step at once"]
    X1["series (500 × 1)"] --> AT["self-attention + feed-forward, × 4"] --> GAP["average pooling"] --> D1["Dense + softmax"] --> Y1["fault / no fault"]
  end
  subgraph R["B. LSTM: reads the sequence one step at a time"]
    X2["window (120 × 7)"] --> S["LSTM cell, 120 steps, state carried forward"] --> D2["Dense(1)"] --> Y2["temperature, 13 h ahead"]
  end
```

**How they process a sequence.** An LSTM reads the sequence in order. At each step, three gates decide what to
forget from the cell state, what to write to it and what to output, so its final hidden state is a learned
summary of the past. Order is built in, and information from early steps has to survive every update in between.
A Transformer computes all steps in parallel. Each step's new value is a weighted average of all steps, with
weights derived from how well queries and keys match. It can link distant steps directly, but attention
alone does not know the order of the steps: that has to come from positional information, which this
example does not add. Its cost grows with the square of the sequence length.

## 6. Task 1: baseline reproduction

### A. Transformer (FordA)

| | Keras page (logged output) | Current code | `channels_first` | MLP, no attention (3 seeds) |
|---|---|---|---|---|
| Source | – | notebook 01 | notebook 01b | `configs/mlp/baseline.json` |
| Parameters | 93,130 | 29,258 | 93,130 | 64,386 |
| Train accuracy | 0.946 | 0.514 | 0.947 | 0.939 ± 0.004 |
| Validation accuracy | 0.846 | 0.508 | 0.845 | 0.870 ± 0.013 |
| **Test accuracy** | **0.862** | **0.516** | **0.860** | **0.870 ± 0.001** |
| Epochs run / best epoch | 150 / – | 17 / 7 | 141 / 131 | 150 / 148, 143, 150 |
| Time per epoch | 6 s (GPU) | 16.5 s (T4) | 14.8 s (T4) | 0.06 s (laptop CPU) |

Transformer runs use seed 0. The page's train and validation values are from its last epoch; those of this
repository are from the best-validation epoch. Times come from different hardware. The page's test accuracy is the last value
of its evaluation progress bar (0.8617); the list that `evaluate` returns just below it reads 0.8432, so the page's
output is not consistent with itself either.

| Current code: no learning | `channels_first`: learns |
|---|---|
| ![current code](results/figures/transformer_baseline_accuracy.png) | ![channels_first](results/figures/transformer_channels_first_accuracy.png) |

**Observation 1: the current code does not learn.** The loss never left 0.693 (ln 2, the loss of a coin flip)
and early stopping ended training after 17 epochs. All 1,320 test series were assigned to class 0, so
the accuracy of 0.516 is the share of that class (681 / 1,320). Two properties of the code remove the signal:

1. *Pooling.* `GlobalAveragePooling1D(data_format="channels_last")` averages over the 500 time steps and leaves
   one number per series: its mean. FordA series are standardized one by one, so that mean is 0 for every series
   (about 1e-8 at most), and the classifier head receives no information.
2. *LayerNorm on one channel.* `LayerNormalization` normalizes over channels. With a single channel the value
   *is* the mean, so the normalized value is 0 and the layer outputs its learned bias, whatever attention
   computed. The attention weights receive no gradient. In the trained model, encoder output minus input has a
   standard deviation of 2e-5 over the test set, against about 1 for the data.

**Observation 2: the published accuracy comes from different code.** The page's model summary shows 93,130
parameters and a pooled shape of (None, 500), but the code above it builds 29,258 parameters. Commit
[a52a1c5](https://github.com/keras-team/keras-io/commit/a52a1c5f) (January 2024) changed the pooling from
`channels_first` to `channels_last` without regenerating the output.

**Observation 3: the explanation predicted the outcome.** Before running notebook 01b, it was written down that
`channels_first` should give about 0.86, and that the encoder should still only add a constant. Both held: test
accuracy is 0.860 and the encoder adds −0.330 to every value (standard deviation 2e-5).

**Observation 4: the accuracy comes from the classifier head.** With `channels_first`, all 500 values reach the
head unchanged except for that constant, so the model is in effect an MLP on the raw series. Training that MLP
directly, with the same head and settings, gives 0.870 ± 0.001. This does *not* show that attention cannot
help on FordA: a Transformer that first projects the input to several channels was not tested, since Task 2
modifies the LSTM.

Details: [docs/transformer_example_review.md](docs/transformer_example_review.md). Claims 1 and 2 are checked
in [tests/test_models.py](tests/test_models.py).

### B. LSTM (Jena)

Exact settings of the example: chronological 71.5 / 28.5 % train / validation, no test set, seed 0 (notebook 02).

| Validation set | MSE (normalized) | RMSE (°C) | MAE (°C) |
|---|---|---|---|
| Keras page, last epoch | 0.1267 | 3.07 (converted) | – |
| LSTM baseline, final weights (epoch 7) | 0.1412 | 3.24 | 2.54 |
| Naive: same time yesterday | 0.1534 | 3.38 | 2.59 |
| Naive: persistence (last value) | 0.4302 | 5.66 | 4.39 |

![LSTM loss](results/figures/lstm_baseline_loss.png)

**Observation 1: the model trains, with a small margin.** Validation RMSE is 3.24 °C,
4.1 % below "same time yesterday" and 43 % below persistence. Without the first comparison, a validation loss of 0.14
would look much better than it is.

**Observation 2: early stopping decides the published number.** Our validation loss was best at epoch 2
(0.1376) and, with patience 5, training stopped at epoch 7. In the log on the Keras page the loss also
failed to improve for four epochs in a row (3–6), then improved at epoch 7 and continued to 0.1267 at epoch
10. Had epoch 7 not improved, training would have stopped there with a loss of at least 0.1423. A single run of this example
is therefore not a reliable reference, which is why section 8 uses several seeds.

**Observation 3: the final weights are not the best ones.** The example saves its best checkpoint but evaluates the
last epoch (0.1412 against 0.1376 at its best).

**Observation 4: the example's description and code differ.** The label is 13 hours after the last input, not
12; training labels extend up to 78 rows into the validation period; the text says "normalize to [0, 1]" but the
code standardizes. Each item, with its evidence, is in [docs/lstm_example_review.md](docs/lstm_example_review.md).

![LSTM forecasts](results/figures/lstm_baseline_forecasts.png)

The three windows above are consecutive (10 minutes apart), so they illustrate the output and are not a
sample of typical errors.

## 7. Task 2: LSTM improvements

**Protocol.** All experiments use the *holdout* protocol (`configs/lstm/baseline_holdout.json`): a chronological
71.5 / 14.25 / 14.25 % train / validation / test split. Training ends on 17 Sep 2014, validation runs to 8 Nov 2015,
and the test period is 8 Nov 2015 – 31 Dec 2016. No window or label crosses a split boundary and the
best-validation weights are evaluated. Each modification changes **one** setting relative to `baseline` and
runs with seeds 0, 1 and 2. Choices are made on validation; test is reported for information.

The modifications include three of the types suggested in the assignment (input length, learning rate, hidden
size) plus training order. The hypotheses were committed (`08cdd5a`) before any of the runs and have not been
edited. `hidden_64` is a control: if it had clearly won, the idea behind the others would have been wrong.

| # | Modification | Setting changed | Hypothesis (validation RMSE against the baseline) | Outcome |
|---|---|---|---|---|
| 1 | `past_2days` | input 5 → 2 days (`data.past` 720 → 288) | About the same, at a lower time per epoch | **Wrong**: better |
| 2 | `shuffle_train` | training windows in random order | Lower: less correlated batches | Supported |
| 3 | `lr_3e-4` | learning rate 1e-3 → 3e-4 | Lower, with a later best epoch | Supported |
| 4 | `hidden_64` (control) | LSTM units 32 → 64 | No better | Supported |

**Why these.** In notebook 02 the validation loss was best at epoch 2 while the training loss kept falling. That
pointed to optimization or overfitting rather than to a model that is too small.

## 8. Task 3: benchmark summary

Mean ± standard deviation over 3 seeds. Percentages are relative to `baseline` (negative = better). 15 runs,
3.8 hours of CPU training in total, all from the same code (`b56fb27`).

| Experiment | Val RMSE (°C) | Δ val | Test RMSE (°C) | Δ test | Test MAE (°C) | Params | s / epoch | Best epoch (3 seeds) |
|---|---|---|---|---|---|---|---|---|
| `baseline` | 3.251 ± 0.031 | – | 3.102 ± 0.025 | – | 2.431 ± 0.024 | 5,153 | 100 | 2, 2, 10 |
| `past_2days` | 3.084 ± 0.029 | −5.1 % | 2.947 ± 0.033 | −5.0 % | 2.311 ± 0.034 | 5,153 | 64 | 10, 8, 9 |
| `shuffle_train` | 2.844 ± 0.023 | −12.5 % | 2.566 ± 0.024 | −17.3 % | 2.021 ± 0.021 | 5,153 | 109 | 2, 1, 1 |
| `lr_3e-4` | 2.914 ± 0.010 | −10.4 % | 2.691 ± 0.009 | −13.3 % | 2.118 ± 0.007 | 5,153 | 96 | 10, 10, 8 |
| `hidden_64` | 3.336 ± 0.132 | +2.6 % | 3.187 ± 0.184 | +2.7 % | 2.502 ± 0.131 | 18,497 | 190 | 1, 10, 2 |
| *Naive: same time yesterday* | *3.503* | | *3.261* | | | | | |
| *Naive: persistence* | *5.915* | | *5.407* | | | | | |

![Benchmark](results/figures/lstm_benchmark_val_rmse.png)

- **`shuffle_train` is best (−12.5 % validation, −17.3 % test).** It costs no parameters and about 9 % more
  time per epoch. A plausible reason: consecutive windows start 10 minutes apart and share almost all of their
  input, so the windows of an unshuffled batch (256) start within about 43 hours of each other and the model is
  trained on one season after another. This was not tested separately. Its best epoch is already 1 or 2.
- **`lr_3e-4` (−10.4 % / −13.3 %).** Best epochs are 10, 10 and 8, so two of three seeds were still improving when
  training ended. Its error is an upper bound, and the 0.07 °C difference from `shuffle_train` is not a ranking.
- **`past_2days` (−5.1 % / −5.0 %) contradicts its hypothesis.** The validation error fell by 0.17 °C, several
  times the seed spread, at 36 % less time per epoch. Its validation set has 0.7 % more windows (59,569 against
  59,137), too few to explain the difference; the improvement on the test set is the same.
- **`hidden_64` (+2.6 % / +2.7 %) does not help** and costs 3.6 times the parameters and 1.9 times the time. Its seeds disagree widely
  (validation RMSE 3.45, 3.19, 3.37), so it is not clearly worse either. Judged on seed 0 alone it would have
  looked 6 % worse than the baseline mean; over three seeds the gap is within the spread of its seeds.
- **The baseline varies too:** seeds 0 and 1 were best at epoch 2, seed 2 at epoch 10.

Validation and test rank the four changed models in the same order. Test errors are lower throughout because that
period is easier (the naive forecast improves there as well).

## 9. Task 4: questions

**Which model did you find easier to understand, and why?**

The LSTM. Its idea can be followed one step at a time: it reads the window hour by hour, the gates decide what to
keep, and the last hidden state goes to a single Dense layer. The whole model is one layer with 5,153 parameters.
The task is easy to check by hand too, because the error is in °C and can be compared with a forecast such as
"same time yesterday".

The Transformer has more interacting parts: queries, keys and values, several heads, residual connections,
normalization and pooling. Reading the code was not enough to understand it. The model ran without any error, yet
it could not learn, and the reason became clear only after tracing the tensor shapes: with one channel, LayerNorm
cancels everything the encoder blocks compute, and the pooling averages away the raw series that the residual
connections carry. Each part looked reasonable by itself. The problem
was in how they fit together with this dataset. That taught me that a running example and a published accuracy
are not proof that the architecture is doing what it claims.

**What improvement did you try, and what did you learn from it?**

I made four changes to the LSTM, one at a time, each with a hypothesis written first: shuffling the training
windows, a lower learning rate, a shorter input, and twice the hidden size as a control. The three non-control
changes all reduced the error. Shuffling helped most, lowering test RMSE by 17 %.

- *How data is presented mattered more than model size.* Shuffling changed no parameter and helped the most;
  doubling the hidden size cost 1.9 times the training time and did not help.
- *A hypothesis can be wrong, and that is a result.* I expected two days of input to be about as good as five. It
  was better by more than the seed noise, so most of what predicts the temperature 13 hours ahead seems to be
  available from recent days, or the long window makes training harder. The runs do not tell those apart.
- *One run proves little.* A single seed suggested conclusions that three seeds did not support, both for the
  baseline (best epoch) and for `hidden_64` (apparent 6 % loss).
- *A benchmark needs a naive reference.* The baseline is only 5 % better than copying yesterday's value; the
  shuffled model is 21 % better. The official example reports only a loss, which hides this.

## 10. Reproducibility

- Each run folder stores its `config.json` (with seed), `env.json` (versions, hardware, code commit),
  `history.csv`, `metrics.json` and trained `model.keras`. Tables in this README are taken from those files.
- `keras.utils.set_random_seed` is used for every run. GPU kernels are not bit-exact, so the LSTM and MLP are
  reported as mean ± std over 3 seeds.
- `tests/test_jena.py` checks that the data pipeline yields the same windows as the original example and that no
  holdout window crosses a boundary. `tests/test_models.py` checks parameter counts and the LayerNorm and pooling
  behaviour described in section 6A. `pytest` runs all 33 tests without a network connection.
- A record of every run is in [docs/experiment_log.md](docs/experiment_log.md).

| Runs | Hardware | Python | TensorFlow / Keras | NumPy | Code commit |
|---|---|---|---|---|---|
| LSTM baseline and sweep (02, 03) | Colab CPU | 3.13.18 | 2.21.0 / 3.13.2 | 2.4.6 | `b56fb27` |
| Transformer, current code (01) | Colab T4 | 3.13.16 | 2.21.0 / 3.13.2 | 2.4.6 | `b56fb27` |
| Transformer, `channels_first` (01b) | Colab T4 | 3.13.16 | 2.21.0 / 3.13.2 | 2.4.6 | `55810df` |
| MLP reference | laptop CPU | 3.12.8 | 2.21.0 / 3.13.2 | 2.5.5 | `55810df` |

## 11. Limitations and future work

- **Test independence.** Notebook 02's validation period covers the rows of section 8's validation *and* test
  splits, and its loss curve informed the choice of experiments. Test scores were also visible while the sweep
  ran. No setting, experiment or hypothesis was changed because of them, but the test set is not fully untouched.
- **Three seeds, one split.** ± is training randomness on one period. It says nothing about other years or
  weather stations.
- **Epoch limit.** With at most 10 epochs, `lr_3e-4`, `past_2days` and one baseline seed may be undertrained.
  The baseline and `lr_3e-4` are therefore compared at a fixed budget, not at convergence.
- **One factor at a time.** Combinations (for example shuffling with a lower learning rate) were not tested, and
  the reason that shuffling helps was not isolated.
- **Transformer.** One seed per Transformer run. The claim that attention contributes nothing concerns this
  example on one-channel input, not Transformers in general.
- **Future work.** Project the FordA input to several channels and add positional information before the first block;
  train the LSTM changes to convergence and combine them; repeat over several time splits.

## 12. References and acknowledgements

- T. Ntakouris, *Timeseries classification with a Transformer model*, Keras examples, 2021.
- P. Attri, Y. Sharma, K. Takach, F. Shah, *Timeseries forecasting for weather prediction*, Keras examples, 2020 (rev. 2023).
- A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
- S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," Neural Computation, 1997.
- H. A. Dau et al., "The UCR Time Series Archive," IEEE/CAA J. Autom. Sinica, 2019.
- Jena Climate data: Max Planck Institute for Biogeochemistry.

Model and data-loading code in `src/tsbench/` is adapted from the Keras examples (keras-team/keras-io, commit
`09fead8`), Apache License 2.0, © the Keras authors. This repository is released under the same license; see
[LICENSE](LICENSE) and [NOTICE](NOTICE).
