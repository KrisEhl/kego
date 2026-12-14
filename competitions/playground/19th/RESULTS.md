# 19th vs Classical ML - Results

Benchmarks run on 2026-11-26. Metric: ROC AUC on a fixed holdout never used for training or
early stopping. One-page overview of both datasets (no quantum comparison):
[dashboard_summary.html](dashboard_summary.html). Two datasets:

- **Card fraud** (Playground S6E11): harder, imbalanced, up to 600,000 rows. Charts:
  [dashboard_fraud.html](dashboard_fraud.html).
- **Heart disease** (Playground S6E2): easy, also compared with Rimay quantum features. Charts:
  [dashboard_heart.html](dashboard_heart.html).

## Across both datasets

- 19th's advantage is a **small-to-medium data effect**. Against the best classical model,
  including an Optuna-tuned XGBoost, it is clearly ahead from 100 to 2,000 rows on heart and from
  5,000 to 20,000 rows on fraud. The classical opponent at each size is chosen on its training
  sample only (out-of-fold AUC), never on the holdout.
- **With enough data a tuned XGBoost catches up and passes it.** On fraud, 19th levels off near
  0.943 AUC from 100,000 rows; tuned XGBoost ties it at 100,000-200,000 and is clearly ahead on
  the full training set (0.9471 vs 0.9430). On heart it ties 19th from 5,000 rows.
- **19th's training mode barely matters.** Instant, standard, high and ultra land within about
  0.002 AUC of each other at every size tested; ultra takes up to 10x longer for no clear gain.
- Leads are small in absolute terms: at most +0.007 AUC on heart and +0.010 on fraud.
- **AutoML does not change the picture** (see [AutoML baselines](#automl-baselines-2026-12-11)).
  Given up to an hour per size, AutoGluon and FLAML trail 19th at the same sizes as the classical
  models, tie it at the same sizes and beat it only on the full fraud data.

# AutoML baselines (2026-12-11)

AutoGluon 1.6.3 (`best_quality` preset) and FLAML 2.8.0 trained on the same training samples and
raw columns as 19th and the classical models, and were scored on the same holdouts. The time budget
grows with the training size: 5 minutes below 1,000 rows, 15 below 5,000, 30 below 20,000 and 60
above. Everything ran on one Apple-silicon MacBook Pro, CPU only. AutoGluon's neural-network models
(`NN_TORCH`, `FASTAI`) were left out because on macOS they hang AutoGluon's parallel fold workers.
Each side of the bootstrap is a single prediction file (19th standard, Fast model, November runs).
Sources: `benchmark/<dataset>/results/comparison_vs_automl.csv` (leads) and `automl_runs.csv`
(run times, best model, inner validation AUC). Code: `automl/automl_runner.py`, `automl/run_all.sh`.

## Summary

- **Same pattern as against the classical models.** 19th is clearly ahead of both frameworks up to
  700 rows on heart and up to 20,000 rows on fraud. On heart from 2,000 rows, and on fraud at
  100,000 and 200,000 rows, the differences are within noise.
- **AutoML beats 19th only on the full fraud data**: AutoGluon by 0.0031 and FLAML by 0.0039. Both
  confirm the classical finding: 19th levels off near 0.943 on fraud while tree models keep
  improving. Neither does better than tuned XGBoost there (0.9471 vs FLAML 0.9469, AutoGluon 0.9461).
- **FLAML fails on very small, imbalanced samples.** At fraud 1,000 rows (17 frauds) it scored 0.999
  on its own validation split and 0.804 on the holdout; 19th leads by +0.092. AutoGluon's bagging
  holds up much better (0.890, 19th +0.006).
- **AutoGluon gets closer than FLAML at the smallest sizes** (heart 100: 19th +0.007 vs +0.021;
  fraud 1,000-5,000), while FLAML gets closer at heart 250-700.
- **On small samples AutoML is mostly no better than the best classical model.** Up to 700 heart
  rows and at 1,000 fraud rows, 19th leads both frameworks by more than it leads the classical
  opponent, with one exception: FLAML at heart 500 (+0.0038 vs +0.0070). AutoGluon narrows the
  gap at fraud 5,000 (+0.0072 vs +0.0095), and both narrow it slightly at heart 2,000.
- **More time would not have helped AutoGluon on heart or small fraud samples.** It finished all its
  models in 8-11 minutes of 15-60 on heart from 2,000 rows and in 6-40 minutes on fraud up to 100,000
  rows. FLAML always uses its full budget.

## Heart disease (1,000-row holdout)

| Training rows | 19th | AutoGluon | Lead | 95% interval | FLAML | Lead | 95% interval |
|---:|---:|---:|---:|---|---:|---:|---|
| 100 | 0.9597 | 0.9525 | +0.0072 | +0.0022 to +0.0122 | 0.9388 | +0.0208 | +0.0135 to +0.0287 |
| 250 | 0.9628 | 0.9501 | +0.0125 | +0.0077 to +0.0174 | 0.9533 | +0.0095 | +0.0037 to +0.0153 |
| 500 | 0.9644 | 0.9553 | +0.0091 | +0.0053 to +0.0133 | 0.9606 | +0.0038 | +0.0002 to +0.0074 |
| 700 | 0.9639 | 0.9570 | +0.0069 | +0.0032 to +0.0107 | 0.9564 | +0.0075 | +0.0033 to +0.0119 |
| 2,000 | 0.9650 | 0.9635 | +0.0015 | -0.0008 to +0.0038 | 0.9647 | +0.0003 | -0.0017 to +0.0024 |
| 5,000 | 0.9664 | 0.9645 | +0.0018 | -0.0000 to +0.0039 | 0.9653 | +0.0011 | -0.0010 to +0.0031 |
| 20,000 | 0.9666 | 0.9663 | +0.0003 | -0.0010 to +0.0016 | 0.9658 | +0.0008 | -0.0008 to +0.0025 |

Lead is 19th minus the framework, from a paired bootstrap with 2,000 resamples.

## Card fraud (100,000-row holdout)

| Training rows | 19th | AutoGluon | Lead | 95% interval | FLAML | Lead | 95% interval |
|---:|---:|---:|---:|---|---:|---:|---|
| 1,000 | 0.8958 | 0.8901 | +0.0056 | +0.0015 to +0.0098 | 0.8037 | +0.0919 | +0.0821 to +0.1022 |
| 5,000 | 0.9358 | 0.9285 | +0.0072 | +0.0051 to +0.0094 | 0.9205 | +0.0153 | +0.0123 to +0.0185 |
| 20,000 | 0.9408 | 0.9363 | +0.0045 | +0.0028 to +0.0062 | 0.9359 | +0.0049 | +0.0029 to +0.0068 |
| 100,000 | 0.9429 | 0.9429 | -0.0001 | -0.0011 to +0.0011 | 0.9424 | +0.0004 | -0.0010 to +0.0019 |
| 200,000 | 0.9432 | 0.9436 | -0.0004 | -0.0014 to +0.0005 | 0.9435 | -0.0003 | -0.0021 to +0.0016 |
| 599,960 | 0.9430 | 0.9461 | -0.0031 | -0.0042 to -0.0021 | 0.9469 | -0.0039 | -0.0053 to -0.0028 |

Paired bootstrap with 1,000 resamples. AutoGluon used its full hour only at 200,000 and 599,960 rows.

# Re-run on 19th 0.12 (2026-12-10)

19th announced release 0.12.1 with "up to 15-16% lower error" on imbalanced data, Instant "~12%+"
and Standard "~7-8%" lower error, and faster Turbo and Warpspeed models. We re-ran the same
training files (byte-identical uploads) on the new release (training recipe `oracle-0.12.0`, model
runtime `tfp-runtime-0.13`; November was `oracle-0.11.10`) and scored on the same holdouts.
`compare-release` bootstraps each new model against the November model trained on the same rows.
Source: `benchmark/<dataset>/results/release_comparison.csv`.

## Summary

- **Accuracy barely moved.** Across all 28 old/new Fast pairs, holdout AUC changed by -0.0019 to
  +0.0023. The largest error reduction (1 - AUC) is 3.3%, far below the advertised 7-16%.
- **One real gain: standard on the full fraud data**, 0.9430 -> 0.9448 (+0.0019, error -3.3%,
  outside noise). It is the only size where 19th's fraud plateau near 0.943 moved, and it halves
  the gap to tuned XGBoost (-0.0041 -> -0.0022, still clearly behind; also behind FLAML 0.9469 and
  AutoGluon 0.9461). At 200,000 rows standard is slightly lower (-0.0006, within noise), which
  leaves 0.12 standard clearly behind tuned XGBoost there (-0.0013).
- **Ultra got worse at scale**: -0.0003 at 100,000 rows and -0.0009 at 200,000, both outside noise.
  On the large imbalanced samples, where 19th said the gains would be largest, no mode improved
  except standard on the full data.
- **High mode is essentially unchanged** (AUC within 0.0001 at 1,000-200,000 rows). 19th says high
  had a bug, fixed on 2026-12-14, and has retired it from the API. As of 2026-12-14
  `get_capabilities` offers only instant, standard and ultra, and describes ultra as the
  highest-accuracy mode. All high results in this file are from runs before the fix and can no
  longer be reproduced or re-run; treat high as historical only.
- **Instant got worse at 1,000 rows** (-0.0019, outside noise) and better at 5,000 (+0.0015).
- **Standard is slightly better** (+0.0005 to +0.0009 on fraud, +0.0000 to +0.0006 on heart).
- **The comparison with classical models barely changes.** With 0.12 standard, 19th still leads
  at fraud 5,000-20,000 and heart 100-2,000 rows, still ties tuned XGBoost at fraud 100,000 and
  heart 5,000-20,000, and is still clearly behind on the full fraud data (by 0.0022 instead of
  0.0041). The one move is fraud 200,000, from a tie (-0.0007) to clearly behind (-0.0013, 95%
  -0.0021 to -0.0005). Source: `comparison_vs_classical.csv`, service `19th_standard_v0.12`.
- **Training is deterministic.** Three repeat runs (fraud 5,000 instant and standard, heart 250
  standard) produced byte-identical model files, so the differences above are the release, not
  run-to-run noise. The bootstrap intervals therefore cover all the uncertainty there is for a
  given training sample.
- **Models got bigger and slower, not faster.** Standard Fast files grew from 0.65 MB to 26.6 MB
  (npz) and 19th's own 1,000-row estimate from 1.3 ms to 21 ms; instant from 0.13 MB to 5.1 MB.
  Measured locally with the bundled `predict.py`, standard Fast is 2.4x slower than in November,
  instant 2x and Warpspeed 1.3x; high is unchanged. The "Turbo matches Fast at 2x speed" and
  "Warpspeed 15-35x faster" claims hold relative to the new, heavier Fast model, not to November's.
  19th points out that the deployable `.tfpb` file is smaller than the npz: standard Fast is
  6.9 MB as `.tfpb` (26.6 MB npz), Turbo about 3.5 MB and Warpspeed about 0.2 MB. 19th says
  downloads are `.tfpb` only since 2026-12-14, although `get_capabilities` still lists `npz`
  as a delivery format.
- **Training got faster at scale.** Ultra at 200,000 rows took 8 minutes (32 in November); standard
  on 599,960 rows took 2 minutes (5).
- **New generic warning on every run**, including instant and standard: "Additional training
  limitation recorded; review the data and model suitability before relying on predictions."
  19th says this was a display bug (internal build notes shown as a warning), fixed 2026-12-14.
- **Turbo did not share the full-data gain.** On 599,960 rows standard Turbo stays at 0.9429
  while Fast (0.9448) and Warpspeed (0.9447) improved, so there Turbo is 0.0019 below Fast. On
  200,000 rows (high and standard) Warpspeed scores 0.0011 above Fast.

## Old vs new, same training rows (Fast model)

| Dataset | Mode | Rows | Nov (0.11) | Dec (0.12) | Gain | 95% interval | Error reduction |
|---|---|---:|---:|---:|---:|---|---:|
| fraud | instant | 1,000 | 0.8977 | 0.8958 | -0.0019 | -0.0027 to -0.0012 | -1.9% |
| fraud | instant | 5,000 | 0.9345 | 0.9360 | +0.0015 | +0.0007 to +0.0022 | +2.2% |
| fraud | instant | 20,000 | 0.9404 | 0.9408 | +0.0004 | -0.0000 to +0.0009 | +0.7% |
| fraud | instant | 100,000 | 0.9425 | 0.9435 | +0.0010 | +0.0001 to +0.0018 | +1.8% |
| fraud | instant | 200,000 | 0.9426 | 0.9421 | -0.0005 | -0.0009 to +0.0001 | -0.8% |
| fraud | standard | 1,000 | 0.8958 | 0.8967 | +0.0009 | +0.0005 to +0.0014 | +0.9% |
| fraud | standard | 5,000 | 0.9358 | 0.9363 | +0.0005 | +0.0002 to +0.0008 | +0.8% |
| fraud | standard | 20,000 | 0.9408 | 0.9408 | +0.0000 | -0.0004 to +0.0005 | +0.0% |
| fraud | standard | 100,000 | 0.9429 | 0.9435 | +0.0006 | +0.0001 to +0.0012 | +1.1% |
| fraud | standard | 200,000 | 0.9432 | 0.9427 | -0.0006 | -0.0013 to +0.0002 | -1.0% |
| fraud | standard | 599,960 | 0.9430 | 0.9448 | +0.0019 | +0.0011 to +0.0026 | +3.3% |
| fraud | high | 1,000 | 0.8958 | 0.8958 | -0.0000 | -0.0001 to -0.0000 | -0.0% |
| fraud | high | 5,000 | 0.9361 | 0.9361 | -0.0000 | -0.0000 to +0.0000 | -0.0% |
| fraud | high | 20,000 | 0.9409 | 0.9409 | -0.0000 | -0.0000 to -0.0000 | -0.0% |
| fraud | high | 100,000 | 0.9432 | 0.9432 | -0.0000 | -0.0000 to -0.0000 | -0.0% |
| fraud | high | 200,000 | 0.9434 | 0.9434 | -0.0001 | -0.0005 to +0.0004 | -0.1% |
| fraud | ultra | 1,000 | 0.8943 | 0.8965 | +0.0023 | +0.0018 to +0.0027 | +2.1% |
| fraud | ultra | 5,000 | 0.9362 | 0.9362 | +0.0001 | -0.0002 to +0.0003 | +0.1% |
| fraud | ultra | 20,000 | 0.9409 | 0.9408 | -0.0001 | -0.0003 to +0.0002 | -0.1% |
| fraud | ultra | 100,000 | 0.9435 | 0.9432 | -0.0003 | -0.0005 to -0.0001 | -0.5% |
| fraud | ultra | 200,000 | 0.9438 | 0.9429 | -0.0009 | -0.0013 to -0.0005 | -1.6% |
| heart | standard | 100 | 0.9597 | 0.9602 | +0.0005 | -0.0002 to +0.0013 | +1.3% |
| heart | standard | 250 | 0.9628 | 0.9634 | +0.0006 | -0.0003 to +0.0015 | +1.6% |
| heart | standard | 500 | 0.9644 | 0.9645 | +0.0001 | -0.0004 to +0.0006 | +0.3% |
| heart | standard | 700 | 0.9639 | 0.9642 | +0.0003 | -0.0003 to +0.0008 | +0.8% |
| heart | standard | 2,000 | 0.9650 | 0.9656 | +0.0006 | -0.0000 to +0.0012 | +1.7% |
| heart | standard | 5,000 | 0.9664 | 0.9664 | +0.0000 | -0.0008 to +0.0009 | +0.1% |
| heart | standard | 20,000 | 0.9666 | 0.9672 | +0.0007 | -0.0002 to +0.0015 | +2.0% |

Warpspeed pairs move the same way, within 0.0005 of the Fast gains, except at 200,000 rows
(high: Warpspeed +0.0014 where Fast is unchanged; standard: +0.0007 vs -0.0006). Error reduction is the relative drop in 1 - AUC; 19th does not say which error
measure its percentages use.

**Late downloads (scored 2026-12-14):** 11 runs (fraud 100,000 instant, standard and ultra;
200,000 standard, high and ultra; 599,960 standard; 5,000 and 20,000 ultra; 20,000 standard;
heart 20,000) finished training on 2026-12-10, but their downloads stayed in "preparing". 19th
says these runs used 0.12 export features that only the new `.tfpb` format supports, and they were
stuck trying to build the legacy zip. They became available as `.tfpb` on 2026-12-14 and are
scored with 19th's Python SDK (`tfp_sdk` 0.17.0) through `predict_tfpb.py`. On a model that
both paths can run (fraud 1,000 standard), SDK and npz predictions agree to within 1.2e-7. Run
IDs are in `benchmark/release_0.12_runs.tsv`.

## Model size and speed (Fast, fraud 5,000 rows)

| Mode | npz file Nov -> Dec | 19th estimate, 1,000 rows, Nov -> Dec | Local `predict.py`, ms per 1,000 rows, Nov -> Dec |
|---|---|---|---|
| Instant | 0.13 -> 5.1 MB | 0.5 -> 4.5 ms | 32 -> 67 |
| Standard | 0.65 -> 26.6 MB | 1.3 -> 21.3 ms | 70 -> 167 |
| High | 0.58 -> 0.78 MB | 1.3 -> 1.3 ms | 83 -> 84 |
| Ultra (1,000 rows) | 5.6 -> 26.6 MB | 8.8 -> 21.3 ms | 148 -> 175 |
| Standard Warpspeed | | 0.32 -> 0.84 ms | 28 -> 37 |

Local times are the marginal cost per 1,000 rows (21,000-row minus 1,000-row call, best of 3)
through the bundle's own `predict.py`, which includes JSON parsing.

# Card fraud (Playground S6E11)

Data: `train.csv`, 699,960 rows, 24 raw features (19 numeric/boolean, 5 categorical), 1.67%
fraud. Holdout: a stratified 100,000 rows (1,670 frauds). Training samples: stratified and
nested, 1,000 to 599,960 rows (all remaining rows). 19th was run in standard mode at every size
and in instant, high and ultra up to 200,000 rows.

## Summary

- **19th is clearly ahead at 5,000 rows (+0.0095) and 20,000 rows (+0.0051)**, both well outside
  the bootstrap noise.
- **At 1,000 rows it ties logistic regression** (+0.0010, within noise). With only 17 frauds in
  the sample, LightGBM collapses to 0.790; 19th and logistic regression both reach about 0.895.
- **Tuned XGBoost is the strongest classical model from 100,000 rows.** It ties 19th at 100,000
  and 200,000 rows (-0.0004 and -0.0007, within noise) and is clearly ahead on the full 599,960
  rows (-0.0041). At 20,000 rows logistic regression has the better out-of-fold AUC on the
  training sample, so it is the opponent; tuned XGBoost would cut the lead to +0.0033, still clear.
  Untuned LightGBM alone was clearly ahead only at 599,960 rows (-0.0029).
- **19th hit a capacity limit on the full data.** It warned that it used fewer labeled rows than
  supplied.
- **The capacity limit is not what holds 19th back.** At 200,000 rows 19th trained on every row
  with no warning and scored 0.9432, the same as at 100,000 (0.9429) and 599,960 (0.9430). 19th
  levels off near 0.943; LightGBM and tuned XGBoost are still improving at 600,000 rows.
- **Higher training modes barely help.** High scores 0.0000 to +0.0003 above standard at every
  size. Ultra ranges from -0.0015 (1,000 rows) to +0.0006 (100,000 and 200,000 rows), which turns
  a tie with tuned XGBoost into a slightly better tie (+0.0002 and -0.0001). Instant is up to
  0.0013 lower from 5,000 rows on but highest at 1,000; at 200,000 rows it is the only mode
  clearly behind tuned XGBoost (-0.0013).
- **Smaller model files cost almost nothing here.** Across all 21 runs, Turbo scores within
  0.0002 of Fast and Warpspeed within 0.0004. Warpspeed files are 5-26x smaller and its 1,000-row
  batch predictions 6-27x faster (standard vs ultra Fast models).
- **The leaderboard is higher.** Public leaderboard leaders score about 0.971, presumably with
  feature engineering and ensembles that no method here used. All numbers below use raw features.

## 19th vs best classical model (100,000-row holdout)

| Training rows | 19th | Best classical | Lead | 95% interval | P(19th better) |
|---:|---:|---|---:|---|---:|
| 1,000 | 0.8958 | Logistic regression 0.8948 | +0.0010 | -0.0038 to +0.0060 | 0.66 |
| 5,000 | 0.9358 | Logistic regression 0.9263 | +0.0095 | +0.0070 to +0.0118 | 1.00 |
| 20,000 | 0.9408 | Logistic regression 0.9357 | +0.0051 | +0.0036 to +0.0066 | 1.00 |
| 100,000 | 0.9429 | XGBoost (tuned) 0.9433 | -0.0004 | -0.0015 to +0.0008 | 0.25 |
| 200,000 | 0.9432 | XGBoost (tuned) 0.9439 | -0.0007 | -0.0018 to +0.0003 | 0.09 |
| 599,960 | 0.9430 | XGBoost (tuned) 0.9471 | -0.0041 | -0.0054 to -0.0028 | 0.00 |

Paired bootstrap with 1,000 resamples. The classical side is the seed-averaged (3 seeds)
prediction of the selected model, which scores a little higher than the mean of single-seed
scores below. The classical side is chosen without the holdout: of LightGBM, logistic regression and
tuned XGBoost, the one with the best 5-fold out-of-fold AUC on the training sample
(`classical_selection.csv`). Until 2026-12-11 it was whichever scored higher on the holdout
itself, which favored the classical side; that changed the opponent at fraud 20,000 and heart
500 and 2,000 rows (see the changes note under the heart summary). Source: `benchmark/fraud/results/comparison_vs_classical.csv` (service `19th_standard`).

## Learning curves (100,000-row holdout)

| Training rows | 19th (standard) | LightGBM | Logistic regression | XGBoost (tuned) |
|---:|---:|---:|---:|---:|
| 1,000 | **0.8958** | 0.7900 | 0.8948 | 0.7230 |
| 5,000 | **0.9358** | 0.8984 | 0.9263 | 0.8974 |
| 20,000 | **0.9408** | 0.9269 | 0.9357 | 0.9358 |
| 100,000 | **0.9429** | 0.9400 | 0.9401 | 0.9428 |
| 200,000 | **0.9432** | 0.9413 | 0.9401 | **0.9432** |
| 599,960 | 0.9430 | 0.9451 | 0.9406 | **0.9468** |

Classical scores are the mean of 3 seeds. Tuned XGBoost searched 60 trials per size (8 seconds
at 1,000 rows, 15 minutes at 599,960). At 1,000 rows its 200-row tuning split holds about 3
frauds, so the search is close to random and the score is poor. Sources: `benchmark/fraud/results/classical_scores.csv`,
`benchmark/fraud/results/service_scores.csv`.

## Which 19th level to use

- **High is no longer offered** (retired by 19th on 2026-12-14); its numbers below are kept for
  the record. The choice today is instant, standard or ultra.
- **The level barely matters.** Instant, standard, high and ultra land within about 0.002 AUC of
  each other at every size, and none changes how 19th ranks against the classical models (except
  instant falling clearly behind tuned XGBoost at 200,000 rows).
- **Use standard by default and instant when training speed matters.** High and ultra add at
  most 0.0003 and 0.0006 AUC for 2x and up to 10x the training time (32 minutes at 200,000 rows).
- **Use the Warpspeed variant when model size or latency matters.** It stays within 0.0004 AUC
  of Fast with 5-26x smaller files and 6-27x faster predictions.
- **Caveats:** one run per level and size, so gaps of 0.001-0.002 are about the size of the
  holdout noise; levels were not bootstrapped against each other; heart disease ran standard only.

## 19th training modes (Fast model, 100,000-row holdout)

| Training rows | Instant | Standard | High | Ultra | Best classical |
|---:|---:|---:|---:|---:|---|
| 1,000 | **0.8977** | 0.8958 | 0.8958 | 0.8943 | Logistic regression 0.8948 |
| 5,000 | 0.9345 | 0.9358 | 0.9361 | **0.9362** | Logistic regression 0.9263 |
| 20,000 | 0.9404 | 0.9408 | **0.9409** | **0.9409** | Logistic regression 0.9357 |
| 100,000 | 0.9425 | 0.9429 | 0.9432 | **0.9435** | XGBoost (tuned) 0.9433 |
| 200,000 | 0.9426 | 0.9432 | 0.9434 | **0.9438** | XGBoost (tuned) 0.9439 |

Best classical is the selected model's seed-averaged prediction used in the bootstrap. Every mode's lead over it
is outside noise at 5,000 and 20,000 rows and inside noise at 1,000 and 100,000 rows. At
200,000 rows instant is clearly behind (-0.0013) and the other modes are within noise.
Per-mode bootstrap rows: `benchmark/fraud/results/comparison_vs_classical.csv`.

Each run also returns two faster variants of its model, Turbo and Warpspeed. Holdout AUC
(Fast / Turbo / Warpspeed):

| Training rows | Instant | Standard | High | Ultra |
|---:|---|---|---|---|
| 1,000 | 0.8977 / 0.8977 / 0.8977 | 0.8958 / 0.8958 / 0.8959 | 0.8958 / 0.8956 / 0.8956 | 0.8943 / 0.8942 / 0.8942 |
| 5,000 | 0.9345 / 0.9346 / 0.9344 | 0.9358 / 0.9357 / 0.9356 | 0.9361 / 0.9361 / 0.9360 | 0.9362 / 0.9361 / 0.9359 |
| 20,000 | 0.9404 / 0.9404 / 0.9403 | 0.9408 / 0.9408 / 0.9407 | 0.9409 / 0.9409 / 0.9408 | 0.9409 / 0.9409 / 0.9408 |
| 100,000 | 0.9425 / 0.9426 / 0.9426 | 0.9429 / 0.9429 / 0.9428 | 0.9432 / 0.9431 / 0.9428 | 0.9435 / 0.9435 / 0.9432 |
| 200,000 | 0.9426 / 0.9426 / 0.9426 | 0.9432 / 0.9431 / 0.9431 | 0.9434 / 0.9434 / 0.9431 | 0.9438 / 0.9438 / 0.9434 |
| 599,960 | — | 0.9430 / 0.9430 / 0.9428 | — | — |

| Variant | Model file (standard, 200,000 rows) | 1,000-row batch | Model file (ultra) | 1,000-row batch |
|---|---:|---:|---:|---:|
| Fast | 1.7 MB | 2.0 ms | 8.6 MB | 8.8 ms |
| Turbo | 1.0 MB | 1.1 ms | 4.4 MB | 4.5 ms |
| Warpspeed | 0.33 MB | 0.32 ms | 0.33 MB | 0.32 ms |

| Mode | Fast model file | Fast 1,000-row batch | Run time (5,000 rows) | Run time (200,000 rows) |
|---|---:|---:|---:|---:|
| Instant | 0.4 MB | 0.5 ms | 5 s | 2 min |
| Standard | 1.1-1.7 MB | 1.3-2.0 ms | 10 s | 3.5 min |
| High | 1.1-1.7 MB | 1.3-2.0 ms | 11 s | 7 min |
| Ultra | 8.5 MB | 8.8 ms | 2 min | 32 min |

Sizes and prediction times are 19th's reference CPU estimates; run times are from submission to
completion, with all runs queued at once, so they include some queueing. High and ultra runs
carried a generic warning ("Additional training limitation recorded"); instant and standard did not.

## 19th run details (fraud)

| Item | Value |
|---|---|
| Training mode | `standard` |
| Inputs | 19 numeric (booleans sent as 0/1) and 5 categorical, all read as declared; no exclusions |
| Run time | 6-10 seconds up to 20,000 rows, about 1 minute at 100,000, about 5 minutes at 599,960 |
| Warnings | Standard at 599,960 rows: "Training used fewer labeled examples because of capacity limits; some supplied labels were not used." and "Training used a random 8000 of the 399960 unlabeled rows." (every supplied row was labeled) |
| Submission | `benchmark/fraud/submissions/submission_19th_599960_standard_fast.csv`, submitted 2026-11-26: **public leaderboard 0.94503** (holdout 0.9430) |
| Comparison submission | Tuned XGBoost refit on all 699,960 rows (parameters tuned at 599,960, 3-seed average; `benchmark_services.py --dataset fraud xgboost-submission`): **public leaderboard 0.94785** (holdout 0.9471 when trained on 599,960 rows) |

# Heart disease (Playground S6E2)

Data: `train.csv`, 630,000 rows, 13 raw features, binary target.

## Summary

- **19th is clearly ahead of the best classical model up to 2,000 rows**, by +0.005 to +0.007
  AUC up to 700 rows and +0.0024 at 2,000. These leads are outside the bootstrap noise.
- **A tuned XGBoost ties 19th from 5,000 rows** (+0.0010 and +0.0003 at 5,000 and 20,000 rows,
  within noise).
- **Change on 2026-12-11:** the classical opponent used to be picked on the holdout itself. Picked
  on the training sample instead, logistic regression replaces tuned XGBoost at 500 and 2,000
  rows. At 2,000 rows tuned XGBoost had the worst out-of-fold AUC of the three (0.952 vs 0.955)
  but happened to score best on the holdout (0.9651), which had turned a clear 19th lead into a
  tie (-0.0001).
- **Tuning hurts XGBoost on tiny samples.** At 100-250 rows the 20% tuning split holds only 20-50
  rows, so the search overfits it: tuned XGBoost scores 0.934-0.946, below untuned LightGBM.
- **In data terms**, 19th trained on 100-250 rows scores about what logistic regression reaches
  with 2,000.
- **Rimay quantum features do not help.** At 700 rows they score 0.921 alone and lower LightGBM
  from 0.950 to 0.940 when added to the raw features. 19th scores 0.958 on the same rows.
- **The dataset is easy.** Logistic regression already reaches 0.954 with 100 rows, so every
  method sits within about 0.02 AUC of the others.

## 19th vs best classical model (1,000-row holdout)

| Training rows | 19th | Best classical | Lead | 95% interval | P(19th better) |
|---:|---:|---|---:|---|---:|
| 100 | 0.9597 | Logistic regression 0.9543 | +0.0053 | +0.0006 to +0.0106 | 0.99 |
| 250 | 0.9628 | Logistic regression 0.9581 | +0.0046 | +0.0013 to +0.0083 | 1.00 |
| 500 | 0.9644 | Logistic regression 0.9573 | +0.0070 | +0.0036 to +0.0107 | 1.00 |
| 700 | 0.9639 | Logistic regression 0.9592 | +0.0046 | +0.0018 to +0.0077 | 1.00 |
| 2,000 | 0.9650 | Logistic regression 0.9626 | +0.0024 | +0.0002 to +0.0046 | 0.99 |
| 5,000 | 0.9664 | XGBoost (tuned) 0.9654 | +0.0010 | -0.0009 to +0.0029 | 0.85 |
| 20,000 | 0.9666 | XGBoost (tuned) 0.9663 | +0.0003 | -0.0013 to +0.0018 | 0.64 |

Lead and interval come from a paired bootstrap (2,000 resamples of the holdout). The classical
side is the selected model's seed-averaged prediction. The classical side is chosen without the holdout: of LightGBM, logistic regression and
tuned XGBoost, the one with the best 5-fold out-of-fold AUC on the training sample
(`classical_selection.csv`). Until 2026-12-11 it was whichever scored higher on the holdout
itself, which favored the classical side; that changed the opponent at fraud 20,000 and heart
500 and 2,000 rows. Source:
`benchmark/heart/results/comparison_vs_classical.csv`.

## Learning curves (1,000-row holdout)

| Training rows | 19th (standard) | LightGBM | Logistic regression | XGBoost (tuned) |
|---:|---:|---:|---:|---:|
| 100 | **0.9597** | 0.9443 | 0.9543 | 0.9335 |
| 250 | **0.9628** | 0.9515 | 0.9581 | 0.9455 |
| 500 | **0.9644** | 0.9521 | 0.9573 | 0.9545 |
| 700 | **0.9639** | 0.9565 | 0.9592 | 0.9550 |
| 2,000 | **0.9650** | 0.9606 | 0.9626 | 0.9612 |
| 5,000 | **0.9664** | 0.9635 | 0.9635 | 0.9650 |
| 20,000 | **0.9666** | 0.9656 | 0.9636 | 0.9660 |

Classical scores are the mean of 5 seeds; the bootstrap compares against the average of the seeds'
predictions, which scores higher (tuned XGBoost: 0.9651 at 2,000 rows vs a 0.9612 seed mean). Logistic regression plateaus near 0.964 from 2,000
rows; LightGBM keeps improving and closes the gap. Sources:
`benchmark/heart/results/classical_scores.csv`, `benchmark/heart/results/service_scores.csv`.

## Rimay quantum features (700 training rows, Rimay's 300 test rows)

| Method | AUC |
|---|---:|
| 19th (standard) | **0.9575** |
| Logistic regression, raw features | 0.9562 |
| LightGBM, raw features | 0.9501 |
| XGBoost (tuned), raw features | 0.9477 |
| LightGBM, raw + Rimay quantum features | 0.9402 |
| LightGBM, Rimay quantum features only | 0.9207 |

Rimay (Kipu Quantum, via PlanQK; execution `b9c72ba0`, 500 shots, 1 run) returned 25 quantum
features per row for exactly these 700 + 300 rows, so only the 300-row score exists for it.
LightGBM scores are the mean of 5 seeds.

### Correction to the earlier Rimay evaluation

`quantum/quantum_rimay_workflow.py --evaluate-only` reported quantum features alone at 0.575
AUC. That number is wrong: the script rebuilds its training split, which no longer matches
the 700 rows sent to Rimay on 2026-03-30 (only 52% of labels agree), so it paired Rimay's
features for one set of patients with another set's labels. Scored on the rows Rimay actually
received (`quantum/quantum_results/`), quantum features alone reach 0.921. The script also
early-stops on the test set, which inflates all of its scores. The example numbers in
`quantum/USAGE.md` are illustrative, not measured.

## 19th run details

| Item | Value |
|---|---|
| Training mode | `standard` (default; `instant`, `high` and `ultra` also offered at the time; `high` retired 2026-12-14) |
| Model scored | Fast (Turbo and Warpspeed also returned; 19th reports them within -0.03 to +0.01 quality points) |
| Prediction | Local, from the downloaded `npz` bundle (oracle_numpy runtime, numpy only) |
| Run time | 6-10 seconds per run, including validation |
| Runs | One per size, named `Heart disease probability <size> rows` in the 19th account |
| Inputs | The 13 raw columns, all read as numeric; no exclusions or warnings |

## Caveats

- **One 19th run per size.** Run-to-run variation of 19th is not measured.
- **Only `standard` mode.** `high` or `ultra` may do better, most likely at larger sizes.
- **Untuned baselines.** LightGBM and logistic regression use fixed settings; CatBoost and
  tuned gradient boosting were not tried. (Since 2026-12-11, tuned XGBoost and the AutoML
  baselines cover this; AutoGluon and FLAML both search CatBoost.)
- **Noisy small holdout.** On the 300-row Rimay holdout, differences under about 0.01 AUC are
  within noise.
- **Easy, synthetic data.** Playground data is generated from a real dataset; with AUC near
  0.96 at 100 rows, this benchmark says little about harder problems.

## Reproduce

See [USAGE.md](USAGE.md). Classical baselines and scoring rerun locally; 19th runs need the
19th MCP server.
