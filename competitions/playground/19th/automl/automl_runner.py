"""Train AutoML baselines (AutoGluon, FLAML) on the 19th benchmark samples and predict the holdout.

Runs in its own environment (this folder's pyproject.toml) so the AutoML dependency pins do not
touch the benchmark's XGBoost and LightGBM versions. Each framework gets exactly what 19th and the
classical models get: the raw columns of one training sample. The holdout labels are never read
here; scoring and the bootstrap happen in ../benchmark_services.py (`score-automl`, `compare-automl`).

The time budget scales with the training size (see `time_budget_seconds`), capped at one hour.
Predictions go to benchmark/<dataset>/predictions/pred_<size>_automl_<framework>.csv (columns:
id, probability), and one row per run to benchmark/<dataset>/results/automl_runs.csv. Finished
sizes are skipped, so an interrupted batch can be restarted with the same command.

Usage (from this folder):
  uv run python automl_runner.py --dataset heart --framework flaml
  uv run python automl_runner.py --dataset fraud --framework autogluon --sizes 1000 5000
"""

import argparse
import datetime
import os
import shutil
import threading
import time
from pathlib import Path

import autogluon.tabular
import flaml
import numpy as np
import pandas as pd
import psutil
from autogluon.tabular import TabularPredictor
from flaml import AutoML

BENCHMARK_DIRECTORY = Path(__file__).resolve().parent.parent / "benchmark"
SAMPLE_SIZES = {
    "fraud": [1000, 5000, 20000, 100000, 200000, 599960],
    "heart": [100, 250, 500, 700, 2000, 5000, 20000],
}
FRAMEWORKS = ["autogluon", "flaml"]
RANDOM_SEED = 42
AUTOGLUON_PRESET = "best_quality"
# torch ships its own libomp next to scikit-learn's; on macOS the two deadlock inside AutoGluon's Ray
# fold workers (a 60 s smoke run hung for 3 h in torch batch_norm). The torch models are left out.
AUTOGLUON_EXCLUDED_MODELS = ["NN_TORCH", "FASTAI"]
# A run that overshoots its budget by this factor plus 10 minutes is treated as hung and killed.
WATCHDOG_BUDGET_FACTOR = 2
RUN_LOG_COLUMNS = [
    "framework",
    "size",
    "framework_version",
    "budget_seconds",
    "train_seconds",
    "predict_seconds",
    "best_model",
    "inner_validation_auc",
    "finished_at",
]


def time_budget_seconds(size: int) -> int:
    """Training budget by sample size: 5 min below 1,000 rows, then 15, 30 and 60 min."""
    if size < 1000:
        return 5 * 60
    if size < 5000:
        return 15 * 60
    if size < 20000:
        return 30 * 60
    return 60 * 60


def load_training_data(dataset: str, size: int) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Features and binary labels of one training sample; features are the holdout's columns."""
    samples_directory = BENCHMARK_DIRECTORY / dataset / "samples"
    feature_columns = [column for column in pd.read_csv(samples_directory / "holdout_features.csv", nrows=0).columns]
    feature_columns.remove("id")
    target = pd.read_csv(samples_directory / "holdout_labels.csv", nrows=0).columns[1]
    sample = pd.read_csv(samples_directory / f"train_{size}.csv")
    return sample[feature_columns], sample[target].astype(int), feature_columns


def load_holdout_features(dataset: str) -> pd.DataFrame:
    """Holdout ids and features (no labels)."""
    return pd.read_csv(BENCHMARK_DIRECTORY / dataset / "samples" / "holdout_features.csv")


def run_autogluon(
    features: pd.DataFrame, labels: pd.Series, holdout: pd.DataFrame, budget: int, model_directory: Path
) -> dict:
    """Fit AutoGluon with the best_quality preset and return holdout probabilities and run facts."""
    training_frame = features.assign(label=labels.to_numpy())
    predictor = TabularPredictor(
        label="label", problem_type="binary", eval_metric="roc_auc", path=str(model_directory), verbosity=1
    )
    started = time.perf_counter()
    # AutoGluon seeds its models deterministically by default; 1.6 has no fit-level seed argument.
    # CPU only, like every other method here. On Apple silicon it otherwise detects the GPU, runs
    # its dynamic-stacking check in-process and hangs or fails with "Learner is already fit".
    predictor.fit(
        training_frame,
        time_limit=budget,
        presets=AUTOGLUON_PRESET,
        num_gpus=0,
        excluded_model_types=AUTOGLUON_EXCLUDED_MODELS,
    )
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    probabilities = predictor.predict_proba(holdout[features.columns])[1].to_numpy()
    predict_seconds = time.perf_counter() - started
    leaderboard = predictor.leaderboard(silent=True)
    best = leaderboard.iloc[0]
    return {
        "probabilities": probabilities,
        "framework_version": autogluon.tabular.__version__,
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "best_model": best["model"],
        "inner_validation_auc": float(best["score_val"]),
    }


def run_flaml(features: pd.DataFrame, labels: pd.Series, holdout: pd.DataFrame, budget: int) -> dict:
    """Fit FLAML's AutoML and return holdout probabilities and run facts."""
    automl = AutoML()
    started = time.perf_counter()
    automl.fit(
        X_train=features,
        y_train=labels,
        task="classification",
        metric="roc_auc",
        time_budget=budget,
        seed=RANDOM_SEED,
        n_jobs=-1,
        verbose=0,
    )
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    probabilities = automl.predict_proba(holdout[features.columns])[:, 1]
    predict_seconds = time.perf_counter() - started
    return {
        "probabilities": probabilities,
        "framework_version": flaml.__version__,
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "best_model": automl.best_estimator,
        # FLAML minimizes 1 - AUC on its own validation split.
        "inner_validation_auc": float(1 - automl.best_loss),
    }


def start_watchdog(framework: str, size: int, budget: int) -> threading.Timer:
    """Kill this process and its workers if a run hangs far past its budget; restart resumes."""
    limit = WATCHDOG_BUDGET_FACTOR * budget + 600

    def kill_hung_run() -> None:
        print(f"  {framework} size={size}: no result after {limit // 60} min, killed as hung", flush=True)
        for child in psutil.Process().children(recursive=True):
            child.kill()
        os._exit(1)

    watchdog = threading.Timer(limit, kill_hung_run)
    watchdog.daemon = True
    watchdog.start()
    return watchdog


def record_run(dataset: str, framework: str, size: int, budget: int, result: dict) -> None:
    """Upsert one row of run facts into automl_runs.csv."""
    path = BENCHMARK_DIRECTORY / dataset / "results" / "automl_runs.csv"
    row = pd.DataFrame(
        [
            {
                "framework": framework,
                "size": size,
                "framework_version": result["framework_version"],
                "budget_seconds": budget,
                "train_seconds": round(result["train_seconds"]),
                "predict_seconds": round(result["predict_seconds"], 1),
                "best_model": result["best_model"],
                "inner_validation_auc": result["inner_validation_auc"],
                "finished_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            }
        ],
        columns=RUN_LOG_COLUMNS,
    )
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[~((existing["framework"] == framework) & (existing["size"] == size))]
        row = pd.concat([existing, row], ignore_index=True)
    row.sort_values(["framework", "size"]).to_csv(path, index=False)


def run(dataset: str, framework: str, sizes: list[int]) -> None:
    """Train, predict and log each size that has no predictions file yet."""
    holdout = load_holdout_features(dataset)
    predictions_directory = BENCHMARK_DIRECTORY / dataset / "predictions"
    predictions_directory.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        predictions_path = predictions_directory / f"pred_{size}_automl_{framework}.csv"
        if predictions_path.exists():
            print(f"  {framework} size={size}: predictions exist, skipped")
            continue
        features, labels, _ = load_training_data(dataset, size)
        budget = time_budget_seconds(size)
        print(f"  {framework} size={size}: training with a {budget // 60}-minute budget", flush=True)
        watchdog = start_watchdog(framework, size, budget)
        if framework == "autogluon":
            # Bagged best_quality models can be several GB; only predictions and run facts are kept.
            model_directory = BENCHMARK_DIRECTORY / dataset / "automl_models" / f"autogluon_{size}"
            shutil.rmtree(model_directory, ignore_errors=True)
            result = run_autogluon(features, labels, holdout, budget, model_directory)
            shutil.rmtree(model_directory, ignore_errors=True)
        else:
            result = run_flaml(features, labels, holdout, budget)
        watchdog.cancel()
        if not np.isfinite(result["probabilities"]).all():
            raise ValueError(f"{framework} size={size} produced non-finite probabilities")
        pd.DataFrame({"id": holdout["id"], "probability": result["probabilities"]}).to_csv(
            predictions_path, index=False
        )
        record_run(dataset, framework, size, budget, result)
        print(
            f"  {framework} size={size}: done in {result['train_seconds'] / 60:.1f} min, best {result['best_model']}, "
            f"inner AUC {result['inner_validation_auc']:.4f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(SAMPLE_SIZES), required=True)
    parser.add_argument("--framework", choices=FRAMEWORKS, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", help="Defaults to every benchmark size of the dataset.")
    arguments = parser.parse_args()
    sizes = arguments.sizes or SAMPLE_SIZES[arguments.dataset]
    unknown = sorted(set(sizes) - set(SAMPLE_SIZES[arguments.dataset]))
    if unknown:
        raise ValueError(f"Not a benchmark size for {arguments.dataset}: {unknown}")
    run(arguments.dataset, arguments.framework, sizes)


if __name__ == "__main__":
    main()
