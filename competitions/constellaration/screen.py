"""Baseline 0: pick the best designs already in the ConStellaration dataset.

Every dataset row carries the metrics VMEC++ computed for it, so the benchmark
feasibility checks and scores can be applied without running the physics code.
This writes one leaderboard-ready submission file per problem.

Usage:
    .venv/bin/python screen.py [--data-dir ../../data/constellaration] [--out-dir output]
"""

import argparse
import glob
import json
import pathlib

import numpy as np
import pyarrow.parquet as pq
from constellaration import forward_model, problems

COLUMNS = ["plasma_config_id", "metrics.json", "boundary.json"]
MAX_MHD_BOUNDARIES = 40


def load_rows(data_dir: pathlib.Path) -> list[dict]:
    """Loads id, metrics and boundary for every row that has metrics."""
    rows = []
    for path in sorted(glob.glob(str(data_dir / "*.parquet"))):
        table = pq.read_table(path, columns=COLUMNS).to_pylist()
        rows.extend(r for r in table if r["metrics.json"] and r["boundary.json"])
    return rows


def to_metrics(row: dict) -> forward_model.ConstellarationMetrics:
    return forward_model.ConstellarationMetrics.model_validate_json(row["metrics.json"])


def screen_single(problem, rows, metrics) -> tuple[list[int], list[float]]:
    """Returns indices of feasible rows and their scores, best first."""
    feasible, scores = [], []
    for i, m in enumerate(metrics):
        if problem._does_it_require_qi and m.qi is None:
            continue
        if problem.is_feasible(m):
            feasible.append(i)
            scores.append(problem._score(m))
    order = np.argsort(scores)[::-1]
    return [feasible[k] for k in order], [scores[k] for k in order]


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Indices of non-dominated points, all objectives minimised."""
    keep = []
    for i, p in enumerate(points):
        dominated = np.any(np.all(points <= p, axis=1) & np.any(points < p, axis=1))
        if not dominated:
            keep.append(i)
    return np.array(keep, dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../../data/constellaration")
    parser.add_argument("--out-dir", default="output")
    args = parser.parse_args()
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(pathlib.Path(args.data_dir))
    metrics = [to_metrics(r) for r in rows]
    print(f"rows with metrics: {len(rows)}")
    summary = {}

    for name, problem in [
        ("geometrical", problems.GeometricalProblem()),
        ("simple_to_build", problems.SimpleToBuildQIStellarator()),
    ]:
        idx, scores = screen_single(problem, rows, metrics)
        print(f"{name}: {len(idx)} feasible in dataset")
        if not idx:
            summary[name] = {"n_feasible": 0}
            continue
        best = rows[idx[0]]
        (out / f"{name}.json").write_text(best["boundary.json"])
        summary[name] = {
            "n_feasible": len(idx),
            "best_id": best["plasma_config_id"],
            "best_score_from_dataset_metrics": scores[0],
            "top5_scores": scores[:5],
        }
        print(f"  best {best['plasma_config_id']} score {scores[0]:.4f}")

    mhd = problems.MHDStableQIStellarator()
    feas = [
        i
        for i, m in enumerate(metrics)
        if m.qi is not None and m.flux_compression_in_regions_of_bad_curvature is not None and mhd.is_feasible(m)
    ]
    print(f"mhd_stable: {len(feas)} feasible in dataset")
    if feas:
        pts = np.array(
            [
                (
                    -metrics[i].minimum_normalized_magnetic_gradient_scale_length,
                    metrics[i].aspect_ratio,
                )
                for i in feas
            ]
        )
        front = [feas[k] for k in pareto_front(pts)][:MAX_MHD_BOUNDARIES]
        score = mhd._score([metrics[i] for i in front])
        (out / "mhd_stable.json").write_text(json.dumps([rows[i]["boundary.json"] for i in front]))
        summary["mhd_stable"] = {
            "n_feasible": len(feas),
            "n_pareto": len(front),
            "hypervolume_from_dataset_metrics": score,
        }
        print(f"  pareto front {len(front)} designs, hypervolume {score:.3f}")
    else:
        summary["mhd_stable"] = {"n_feasible": 0}

    (out / "screen_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
