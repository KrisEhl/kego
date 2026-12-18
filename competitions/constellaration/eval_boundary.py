"""Score a boundary JSON file with the leaderboard's own evaluator (constellaration 0.2.6).

Usage:
    .venv/bin/python eval_boundary.py output/geometrical.json --problem geometrical
"""

import argparse
import pathlib
import time

from constellaration import forward_model, problems
from constellaration.geometry.surface_rz_fourier import SurfaceRZFourier

PROBLEMS = {
    "geometrical": problems.GeometricalProblem,
    "simple_to_build": problems.SimpleToBuildQIStellarator,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--problem", choices=sorted(PROBLEMS), default="geometrical")
    args = parser.parse_args()
    boundary = SurfaceRZFourier.model_validate_json(pathlib.Path(args.path).read_text())
    problem = PROBLEMS[args.problem]()
    settings = (
        forward_model.ConstellarationSettings.default_high_fidelity()
        if problem._does_it_require_qi
        else forward_model.ConstellarationSettings.default_high_fidelity_skip_qi()
    )
    t0 = time.time()
    metrics, _ = forward_model.forward_model(boundary, settings=settings)
    print(f"forward model: {time.time() - t0:.0f} s")
    print(metrics.model_dump_json(indent=1))
    violations = problem._normalized_constraint_violations(metrics)
    print("normalized constraint violations:", violations.round(4))
    print("feasible:", problem.is_feasible(metrics))
    print("score:", problem._score(metrics) if problem.is_feasible(metrics) else 0.0)


if __name__ == "__main__":
    main()
