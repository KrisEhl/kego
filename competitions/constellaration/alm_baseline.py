"""Baseline 1: Proxima's augmented-Lagrangian + NGOpt optimizer, sized for a laptop.

Same algorithm and hyper-parameters as the reference
`optimization_examples/launch_alm_geometric_problem.py` (constellaration v0.2.6),
with three changes so it is useful on one machine:

* smaller Nevergrad budgets and a wall-clock limit,
* the current design is saved after every outer iteration (the reference runner
  only prints),
* the final design is scored with the official high-fidelity evaluator, and written
  as a leaderboard-ready `output/<problem>.json`.

Usage:
    .venv/bin/python alm_baseline.py --problem geometrical --workers 12 --hours 1
"""

import argparse
import json
import multiprocessing
import pathlib
import time
from concurrent import futures

import jax.numpy as jnp
import nevergrad
import numpy as np
from constellaration import forward_model, initial_guess, problems
from constellaration.geometry import surface_rz_fourier as rz_fourier
from constellaration.mhd import vmec_settings
from constellaration.optimization import augmented_lagrangian as al
from constellaration.optimization.augmented_lagrangian_runner import (
    objective_constraints,
)
from constellaration.utils import pytree, seed_util

PROBLEMS = {
    "geometrical": problems.GeometricalProblem,
    "simple_to_build": problems.SimpleToBuildQIStellarator,
}

# Start points of the reference scripts.
STARTS = {
    "geometrical": dict(aspect_ratio=4, elongation=3.0, rotational_transform=0.9, n_field_periods=3),
    "simple_to_build": dict(aspect_ratio=10, elongation=0.5, rotational_transform=0.75, n_field_periods=3),
}

AL_SETTINGS = al.AugmentedLagrangianSettings(
    constraint_violation_tolerance_reduction_factor=0.8,
    penalty_parameters_increase_factor=5,
    bounds_reduction_factor=0.9,
    penalty_parameters_max=1e8,
    bounds_min=0.05,
)


def low_fidelity_settings(problem_name: str) -> forward_model.ConstellarationSettings:
    # One VMEC++ thread per worker: the preset default is 16 threads, so 12 workers
    # on 14 cores ran 192 threads at ~40 % CPU each.
    vmec = vmec_settings.VmecPresetSettings(fidelity="low_fidelity", multithreaded=False)
    if problem_name == "geometrical":
        return forward_model.ConstellarationSettings(
            qi_settings=None,
            turbulent_settings=None,
            boozer_preset_settings=None,
            vmec_preset_settings=vmec,
        )
    return forward_model.ConstellarationSettings(turbulent_settings=None, vmec_preset_settings=vmec)


def tightened(problem, margin):
    """Returns the problem with every bound moved inwards by ``margin`` (relative)."""
    for name in list(problem.__pydantic_private__ or {}):
        bound = getattr(problem, name)
        if not isinstance(bound, float):
            continue
        if name.endswith("_upper_bound"):
            setattr(problem, name, bound - margin * abs(bound))
        elif name.endswith("_lower_bound"):
            setattr(problem, name, bound + margin * abs(bound))
    return problem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", choices=sorted(PROBLEMS), default="geometrical")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--maxit", type=int, default=25)
    parser.add_argument("--budget-initial", type=int, default=300)
    parser.add_argument("--budget-increment", type=int, default=100)
    parser.add_argument("--budget-max", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--resume", action="store_true", help="continue from <problem>_state.json")
    parser.add_argument("--skip-final-eval", action="store_true", help="no high-fidelity scoring")
    parser.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="tighten every bound by this fraction for the optimizer only "
        "(low fidelity is optimistic; the final score uses the official bounds)",
    )
    parser.add_argument("--bounds-initial", type=float, default=0.5, help="initial trust region")
    parser.add_argument("--init", default=None, help="start from this SurfaceRZFourier JSON")
    args = parser.parse_args()

    seed_util.seed_everything(args.seed)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    problem = PROBLEMS[args.problem]()
    target = tightened(PROBLEMS[args.problem](), args.margin)
    fm_settings = low_fidelity_settings(args.problem)
    deadline = time.time() + args.hours * 3600

    if args.init:
        boundary = rz_fourier.SurfaceRZFourier.model_validate_json(pathlib.Path(args.init).read_text())
    else:
        boundary = initial_guess.generate_rotating_ellipse(**STARTS[args.problem])
    boundary = rz_fourier.set_max_mode_numbers(boundary, max_poloidal_mode=4, max_toroidal_mode=4)
    mask = rz_fourier.build_mask(boundary, max_poloidal_mode=4, max_toroidal_mode=4)
    x_init, unravel = pytree.mask_and_ravel(pytree=boundary, mask=mask)
    scale = rz_fourier.compute_infinity_norm_spectrum_scaling_fun(
        poloidal_modes=boundary.poloidal_modes.flatten(),
        toroidal_modes=boundary.toroidal_modes.flatten(),
        alpha=1.5,
    ).reshape(boundary.poloidal_modes.shape)
    scale = jnp.array(np.concatenate([scale[mask.r_cos], scale[mask.z_sin]]))
    x0 = jnp.array(x_init) / scale

    def evaluate(x):
        return objective_constraints(x, scale, target, unravel, fm_settings, None)

    (objective, constraints), _ = evaluate(x0)
    state = al.AugmentedLagrangianState(
        x=jnp.copy(x0),
        multipliers=jnp.zeros_like(constraints),
        penalty_parameters=jnp.ones_like(constraints),  # as the reference runner
        objective=objective,
        constraints=constraints,
        bounds=jnp.ones_like(x0) * args.bounds_initial,
    )
    budget, n_evals, log, k0 = args.budget_initial, 0, [], 0
    state_path = out / f"{args.problem}_state.json"
    if args.resume:
        saved = json.loads(state_path.read_text())
        state = al.AugmentedLagrangianState(
            **{
                key: jnp.array(saved[key])
                for key in (
                    "x",
                    "multipliers",
                    "penalty_parameters",
                    "objective",
                    "constraints",
                    "bounds",
                )
            }
        )
        budget, n_evals, k0 = saved["budget"], saved["n_evals"], saved["it"]
        log = json.loads((out / f"{args.problem}_log.json").read_text())
        print(f"resumed at iteration {k0}", flush=True)
    ctx = multiprocessing.get_context("forkserver")
    t_start = time.time()

    for k in range(k0, args.maxit):
        if time.time() > deadline:
            print("time limit reached")
            break
        parametrization = nevergrad.p.Array(
            init=np.array(state.x),
            lower=np.array(state.x - state.bounds),
            upper=np.array(state.x + state.bounds),
        )
        parametrization.random_state.set_state(np.random.get_state())  # noqa: NPY002
        oracle = nevergrad.optimizers.NGOpt(parametrization=parametrization, budget=budget, num_workers=args.workers)
        oracle.suggest(np.array(state.x))
        pool = futures.ProcessPoolExecutor(args.workers, mp_context=ctx)
        rest, running = budget, []
        while (rest or running) and time.time() < deadline:
            while len(running) < min(args.workers, rest):
                cand = oracle.ask()
                running.append(
                    (
                        pool.submit(
                            objective_constraints,
                            jnp.array(cand.value),
                            scale,
                            target,
                            unravel,
                            fm_settings,
                            None,
                        ),
                        cand,
                    )
                )
                rest -= 1
            done, _ = futures.wait([f for f, _ in running], return_when=futures.FIRST_COMPLETED)
            for fut, cand in running:
                if fut in done:
                    n_evals += 1
                    (obj, con), _ = fut.result()
                    value = al.augmented_lagrangian_function(obj, con, state)
                    oracle.tell(cand, value.item())
            running = [(f, c) for f, c in running if f not in done]
        # At the deadline, drop in-flight evaluations instead of waiting.
        pool.shutdown(wait=not running, cancel_futures=True)
        x = oracle.provide_recommendation().value

        (objective, constraints), _ = evaluate(x)
        state = al.update_augmented_lagrangian_state(
            x=jnp.copy(x),
            objective=objective,
            constraints=constraints,
            state=state,
            settings=AL_SETTINGS,
        )
        budget = min(args.budget_max, budget + args.budget_increment)
        violation = float(jnp.max(jnp.maximum(constraints, 0.0)))
        row = dict(
            it=k + 1,
            evals=n_evals,
            objective=float(objective),
            max_violation=violation,
            minutes=round((time.time() - t_start) / 60, 1),
        )
        log.append(row)
        print(row, flush=True)
        current = unravel(jnp.asarray(state.x * scale))
        (out / f"{args.problem}_current.json").write_text(current.model_dump_json())
        (out / f"{args.problem}_log.json").write_text(json.dumps(log, indent=1))
        saved = {
            key: np.asarray(getattr(state, key)).tolist()
            for key in (
                "x",
                "multipliers",
                "penalty_parameters",
                "objective",
                "constraints",
                "bounds",
            )
        }
        saved.update(budget=budget, n_evals=n_evals, it=k + 1)
        state_path.write_text(json.dumps(saved))

    final = unravel(jnp.asarray(state.x * scale))
    (out / f"{args.problem}.json").write_text(final.model_dump_json())
    if args.skip_final_eval:
        return
    print("official high-fidelity evaluation ...", flush=True)
    result = problem.evaluate(final)
    print(result, flush=True)
    (out / f"{args.problem}_result.json").write_text(result.model_dump_json(indent=1))


if __name__ == "__main__":
    main()
