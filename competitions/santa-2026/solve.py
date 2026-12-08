"""Run solvers over the puzzles, keep the shortest valid program per puzzle, write the submission.

The best program found so far for every puzzle lives in ``outputs/best_<puzzle set>.json`` (seeded
from the sample submission for the scored set), so solvers can be run independently and only
improvements are kept.

    uv run python solve.py --solvers bos_coster
    uv run python solve.py --puzzle-set practice --solvers bos_coster --no-save
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
from collections.abc import Callable
from pathlib import Path

from bos_coster import solve as solve_bos_coster
from calculator import MAX_CELL_BYTES, InvalidProgramError, score_program
from pool_greedy import solve as solve_pool_greedy
from puzzles import (
    PATH_PRACTICE_PUZZLES,
    PATH_PUZZLES,
    PATH_SAMPLE_SUBMISSION,
    Program,
    Puzzle,
    format_program,
    load_puzzles,
    load_submission,
    write_submission,
)

from kego.parallel import parallel_map

PATH_OUTPUTS = Path(__file__).parent / "outputs"
PUZZLE_SETS = {"scored": PATH_PUZZLES, "practice": PATH_PRACTICE_PUZZLES}
SOLVERS: dict[str, Callable[[Puzzle], Program]] = {
    "bos_coster": solve_bos_coster,
    "pool_greedy": solve_pool_greedy,
}


def run_solver(solver_name: str, puzzle: Puzzle) -> tuple[Program | None, str | None]:
    """Solve and validate one puzzle; never raises so one bad puzzle cannot sink a whole run."""
    try:
        program = SOLVERS[solver_name](puzzle)
        score_program(puzzle, program)
    except (InvalidProgramError, RuntimeError, KeyError, ValueError) as error:
        return None, f"{type(error).__name__}: {error}"
    if len(format_program(program).encode()) > MAX_CELL_BYTES:
        return None, "program cell exceeds the byte limit"
    return program, None


def load_best(path: Path, puzzles: list[Puzzle], seed_path: Path | None) -> dict[str, dict]:
    if path.exists():
        return json.loads(path.read_text())
    best: dict[str, dict] = {}
    if seed_path is not None:
        for puzzle_id, program in load_submission(seed_path).items():
            best[puzzle_id] = {"solver": "sample", "program": [list(instruction) for instruction in program]}
    puzzle_ids = {puzzle.puzzle_id for puzzle in puzzles}
    return {puzzle_id: entry for puzzle_id, entry in best.items() if puzzle_id in puzzle_ids}


def total_score(best: dict[str, dict]) -> int:
    return sum(len(entry["program"]) for entry in best.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--puzzle-set", choices=sorted(PUZZLE_SETS), default="scored")
    parser.add_argument("--solvers", nargs="+", choices=sorted(SOLVERS), default=sorted(SOLVERS))
    parser.add_argument("--processes", type=int, default=-1)
    parser.add_argument("--no-save", action="store_true", help="report scores without updating the best programs")
    arguments = parser.parse_args()

    puzzles = load_puzzles(PUZZLE_SETS[arguments.puzzle_set])
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    path_best = PATH_OUTPUTS / f"best_{arguments.puzzle_set}.json"
    seed_path = PATH_SAMPLE_SUBMISSION if arguments.puzzle_set == "scored" else None
    best = load_best(path_best, puzzles, seed_path)
    print(f"current best: {total_score(best)} over {len(best)}/{len(puzzles)} puzzles")

    for solver_name in arguments.solvers:
        results = parallel_map(
            functools.partial(run_solver, solver_name), puzzles, processes=arguments.processes, description=solver_name
        )
        solver_total, improved, errors = 0, 0, collections.Counter()
        for puzzle, (program, error) in zip(puzzles, results, strict=True):
            if program is None:
                errors[str(error).split(":")[0]] += 1
                continue
            solver_total += len(program)
            current = best.get(puzzle.puzzle_id)
            if current is None or len(program) < len(current["program"]):
                best[puzzle.puzzle_id] = {
                    "solver": solver_name,
                    "program": [list(instruction) for instruction in program],
                }
                improved += 1
        solved = len(puzzles) - sum(errors.values())
        print(f"{solver_name}: {solver_total} over {solved} puzzles, improved {improved}, errors {dict(errors)}")

    by_solver = collections.Counter(entry["solver"] for entry in best.values())
    print(
        f"new best: {total_score(best)} over {len(best)}/{len(puzzles)} puzzles, programs by solver {dict(by_solver)}"
    )
    if arguments.no_save:
        return
    programs = {
        puzzle_id: [tuple(instruction) for instruction in entry["program"]] for puzzle_id, entry in best.items()
    }
    for puzzle_id, program in programs.items():
        score_program(puzzles_by_id[puzzle_id], program)  # type: ignore[arg-type]
    PATH_OUTPUTS.mkdir(parents=True, exist_ok=True)
    path_best.write_text(json.dumps(best))
    if len(programs) == len(puzzles):
        path_submission = write_submission(programs, PATH_OUTPUTS / f"submission_{arguments.puzzle_set}.csv")  # type: ignore[arg-type]
        print(f"wrote {path_submission}")


if __name__ == "__main__":
    main()
