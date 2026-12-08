"""Run constructive solvers over the puzzles and keep the shortest valid program per puzzle.

uv run python solve.py --solvers bos_coster
uv run python solve.py --puzzle-set practice --no-save
"""

from __future__ import annotations

import argparse
import collections
import functools
from collections.abc import Callable

from bos_coster import solve as solve_bos_coster
from calculator import MAX_CELL_BYTES, InvalidProgramError, score_program
from pool_greedy import solve as solve_pool_greedy
from puzzles import Program, Puzzle, format_program
from store import PUZZLE_SETS, load_set, offer, save, total_score

from kego.parallel import parallel_map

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--puzzle-set", choices=sorted(PUZZLE_SETS), default="scored")
    parser.add_argument("--solvers", nargs="+", choices=sorted(SOLVERS), default=sorted(SOLVERS))
    parser.add_argument("--processes", type=int, default=-1)
    parser.add_argument("--no-save", action="store_true", help="report scores without updating the best programs")
    arguments = parser.parse_args()

    puzzles, best = load_set(arguments.puzzle_set)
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
            improved += offer(best, puzzle, program, solver_name)
        solved = len(puzzles) - sum(errors.values())
        print(f"{solver_name}: {solver_total} over {solved} puzzles, improved {improved}, errors {dict(errors)}")

    by_solver = collections.Counter(entry["solver"] for entry in best.values())
    print(f"new best: {total_score(best)} over {len(best)}/{len(puzzles)} puzzles, by solver {dict(by_solver)}")
    if not arguments.no_save:
        save(best, puzzles, arguments.puzzle_set)


if __name__ == "__main__":
    main()
