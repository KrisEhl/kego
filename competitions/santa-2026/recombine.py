"""Exact recombination of every value a walk visited (research log R41).

The engine's ``--value-pool PATH`` writes, per puzzle, every value its walk held while within a few
instructions of its best. Here every recipe ``a op b = v`` among those values is enumerated, and
CP-SAT picks the fewest values that still make every target, each from two chosen values of a
lower level (integer levels keep the choice acyclic, so the order is free). The chosen set is
ordered by level and scheduled; when it needs more than the registers, the R36 window fitter tries
to fit it. Results are replayed before they are reported or offered to the store.

Usage: uv run python recombine.py TASKS.jsonl POOL.jsonl [--seconds 60] [--offer]
"""

from __future__ import annotations

import argparse
import json
import time

from calculator import InvalidProgramError, score_program
from fit_registers import ValueSet
from fit_window import fit, held_counts
from ortools.sat.python import cp_model
from program_builder import Definitions, RegisterPressureError, schedule
from puzzles import Program, Puzzle
from store import load_set, offer, save, total_score

PUZZLE_SET = "scored"

Recipe = tuple[int, str, int, int]  # (value, operator, left, right)


def program_values(puzzle: Puzzle, program: Program) -> list[int]:
    registers = list(puzzle.starting_values) + [0] * (puzzle.registers - len(puzzle.starting_values))
    values = []
    for operator, left, right, destination in program:
        a, b = registers[left], registers[right]
        registers[destination] = {"+": a + b, "-": a - b, "*": a * b, "/": a // b if b else 0}[operator]
        values.append(registers[destination])
    return values


def recipes_among(values: set[int], value_limit: int) -> list[Recipe]:
    """Every ``a op b = v`` with ``a``, ``b`` and ``v`` in ``values``, under the calculator's rules."""
    ordered = sorted(values)
    recipes: list[Recipe] = []
    for index, a in enumerate(ordered):
        for b in ordered[index:]:
            total = a + b
            if total in values and total <= value_limit:
                recipes.append((total, "+", a, b))
            product = a * b
            if product <= value_limit and product in values:
                recipes.append((product, "*", a, b))
            for big, small in ((b, a), (a, b)) if a != b else ((a, b),):
                if big > small and big - small in values:
                    recipes.append((big - small, "-", big, small))
                if small and big % small == 0 and big // small in values:
                    recipes.append((big // small, "/", big, small))
    return recipes


def neighbourhood(puzzle: Puzzle, pool: set[int], current: list[Recipe]) -> set[int]:
    """Pool values that can swap into the current set: made in one step from it, and an operand of
    some recipe (over the pool) of a current value. Large pools make CP-SAT stall (R41)."""
    starts = set(puzzle.starting_values)
    current_values = {recipe[0] for recipe in current} | starts
    everything = pool | current_values
    recipes = recipes_among(everything, puzzle.value_limit)
    one_step = {value for value, _, left, right in recipes if left in current_values and right in current_values}
    feeds_current = {
        operand for value, _, left, right in recipes if value in current_values for operand in (left, right)
    }
    return (one_step & feeds_current) | current_values


def solve(puzzle: Puzzle, pool: set[int], current: list[Recipe], seconds: float, workers: int) -> list[Recipe] | None:
    """Fewest pool values (with one recipe each, acyclic) making every target."""
    starts = set(puzzle.starting_values)
    values = sorted((pool | {recipe[0] for recipe in current}) - starts)
    value_set = set(values) | starts
    recipes = [recipe for recipe in recipes_among(value_set, puzzle.value_limit) if recipe[0] not in starts]
    by_value: dict[int, list[int]] = {value: [] for value in values}
    for index, recipe in enumerate(recipes):
        by_value[recipe[0]].append(index)

    model = cp_model.CpModel()
    # Levels only need to order the chosen values, and a shorter set has fewer of them.
    top = len(current) + 1
    chosen = {value: model.new_bool_var(f"x{value}") for value in values}
    level = {value: model.new_int_var(1, top, f"l{value}") for value in values}
    use = [model.new_bool_var(f"r{index}") for index in range(len(recipes))]
    for value in values:
        if value in puzzle.targets:
            model.add(chosen[value] == 1)
        model.add(sum(use[index] for index in by_value[value]) == chosen[value])
    for index, (value, _, left, right) in enumerate(recipes):
        for operand in {left, right}:
            if operand in starts:
                continue
            model.add_implication(use[index], chosen[operand])
            model.add(level[value] >= level[operand] + 1).only_enforce_if(use[index])
    model.minimize(sum(chosen.values()))

    current_index = {recipe: position for position, recipe in enumerate(current)}
    current_values = {recipe[0]: position for position, recipe in enumerate(current)}
    for value in values:
        model.add_hint(chosen[value], int(value in current_values))
        model.add_hint(level[value], current_values.get(value, len(current)) + 1)
    for index, recipe in enumerate(recipes):
        model.add_hint(use[index], int(recipe in current_index))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = workers
    status = solver.solve(model)
    print(
        f"  {puzzle.puzzle_id}: {len(values)} values, {len(recipes)} recipes; "
        f"{solver.status_name(status)} objective {solver.objective_value:.0f} bound {solver.best_objective_bound:.0f}",
        flush=True,
    )
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    picked = [recipes[index] for index in range(len(recipes)) if solver.value(use[index])]
    picked.sort(key=lambda recipe: solver.value(level[recipe[0]]))
    return picked


def to_program(puzzle: Puzzle, picked: list[Recipe], best_length: int, workers: int) -> tuple[Program | None, int]:
    """A register program for ``picked`` (scheduled, else fitted by R36), and its peak before fitting."""
    definitions: Definitions = {value: (operator, left, right) for value, operator, left, right in picked}
    peak = max(held_counts(puzzle, picked), default=0)
    try:
        return schedule(puzzle, definitions, restarts=200), peak
    except RegisterPressureError:
        pass
    value_set = ValueSet(puzzle.puzzle_id, peak, [tuple(recipe) for recipe in picked])
    return fit(puzzle, value_set, best_length, window=40, seconds=20, workers=workers), peak


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", help="engine tasks (JSON lines with the program the walk started from)")
    parser.add_argument("pool", help="JSON lines from engine --value-pool")
    parser.add_argument("--seconds", type=float, default=60, help="CP-SAT time per puzzle")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--neighbourhood", action="store_true", help="keep only pool values that can swap in")
    parser.add_argument("--offer", action="store_true", help="offer shorter programs to the scored store")
    arguments = parser.parse_args()

    puzzles, best = load_set(PUZZLE_SET)
    by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    pools: dict[str, set[int]] = {}
    for line in open(arguments.pool):
        record = json.loads(line)
        pools.setdefault(record["id"], set()).update(record["values"])
    saved_vs_start = saved_vs_store = kept = 0
    for line in open(arguments.tasks):
        task = json.loads(line)
        puzzle = by_id[task["id"]]
        if puzzle.puzzle_id not in pools:
            continue
        program = task["program"]
        values = program_values(puzzle, program)
        registers = list(puzzle.starting_values) + [0] * (puzzle.registers - len(puzzle.starting_values))
        current: list[Recipe] = []
        for (operator, left, right, destination), value in zip(program, values):
            current.append((value, operator, registers[left], registers[right]))
            registers[destination] = value
        started = time.time()
        if arguments.neighbourhood:
            pools[puzzle.puzzle_id] = neighbourhood(puzzle, pools[puzzle.puzzle_id], current)
        picked = solve(puzzle, pools[puzzle.puzzle_id], current, arguments.seconds, arguments.workers)
        if picked is None:
            print(
                f"{puzzle.puzzle_id}: start {len(program)}, pool {len(pools[puzzle.puzzle_id])}: no solution",
                flush=True,
            )
            continue
        stored = len(best[puzzle.puzzle_id]["program"])
        result, peak = to_program(puzzle, picked, min(len(program), stored), arguments.workers)
        status = "no fit"
        if result is not None:
            try:
                length = score_program(puzzle, result)
            except InvalidProgramError as error:
                status = f"invalid ({error})"
            else:
                status = f"program {length}"
                saved_vs_start += max(0, len(program) - length)
                saved_vs_store += max(0, stored - length)
                if arguments.offer and offer(best, puzzle, result, "recombine"):
                    kept += 1
        print(
            f"{puzzle.puzzle_id}: start {len(program)}, store {stored}, pool {len(pools[puzzle.puzzle_id])}, "
            f"set {len(picked)} (peak {peak}): {status} ({time.time() - started:.0f}s)",
            flush=True,
        )
    print(f"saved {saved_vs_start} against the start programs, {saved_vs_store} against the store", flush=True)
    if arguments.offer and kept:
        save(best, puzzles, PUZZLE_SET)
        print(f"kept {kept}; total {total_score(best)}", flush=True)


if __name__ == "__main__":
    main()
