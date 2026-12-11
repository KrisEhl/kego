"""Fit near-miss value sets into the registers with an exact model (research log R30).

The engine (``--near-miss PATH``) writes value sets shorter than our best program whose greedy and
annealed orders need a few registers too many. Here CP-SAT chooses the order and which values to
recompute together, as Checkmate does for tensor rematerialization: slot ``t`` computes at most one
value, a value can be read only while it is held, at most ``registers`` values are held after any
slot, and the number of used slots is minimised below the stored best. Every program is replayed
before it reaches the store.

Usage: PYTHONPATH=. uv run python fit_registers.py NEAR_MISS.jsonl [--seconds 60] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass

from calculator import InvalidProgramError, score_program
from ortools.sat.python import cp_model
from puzzles import Program, Puzzle
from store import load_set, offer, save, total_score

PUZZLE_SET = "scored"


@dataclass
class ValueSet:
    """Values computed from the starting values, in a dependency-respecting order."""

    puzzle_id: str
    peak: int
    nodes: list[tuple[int, str, int, int]]  # (value, operator, left value, right value)


def load_near_misses(path: str) -> dict[str, list[ValueSet]]:
    by_puzzle: dict[str, list[ValueSet]] = defaultdict(list)
    seen: set[tuple[str, frozenset[int]]] = set()
    with open(path) as file:
        for line in file:
            record = json.loads(line)
            nodes = [tuple(node) for node in record["nodes"]]
            key = (record["id"], frozenset(node[0] for node in nodes))
            if key in seen:
                continue
            seen.add(key)
            by_puzzle[record["id"]].append(ValueSet(record["id"], record["peak"], nodes))  # type: ignore[arg-type]
    for value_sets in by_puzzle.values():
        value_sets.sort(key=lambda value_set: (len(value_set.nodes), value_set.peak))
    return by_puzzle


def fit(puzzle: Puzzle, value_set: ValueSet, slots: int, seconds: float, workers: int) -> Program | None:
    """Shortest program of at most ``slots`` instructions computing ``value_set`` within the registers."""
    starts = list(dict.fromkeys(puzzle.starting_values))
    node_values = [node[0] for node in value_set.nodes]
    values = starts + node_values
    index_of = {value: index for index, value in enumerate(values)}
    start_count = len(starts)
    node_count = len(node_values)
    operands = [sorted({index_of[left], index_of[right]}) for _, _, left, right in value_set.nodes]
    targets = set(puzzle.targets) - set(puzzle.starting_values)

    # Earliest slot of each node: all its distinct ancestors come first.
    ancestors: list[set[int]] = []
    for node in range(node_count):
        found: set[int] = set()
        for operand in operands[node]:
            if operand >= start_count:
                found |= ancestors[operand - start_count] | {operand}
        ancestors.append(found)
    earliest = [len(found) for found in ancestors]

    model = cp_model.CpModel()
    compute: dict[tuple[int, int], cp_model.IntVar] = {}
    for node in range(node_count):
        for slot in range(earliest[node], slots):
            compute[slot, node] = model.new_bool_var(f"x{slot}_{node}")
    held = [[model.new_bool_var(f"h{slot}_{value}") for value in range(len(values))] for slot in range(slots)]
    used = [model.new_bool_var(f"u{slot}") for slot in range(slots)]
    for slot in range(slots):
        in_slot = [compute[slot, node] for node in range(node_count) if (slot, node) in compute]
        model.add(sum(in_slot) == used[slot])
        if slot + 1 < slots:
            model.add_implication(used[slot + 1], used[slot])  # empty slots only at the end
        model.add(sum(held[slot]) <= puzzle.registers)
        for value in range(len(values)):
            before = held[slot - 1][value] if slot > 0 else (1 if value < start_count else 0)
            node = value - start_count
            computed = compute.get((slot, node)) if node >= 0 else None
            if computed is None:
                model.add(held[slot][value] <= before)
            else:
                model.add(held[slot][value] <= before + computed)
                model.add_implication(computed, held[slot][value])
                for operand in operands[node]:
                    operand_before = held[slot - 1][operand] if slot > 0 else (1 if operand < start_count else 0)
                    if isinstance(operand_before, int):
                        if operand_before == 0:
                            model.add(computed == 0)
                    else:
                        model.add_implication(computed, operand_before)
    for node in range(node_count):
        if node_values[node] in targets:
            model.add_bool_or([compute[slot, node] for slot in range(earliest[node], slots)])
    model.minimize(sum(used))

    # Hint: the engine's order with no recomputation (a few registers over, so only a hint).
    for slot, node in enumerate(range(node_count)):
        if slot < slots and (slot, node) in compute:
            model.add_hint(compute[slot, node], 1)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = workers
    status = solver.solve(model)
    print(f"  {value_set.puzzle_id}: {solver.status_name(status)}, bound {solver.best_objective_bound:.0f}", flush=True)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    sequence = []
    for slot in range(slots):
        for node in range(node_count):
            if (slot, node) in compute and solver.value(compute[slot, node]):
                sequence.append((slot, node))
    held_after = [[bool(solver.value(held[slot][value])) for value in range(len(values))] for slot in range(slots)]
    return allocate_registers(puzzle, value_set, starts, sequence, held_after)


def allocate_registers(
    puzzle: Puzzle,
    value_set: ValueSet,
    starts: list[int],
    sequence: list[tuple[int, int]],
    held_after: list[list[bool]],
) -> Program:
    """Turn the model's slots and held sets into instructions with concrete registers."""
    start_count = len(starts)
    index_of = {value: index for index, value in enumerate(starts + [node[0] for node in value_set.nodes])}
    register_of: dict[int, int] = {}
    for register, value in enumerate(puzzle.starting_values):
        index = starts.index(value)
        register_of.setdefault(index, register)
    free = [register for register in range(puzzle.registers) if register not in register_of.values()]
    free.reverse()
    held_before = [index < start_count for index in range(len(held_after[0]))]
    program: Program = []
    for slot, node in sequence:
        _, operator, left, right = value_set.nodes[node]
        source_left, source_right = register_of[index_of[left]], register_of[index_of[right]]
        for value, was_held in enumerate(held_before):
            if was_held and not held_after[slot][value] and value in register_of:
                free.append(register_of.pop(value))
        own = start_count + node
        if own in register_of:
            destination = register_of[own]
        else:
            destination = free.pop()
            register_of[own] = destination
        program.append((operator, source_left, source_right, destination))
        held_before = held_after[slot]
    return program


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit near-miss value sets into the registers (R30).")
    parser.add_argument("near_miss", help="JSON lines from engine --near-miss")
    parser.add_argument("--seconds", type=float, default=60, help="CP-SAT time per value set")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sets-per-puzzle", type=int, default=2, help="shortest distinct sets tried per puzzle")
    parser.add_argument("--dry-run", action="store_true", help="report only; do not touch the store")
    arguments = parser.parse_args()

    puzzles, best = load_set(PUZZLE_SET)
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    near_misses = load_near_misses(arguments.near_miss)
    print(f"{sum(map(len, near_misses.values()))} distinct near-miss sets on {len(near_misses)} puzzles")
    kept = 0
    for puzzle_id, value_sets in sorted(near_misses.items()):
        puzzle = puzzles_by_id[puzzle_id]
        for value_set in value_sets[: arguments.sets_per_puzzle]:
            best_length = len(best[puzzle_id]["program"])
            if len(value_set.nodes) >= best_length:
                continue
            started = time.time()
            program = fit(puzzle, value_set, best_length - 1, arguments.seconds, arguments.workers)
            elapsed = time.time() - started
            line = f"{puzzle_id}: set {len(value_set.nodes)} peak {value_set.peak}, best {best_length}"
            if program is None:
                print(f"{line}: no fit within {best_length - 1} ({elapsed:.0f}s)", flush=True)
                continue
            try:
                score_program(puzzle, program)
            except InvalidProgramError as error:
                print(f"{line}: INVALID program ({error})", flush=True)
                continue
            print(f"{line}: fits in {len(program)} ({elapsed:.0f}s)", flush=True)
            if not arguments.dry_run and offer(best, puzzle, program, "fit-registers"):
                kept += 1
    if kept:
        save(best, puzzles, PUZZLE_SET)
    print(f"kept {kept}; store {total_score(best)}")


if __name__ == "__main__":
    main()
