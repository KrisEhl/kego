"""Fit near-miss value sets into the registers one window at a time (research log R36).

The whole-program CP-SAT model of ``fit_registers.py`` does not scale to 300 values (R30). Here the
order stays fixed outside a window of instructions around the register peak. Inside the window
CP-SAT chooses the order and which window values to compute twice (using the slack below the
stored best), given the values held when the window starts and those that must still be held when
it ends. Windows are solved one after another until the order fits, then registers are assigned
and the program is replayed before it reaches the store.

Usage: uv run python fit_window.py NEAR_MISS.jsonl [--window 40] [--seconds 20] [--dry-run]
"""

from __future__ import annotations

import argparse
import time

from calculator import InvalidProgramError, score_program
from fit_registers import ValueSet, load_near_misses
from ortools.sat.python import cp_model
from puzzles import Program, Puzzle
from store import load_set, offer, save, total_score

PUZZLE_SET = "scored"

Step = tuple[int, str, int, int]  # (value, operator, left value, right value)


def held_counts(puzzle: Puzzle, steps: list[Step]) -> list[int]:
    """Values held after each step when every value dies right after its last read (targets
    included: a target only has to be produced once)."""
    last_read: dict[int, int] = {}
    for index, (_, _, left, right) in enumerate(steps):
        last_read[left] = index
        last_read[right] = index
    held = {value for value in puzzle.starting_values if value in last_read}
    counts = []
    for index, (value, _, left, right) in enumerate(steps):
        held.add(value)
        for operand in (left, right):
            if last_read.get(operand) == index:
                held.discard(operand)
        if last_read.get(value, -1) <= index:
            held.discard(value)
        # The result needs a register at the moment it is written, even if never read again.
        counts.append(len(held) + (0 if value in held else 1))
    return counts


def solve_window(
    puzzle: Puzzle, steps: list[Step], begin: int, end: int, extra: int, seconds: float, workers: int
) -> list[Step] | None:
    """Reorder (and partly recompute) ``steps[begin:end]`` so the registers are never exceeded
    inside it, with at most ``extra`` more instructions. Returns the new window steps."""
    window = steps[begin:end]
    before, after = steps[:begin], steps[end:]
    needed_after: set[int] = set()
    for _, _, left, right in after:
        needed_after.update((left, right))
    read_in_window: set[int] = set()
    for _, _, left, right in window:
        read_in_window.update((left, right))
    available = set(puzzle.starting_values) | {step[0] for step in before}
    live_in = sorted(value for value in available if value in read_in_window or value in needed_after)
    window_values = [step[0] for step in window]
    values = live_in + window_values
    index_of = {value: index for index, value in enumerate(values)}
    live_count = len(live_in)
    if live_count > puzzle.registers:
        return None
    node_count = len(window)
    operands = [sorted({index_of[left], index_of[right]}) for _, _, left, right in window]
    slots = node_count + extra

    model = cp_model.CpModel()
    compute = {
        (slot, node): model.new_bool_var(f"x{slot}_{node}") for slot in range(slots) for node in range(node_count)
    }
    held = [[model.new_bool_var(f"h{slot}_{value}") for value in range(len(values))] for slot in range(slots)]
    for slot in range(slots):
        model.add(sum(compute[slot, node] for node in range(node_count)) == 1)  # every slot used
        model.add(sum(held[slot]) <= puzzle.registers)
        for value in range(len(values)):
            previous = held[slot - 1][value] if slot > 0 else (1 if value < live_count else 0)
            node = value - live_count
            if node < 0:
                model.add(held[slot][value] <= previous)
                continue
            computed = compute[slot, node]
            model.add(held[slot][value] <= previous + computed)
            model.add_implication(computed, held[slot][value])
            for operand in operands[node]:
                operand_before = held[slot - 1][operand] if slot > 0 else (1 if operand < live_count else 0)
                if isinstance(operand_before, int):
                    if operand_before == 0:
                        model.add(computed == 0)
                else:
                    model.add_implication(computed, operand_before)
    for node in range(node_count):
        # Every window value is needed by someone (dead values were pruned).
        model.add_bool_or([compute[slot, node] for slot in range(slots)])
    for value in range(len(values)):
        if values[value] in needed_after:
            model.add(held[slots - 1][value] == 1)
    # Prefer short live ranges as a tie-break: fewer held values overall.
    model.minimize(sum(held[slot][value] for slot in range(slots) for value in range(len(values))))
    for slot in range(min(slots, node_count)):
        model.add_hint(compute[slot, slot], 1)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = workers
    solver.parameters.stop_after_first_solution = True  # any fit will do
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    new_window: list[Step] = []
    for slot in range(slots):
        for node in range(node_count):
            if solver.value(compute[slot, node]):
                new_window.append(window[node])
    return new_window


def reorder_window(
    puzzle: Puzzle, steps: list[Step], begin: int, end: int, seconds: float, workers: int
) -> list[Step] | None:
    """Reorder ``steps[begin:end]`` (no recomputation) so the window never holds more values than
    there are registers. A permutation model (one position per step), which CP-SAT solves in
    seconds where the slot model of ``solve_window`` times out on windows of 50 to 100 steps.
    Holding follows ``held_counts``: an operand frees its register at its last read, a value
    nobody reads holds one only while it is written."""
    window, before, after = steps[begin:end], steps[:begin], steps[end:]
    needed_after = {operand for step in after for operand in step[2:]}
    read_in_window = {operand for step in window for operand in step[2:]}
    available = set(puzzle.starting_values) | {step[0] for step in before}
    live_in = sorted(value for value in available if value in read_in_window or value in needed_after)
    if len(live_in) > puzzle.registers:
        return None
    values = live_in + [step[0] for step in window]
    index_of = {value: index for index, value in enumerate(values)}
    live_count, node_count = len(live_in), len(window)

    model = cp_model.CpModel()
    position = [model.new_int_var(0, node_count - 1, f"p{node}") for node in range(node_count)]
    model.add_all_different(position)
    readers: dict[int, list[int]] = {index: [] for index in range(len(values))}
    for node, (_, _, left, right) in enumerate(window):
        for operand in {left, right}:
            operand_index = index_of.get(operand)
            if operand_index is None:
                continue
            readers[operand_index].append(node)
            if operand_index >= live_count:
                model.add(position[operand_index - live_count] < position[node])
    last_read: list[cp_model.IntVar | None] = []
    for index in range(len(values)):
        if values[index] in needed_after:
            last_read.append(None)  # held to the end of the window
            continue
        variable = model.new_int_var(-1, node_count - 1, f"last{index}")
        if readers[index]:
            model.add_max_equality(variable, [position[node] for node in readers[index]])
        else:
            model.add(variable == position[index - live_count])
        last_read.append(variable)
    for slot in range(node_count):
        held_terms = []
        for index in range(len(values)):
            defined = model.new_bool_var("")
            if index < live_count:
                model.add(defined == 1)
            else:
                model.add(position[index - live_count] <= slot).only_enforce_if(defined)
                model.add(position[index - live_count] > slot).only_enforce_if(defined.Not())
            variable = last_read[index]
            if variable is None:
                held_terms.append(defined)
                continue
            threshold = slot + 1 if readers[index] else slot
            alive = model.new_bool_var("")
            model.add(variable >= threshold).only_enforce_if(alive)
            model.add(variable < threshold).only_enforce_if(alive.Not())
            held = model.new_bool_var("")
            model.add_bool_and([defined, alive]).only_enforce_if(held)
            model.add_bool_or([defined.Not(), alive.Not()]).only_enforce_if(held.Not())
            held_terms.append(held)
        model.add(sum(held_terms) <= puzzle.registers)
    for node in range(node_count):
        model.add_hint(position[node], node)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = workers
    if solver.solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return sorted(window, key=lambda step: solver.value(position[window.index(step)]))


def allocate(puzzle: Puzzle, steps: list[Step]) -> Program | None:
    """Registers for ``steps`` (values may repeat: a recomputation reuses the newest copy)."""
    # needed_after[index]: values whose next event after step ``index`` is a read (not a
    # recomputation), i.e. the copies that must stay in a register.
    needed_after: list[set[int]] = [set() for _ in steps]
    next_event: dict[int, str] = {}
    for index in range(len(steps) - 1, -1, -1):
        needed_after[index] = {value for value, event in next_event.items() if event == "read"}
        value, _, left, right = steps[index]
        next_event[value] = "write"
        next_event[left] = "read"
        next_event[right] = "read"
    register_of: dict[int, int] = {}
    for register, value in enumerate(puzzle.starting_values):
        register_of.setdefault(value, register)
    occupied = set(register_of.values())
    program: Program = []
    for index, (value, operator, left, right) in enumerate(steps):
        if left not in register_of or right not in register_of:
            return None
        source_left, source_right = register_of[left], register_of[right]
        # Free registers of values no later step reads (before choosing the destination).
        for held_value in list(register_of):
            if held_value not in needed_after[index]:
                occupied.discard(register_of.pop(held_value))
        if value in register_of:
            destination = register_of[value]
        else:
            free = [register for register in range(puzzle.registers) if register not in occupied]
            if not free:
                return None
            destination = free[0]
            register_of[value] = destination
            occupied.add(destination)
        program.append((operator, source_left, source_right, destination))
    return program


def widen(
    puzzle: Puzzle, steps: list[Step], begin: int, end: int, sink: int, hoist: int
) -> tuple[list[Step], int, int]:
    """Move movable steps from outside the window into it, so the window can fix pressure that
    only passes through it. Sunk: steps before the window whose value no earlier step reads
    (nearest first). Hoisted: steps after the window whose operands are all known by the end of
    the window (nearest first). Returns the rearranged steps (still a valid order) and the
    widened window bounds."""
    before, window, after = steps[:begin], steps[begin:end], steps[end:]
    read_before: dict[int, int] = {}
    for index, (_, _, left, right) in enumerate(before):
        read_before[left] = index
        read_before[right] = index
    sunk_indices: set[int] = set()
    for index in range(len(before) - 1, -1, -1):
        if len(sunk_indices) >= sink:
            break
        value = before[index][0]
        # A value read only by sunk steps may sink too (they all keep their relative order).
        readers = [reader for reader, step in enumerate(before) if value in step[2:]]
        if all(reader in sunk_indices for reader in readers):
            sunk_indices.add(index)
    sunk = [step for index, step in enumerate(before) if index in sunk_indices]
    kept_before = [step for index, step in enumerate(before) if index not in sunk_indices]
    known = set(puzzle.starting_values) | {step[0] for step in steps[:end]}
    hoisted: list[Step] = []
    kept_after: list[Step] = []
    for step in after:
        if len(hoisted) < hoist and step[2] in known and step[3] in known:
            hoisted.append(step)
            known.add(step[0])
        else:
            kept_after.append(step)
    new_window = sunk + window + hoisted
    new_begin = len(kept_before)
    return kept_before + new_window + kept_after, new_begin, new_begin + len(new_window)


def fit(
    puzzle: Puzzle,
    value_set: ValueSet,
    best_length: int,
    window: int,
    seconds: float,
    workers: int,
    sink: int = 0,
    hoist: int = 0,
) -> Program | None:
    steps: list[Step] = [tuple(node) for node in value_set.nodes]  # type: ignore[misc]
    slack = best_length - 1 - len(steps)
    if slack < 0:
        return None
    for _ in range(12):
        counts = held_counts(puzzle, steps)
        if max(counts) <= puzzle.registers:
            return allocate(puzzle, steps)
        peak_index = max(range(len(counts)), key=lambda index: counts[index])
        # The values needed after the window are fixed by the order outside it, so both window
        # boundaries must sit where the pressure is already within the registers: cover the whole
        # overflow zone around the peak, plus a margin, but at least ``window`` steps.
        begin = end = peak_index
        while begin > 0 and counts[begin - 1] > puzzle.registers - 2:
            begin -= 1
        while end < len(steps) and counts[end] > puzzle.registers - 2:
            end += 1
        margin = max(0, window - (end - begin)) // 2 + 4
        begin, end = max(0, begin - margin), min(len(steps), end + margin)
        if sink or hoist:
            steps, begin, end = widen(puzzle, steps, begin, end, sink, hoist)
        new_window = reorder_window(puzzle, steps, begin, end, seconds, workers)
        extra = min(slack, 3) if new_window is None else 0
        for extra_slots in range(1, extra + 1):
            new_window = solve_window(puzzle, steps, begin, end, extra_slots, seconds, workers)
            if new_window is not None:
                break
        if new_window is None:
            return None
        slack -= len(new_window) - (end - begin)
        steps = steps[:begin] + new_window + steps[end:]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("near_miss", help="JSON lines from engine --near-miss")
    parser.add_argument("--window", type=int, default=40, help="instructions per window")
    parser.add_argument("--seconds", type=float, default=20, help="CP-SAT time per window")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sets-per-puzzle", type=int, default=3, help="shortest distinct sets tried per puzzle")
    parser.add_argument("--sink", type=int, default=0, help="steps sunk into each window from before it")
    parser.add_argument("--hoist", type=int, default=0, help="steps hoisted into each window from after it")
    parser.add_argument("--limit", type=int, default=0, help="puzzles to try (0: all)")
    parser.add_argument("--dry-run", action="store_true", help="report only; do not touch the store")
    arguments = parser.parse_args()

    puzzles, best = load_set(PUZZLE_SET)
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    near_misses = load_near_misses(arguments.near_miss)
    print(f"{sum(map(len, near_misses.values()))} distinct near-miss sets on {len(near_misses)} puzzles")
    kept = 0
    items = sorted(near_misses.items())
    for puzzle_id, value_sets in items[: arguments.limit or None]:
        puzzle = puzzles_by_id[puzzle_id]
        for value_set in value_sets[: arguments.sets_per_puzzle]:
            best_length = len(best[puzzle_id]["program"])
            if len(value_set.nodes) >= best_length:
                continue
            started = time.time()
            program = fit(
                puzzle,
                value_set,
                best_length,
                arguments.window,
                arguments.seconds,
                arguments.workers,
                arguments.sink,
                arguments.hoist,
            )
            line = f"{puzzle_id}: set {len(value_set.nodes)} peak {value_set.peak}, best {best_length}"
            if program is None:
                print(f"{line}: no fit ({time.time() - started:.0f}s)", flush=True)
                continue
            try:
                score_program(puzzle, program)
            except InvalidProgramError as error:
                print(f"{line}: INVALID program ({error})", flush=True)
                continue
            print(f"{line}: fits in {len(program)} ({time.time() - started:.0f}s)", flush=True)
            if not arguments.dry_run and offer(best, puzzle, program, "fit-window"):
                kept += 1
                break
    if not arguments.dry_run and kept:
        save(best, puzzles, PUZZLE_SET)
    print(f"kept {kept}; total {total_score(best)}")


if __name__ == "__main__":
    main()
