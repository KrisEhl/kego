"""Turn value definitions (``value = left op right``) into a register-allocated forward program."""

from __future__ import annotations

import random

from puzzles import Program, Puzzle

Definition = tuple[str, int, int]
Definitions = dict[int, Definition]


class RegisterPressureError(RuntimeError):
    pass


def evaluation_order(puzzle: Puzzle, definitions: Definitions) -> list[int]:
    """Defined values in dependency order (post-order DFS from the targets, smallest first)."""
    available = set(puzzle.starting_values)
    order: list[int] = []
    visited: set[int] = set()
    for root in sorted(set(puzzle.targets)):
        if root in visited or root in available:
            continue
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            value, expanded = stack.pop()
            if expanded:
                order.append(value)
                continue
            if value in visited or value in available:
                continue
            visited.add(value)
            stack.append((value, True))
            _, left, right = definitions[value]
            for operand in (right, left):
                if operand not in visited and operand not in available:
                    stack.append((operand, False))
    return order


def consumers_of(order: list[int], definitions: Definitions) -> dict[int, list[int]]:
    """For every operand, the defined values (in ``order``) that read it; each reader listed once."""
    consumers: dict[int, list[int]] = {}
    for value in order:
        _, left, right = definitions[value]
        for operand in {left, right}:
            consumers.setdefault(operand, []).append(value)
    return consumers


def greedy_order(puzzle: Puzzle, definitions: Definitions, rng: random.Random | None = None) -> list[int]:
    """List scheduling that keeps few values live: prefer steps that let operands die.

    Among ready values, pick the one whose emission changes the live count the least
    (``+1`` if it is read later, ``-1`` per operand it reads for the last time); ties go to the most
    recently readied value, which keeps related computations together. ``rng`` adds random tie noise
    for restarts.
    """
    needed = evaluation_order(puzzle, definitions)
    consumers = consumers_of(needed, definitions)
    remaining_reads = {value: len(readers) for value, readers in consumers.items()}
    available = set(puzzle.starting_values)
    missing_operands: dict[int, int] = {}
    ready: list[int] = []
    for value in needed:
        _, left, right = definitions[value]
        missing_operands[value] = len({left, right} - available)
        if missing_operands[value] == 0:
            ready.append(value)
    order: list[int] = []
    while ready:
        best_index, best_score = 0, None
        for index, value in enumerate(ready):
            _, left, right = definitions[value]
            freed = sum(1 for operand in {left, right} if remaining_reads[operand] == 1)
            score = (1 if remaining_reads.get(value, 0) else 0) - freed + (rng.random() * 0.9 if rng else 0.0)
            if best_score is None or score < best_score or (score == best_score and index > best_index):
                best_index, best_score = index, score
        value = ready.pop(best_index)
        order.append(value)
        _, left, right = definitions[value]
        for operand in {left, right}:
            remaining_reads[operand] -= 1
        for reader in consumers.get(value, []):
            missing_operands[reader] -= 1
            if missing_operands[reader] == 0:
                ready.append(reader)
    return order


def peak_live(puzzle: Puzzle, definitions: Definitions, order: list[int]) -> int:
    """Most registers in use at once when emitting ``order`` (destinations may reuse dying operands)."""
    consumers = consumers_of(order, definitions)
    remaining_reads = {value: len(readers) for value, readers in consumers.items()}
    live = len({value for value in puzzle.starting_values if remaining_reads.get(value, 0)})
    live += len(puzzle.starting_values) - len(set(puzzle.starting_values))
    peak = live
    for value in order:
        _, left, right = definitions[value]
        for operand in {left, right}:
            remaining_reads[operand] -= 1
            if remaining_reads[operand] == 0:
                live -= 1
        peak = max(peak, live + 1)
        if remaining_reads.get(value, 0):
            live += 1
    return peak


def emit(puzzle: Puzzle, definitions: Definitions, order: list[int]) -> Program:
    """Allocate registers for ``order``; raise ``RegisterPressureError`` if 48 are not enough."""
    last_use: dict[int, int] = {}
    for index, value in enumerate(order):
        _, left, right = definitions[value]
        last_use[left] = index
        last_use[right] = index

    register_of: dict[int, int] = {}
    free_registers: list[int] = []
    for register, value in enumerate(puzzle.starting_values):
        if value not in register_of and value in last_use:
            register_of[value] = register
        else:
            free_registers.append(register)
    free_registers.extend(range(puzzle.registers - 1, len(puzzle.starting_values) - 1, -1))

    program: Program = []
    for index, value in enumerate(order):
        operator, left, right = definitions[value]
        source_left, source_right = register_of[left], register_of[right]
        for operand in {left, right}:
            if last_use[operand] == index:
                free_registers.append(register_of.pop(operand))
        if not free_registers:
            raise RegisterPressureError(f"{puzzle.puzzle_id}: more than {puzzle.registers} live values")
        destination = free_registers.pop()
        program.append((operator, source_left, source_right, destination))
        if last_use.get(value, -1) > index:
            register_of[value] = destination
        else:
            free_registers.append(destination)
    return program


def schedule(puzzle: Puzzle, definitions: Definitions, restarts: int = 20, seed: int = 0) -> Program:
    """Emit the definitions as a program that fits the registers, trying several orders."""
    orders = [evaluation_order(puzzle, definitions), greedy_order(puzzle, definitions)]
    rng = random.Random(seed)
    for attempt in range(restarts + len(orders)):
        order = orders[attempt] if attempt < len(orders) else greedy_order(puzzle, definitions, rng)
        if peak_live(puzzle, definitions, order) <= puzzle.registers:
            return emit(puzzle, definitions, order)
    raise RegisterPressureError(f"{puzzle.puzzle_id}: no order found within {puzzle.registers} registers")
