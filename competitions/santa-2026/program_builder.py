"""Turn value definitions (``value = left op right``) into a register-allocated forward program."""

from __future__ import annotations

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


def schedule(puzzle: Puzzle, definitions: Definitions) -> Program:
    """Emit one instruction per needed definition, reusing registers once values are dead."""
    order = evaluation_order(puzzle, definitions)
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
