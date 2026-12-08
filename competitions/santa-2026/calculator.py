"""Exact replay of Elf Calculator programs, mirroring the competition's scoring rules."""

from __future__ import annotations

from puzzles import Program, Puzzle

OPERATORS = ("+", "-", "*", "/")
MAX_INSTRUCTIONS = 4096
MAX_CELL_BYTES = 131_072


class InvalidProgramError(ValueError):
    pass


def apply_operator(operator: str, value_a: int, value_b: int) -> int | None:
    """Result of ``value_a operator value_b``, or ``None`` if the operation is illegal."""
    if operator == "+":
        return value_a + value_b
    if operator == "-":
        return value_a - value_b if value_a > value_b else None
    if operator == "*":
        return value_a * value_b
    if operator == "/":
        return value_a // value_b if value_a % value_b == 0 else None
    return None


def run_program(puzzle: Puzzle, program: Program) -> list[int | None]:
    """Replay ``program`` and return the final registers; raise on any illegal step or missed target."""
    if len(program) > MAX_INSTRUCTIONS:
        raise InvalidProgramError(f"{puzzle.puzzle_id}: {len(program)} instructions > {MAX_INSTRUCTIONS}")
    registers: list[int | None] = [None] * puzzle.registers
    for index, value in enumerate(puzzle.starting_values):
        registers[index] = value
    remaining_targets = set(puzzle.targets) - set(puzzle.starting_values)
    for step, (operator, source_a, source_b, destination) in enumerate(program):
        if operator not in OPERATORS:
            raise InvalidProgramError(f"{puzzle.puzzle_id} step {step}: unknown operator {operator!r}")
        for register in (source_a, source_b, destination):
            if not 0 <= register < puzzle.registers:
                raise InvalidProgramError(f"{puzzle.puzzle_id} step {step}: register {register} out of range")
        value_a, value_b = registers[source_a], registers[source_b]
        if value_a is None or value_b is None:
            raise InvalidProgramError(f"{puzzle.puzzle_id} step {step}: undefined source register")
        result = apply_operator(operator, value_a, value_b)
        if result is None:
            raise InvalidProgramError(f"{puzzle.puzzle_id} step {step}: illegal {value_a} {operator} {value_b}")
        if result > puzzle.value_limit:
            raise InvalidProgramError(
                f"{puzzle.puzzle_id} step {step}: {result} exceeds value_limit {puzzle.value_limit}"
            )
        registers[destination] = result
        remaining_targets.discard(result)
    if remaining_targets:
        raise InvalidProgramError(f"{puzzle.puzzle_id}: {len(remaining_targets)} targets never produced")
    return registers


def score_program(puzzle: Puzzle, program: Program) -> int:
    """Instruction count of a valid program; raises ``InvalidProgramError`` otherwise."""
    run_program(puzzle, program)
    return len(program)


def is_valid(puzzle: Puzzle, program: Program) -> bool:
    try:
        run_program(puzzle, program)
    except InvalidProgramError:
        return False
    return True
