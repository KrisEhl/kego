"""Bos–Coster style backward reduction for building all targets as one shared addition sequence.

Work backwards from the largest still-needed value ``x``:

* if ``x = y + d`` or ``x = y * d`` with both parts already known, define it for one instruction;
* otherwise, if the largest known value below it is ``y >= x / 2``, write ``x = y + (x - y)`` and
  add the difference to the needed set (the classic Bos–Coster step);
* otherwise ``x`` is far above everything else: write ``x = q * y + r`` and add ``q`` and ``r``.

Every value then has a definition from smaller values (or the starting values), which
``schedule`` turns into a forward program with register allocation.
"""

from __future__ import annotations

import bisect

from program_builder import Definition, Definitions, schedule
from puzzles import Program, Puzzle


def _largest_below(sorted_values: list[int], bound: int) -> int | None:
    index = bisect.bisect_left(sorted_values, bound)
    return sorted_values[index - 1] if index > 0 else None


def build_definitions(puzzle: Puzzle) -> Definitions:
    available = set(puzzle.starting_values)
    definitions: Definitions = {}
    needed = sorted(set(puzzle.targets) - available)
    known_sorted = sorted(available | set(needed))
    known = set(known_sorted)

    def require(value: int) -> None:
        if value not in known:
            known.add(value)
            bisect.insort(known_sorted, value)
            bisect.insort(needed, value)

    def define(value: int, definition: Definition) -> None:
        definitions[value] = definition
        for operand in definition[1:]:
            require(operand)

    while needed:
        value = needed.pop()
        if value in available or value in definitions:
            continue
        if value == 1:
            define(1, ("/", puzzle.starting_values[0], puzzle.starting_values[0]))
            continue
        definition = _free_definition(value, known_sorted, known)
        if definition is not None:
            define(value, definition)
            continue
        below = _largest_below(known_sorted, value)
        if below is not None and 2 * below >= value:
            define(value, ("+", below, value - below))
        elif below is not None and below > 1:
            quotient, remainder = divmod(value, below)
            product = quotient * below
            if remainder == 0:
                define(value, ("*", below, quotient))
            else:
                define(value, ("+", product, remainder))
                if product not in available and product not in definitions:
                    define(product, ("*", below, quotient))
        else:
            half, odd = divmod(value, 2)
            if odd:
                define(value, ("+", value - 1, 1))
            else:
                define(value, ("+", half, half))
    return definitions


def _free_definition(value: int, known_sorted: list[int], known: set[int]) -> Definition | None:
    """``value`` as a sum or product of two already-known values, if one exists."""
    stop = bisect.bisect_left(known_sorted, value)
    for operand in known_sorted[:stop]:
        difference = value - operand
        if difference < operand:
            break
        if difference in known:
            return ("+", difference, operand)
    for operand in known_sorted[:stop]:
        if operand > 1 and operand * operand > value:
            break
        if operand > 1 and value % operand == 0 and value // operand in known:
            return ("*", value // operand, operand)
    return None


def solve(puzzle: Puzzle) -> Program:
    return schedule(puzzle, build_definitions(puzzle))
