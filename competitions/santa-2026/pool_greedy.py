"""Greedy construction over a shared value pool, preferring near-miss products.

Targets are built smallest first. Each one is derived as cheaply as the pool allows:

1. already in the pool, or one instruction away (``a op b`` over pool values);
2. two instructions: ``target = x op w`` with ``x`` in the pool and ``w`` one step away;
3. three instructions: ``target = w1 op w2`` with both one step away;
4. otherwise a near-miss product ``A * B ± r`` (or a plain difference ``x ± d``) chosen by an
   estimated cost, whose missing parts are built recursively the same way.

Every value added stays in the pool and can serve later targets.
"""

from __future__ import annotations

from dataclasses import dataclass

from program_builder import Definition, schedule
from puzzles import Program, Puzzle
from value_pool import ValuePool


@dataclass(frozen=True)
class GreedySettings:
    estimate_base: float = 2.0
    estimate_per_bit: float = 0.12


Plan = list[tuple[int, Definition]]


def estimated_cost(pool: ValuePool, value: int, settings: GreedySettings) -> float:
    if value in pool:
        return 0.0
    if value in pool.reachable:
        return 1.0
    return settings.estimate_base + settings.estimate_per_bit * value.bit_length()


def two_step_plan(pool: ValuePool, target: int) -> Plan | None:
    for partner in pool.values:
        for helper, definition in pool.partner_candidates(target, partner):
            if helper in pool.reachable:
                return [(helper, pool.reachable[helper]), (target, definition)]
    return None


def three_step_plan(pool: ValuePool, target: int) -> Plan | None:
    for first in pool.reachable:
        for second, definition in pool.partner_candidates(target, first):
            if second in pool.reachable:
                return [(first, pool.reachable[first]), (second, pool.reachable[second]), (target, definition)]
    return None


def build(pool: ValuePool, target: int, settings: GreedySettings) -> None:
    if target in pool:
        return
    if target in pool.reachable:
        pool.add_reachable(target)
        return
    for plan in (two_step_plan(pool, target), three_step_plan(pool, target)):
        if plan is not None:
            for value, definition in plan:
                pool.add(value, definition)
            return
    build_by_decomposition(pool, target, settings)


def build_by_decomposition(pool: ValuePool, target: int, settings: GreedySettings) -> None:
    """``target = A * B ± r`` or ``target = x ± d``, whichever looks cheapest; build parts recursively."""
    best_cost = float("inf")
    best: tuple[str, int, int, int] | None = None  # (kind, first, second, remainder)
    for partner in pool.values:
        # Additive steps must at least halve the value, otherwise ``target - 1``-style chains recurse forever.
        if target // 2 <= partner < target:
            cost = 1 + estimated_cost(pool, target - partner, settings)
            if cost < best_cost:
                best_cost, best = cost, ("sum", partner, target - partner, 0)
        elif target < partner < 2 * target:
            cost = 1 + estimated_cost(pool, partner - target, settings)
            if cost < best_cost:
                best_cost, best = cost, ("difference", partner, partner - target, 0)
    for factor in [*pool.values, *pool.reachable]:
        if factor < 2 or factor * factor > target:
            continue
        factor_cost = estimated_cost(pool, factor, settings)
        quotient, remainder = divmod(target, factor)
        options = [(quotient, remainder, "+")]
        if remainder and factor * (quotient + 1) <= pool.value_limit:
            options.append((quotient + 1, factor * (quotient + 1) - target, "-"))
        for cofactor, residual, sign in options:
            product = factor * cofactor
            product_cost = 0.0 if product in pool else 1.0 + factor_cost + estimated_cost(pool, cofactor, settings)
            cost = product_cost + (1 + estimated_cost(pool, residual, settings) if residual else 0)
            if cost < best_cost:
                best_cost, best = cost, ("product" + sign, factor, cofactor, residual)
    if best is None:
        half, odd = divmod(target, 2)
        build(pool, half, settings)
        pool.add(2 * half, ("+", half, half))
        if odd:
            build(pool, 1, settings)
            pool.add(target, ("+", 2 * half, 1))
        return
    kind, first, second, residual = best
    if kind in ("sum", "difference"):
        build(pool, second, settings)
        pool.add(target, ("+", first, second) if kind == "sum" else ("-", first, second))
        return
    product = first * second
    if product not in pool:
        build(pool, first, settings)
        build(pool, second, settings)
        pool.add(product, ("*", first, second))
    if residual:
        build(pool, residual, settings)
        pool.add(target, ("+", product, residual) if kind == "product+" else ("-", product, residual))


def build_definitions(puzzle: Puzzle, settings: GreedySettings | None = None) -> ValuePool:
    settings = settings or GreedySettings()
    pool = ValuePool(puzzle.starting_values, puzzle.value_limit)
    for target in sorted(set(puzzle.targets)):
        build(pool, target, settings)
    return pool


def solve(puzzle: Puzzle, settings: GreedySettings | None = None) -> Program:
    return schedule(puzzle, build_definitions(puzzle, settings).definitions)
