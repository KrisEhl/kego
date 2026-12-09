"""Santa 2026 kick.py: the lateral-rebuild join is exact and kicks keep programs valid."""

import dataclasses
import importlib
import random
from pathlib import Path

import pytest

SANTA = Path(__file__).resolve().parents[1] / "competitions" / "santa-2026"

pytestmark = pytest.mark.torch


@pytest.fixture
def santa(monkeypatch):
    monkeypatch.syspath_prepend(str(SANTA))
    modules = {name: importlib.import_module(name) for name in ("kick", "puzzles", "calculator", "bos_coster")}
    return modules


@pytest.fixture
def toy(santa):
    puzzle = santa["puzzles"].Puzzle(
        puzzle_id="toy", starting_values=(3, 7), targets=(100, 1000, 12345, 98765), value_limit=10**7
    )
    return puzzle, [list(instruction) for instruction in santa["bos_coster"].solve(puzzle)]


def brute_force_costs(available, limit, operators):
    """Values within two steps of ``available`` and their cost, by plain enumeration."""
    costs = {value: 0 for value in available}
    for depth in (1, 2):
        frontier = list(costs)
        for left in frontier:
            for right in frontier:
                for operator in operators:
                    value = operators[operator](left, right)
                    if value is not None and 0 < value <= limit and value not in costs:
                        if depth == 1 or (costs[left] + costs[right] <= 1 and min(costs[left], costs[right]) == 0):
                            costs[value] = depth
    return costs


def test_neighbourhood_and_candidates_are_exact(santa):
    kick = santa["kick"]
    rebuilder = kick.LateralRebuilder(kick.torch.device("cpu"))
    available, limit = {2, 3, 5, 11}, 10**6
    values, costs = rebuilder.neighbourhood(available, limit)
    found = dict(zip(values.tolist(), costs.tolist()))
    operators = {
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b if a > b else None,
        "*": lambda a, b: a * b,
        "/": lambda a, b: a // b if a % b == 0 else None,
    }
    expected = brute_force_costs(available, limit, operators)
    assert found == expected
    # A value outside the two-step set that two two-step values sum to.
    target = min(a + b for a in expected for b in expected if expected[a] == expected[b] == 2 and a + b not in expected)
    rebuilds = rebuilder.candidates(target, values, costs, limit, max_cost=5, keep=1000)
    assert rebuilds and rebuilds[0][0] <= 5
    for cost, operator, left, right in rebuilds:
        assert operators[operator](left, right) == target
        assert cost == 1 + found[left] + found[right]
    assert [cost for cost, *_ in rebuilds] == sorted(cost for cost, *_ in rebuilds)


def test_kick_keeps_the_program_valid(santa, toy):
    kick, calculator = santa["kick"], santa["calculator"]
    puzzle, program = toy
    graph = kick.ValueGraph.from_program(puzzle, program)
    generator = random.Random(3)  # noqa: S311 - a reproducible search, not cryptography
    rebuilder = kick.LateralRebuilder(kick.torch.device("cpu"))
    graph, _, kicked = kick.kick(graph, rebuilder, kicks=3, min_support=2, generator=generator)
    assert kicked > 0
    wide = graph.wide_program()
    wide_puzzle = dataclasses.replace(puzzle, registers=len(wide) + len(puzzle.starting_values))
    assert calculator.score_program(wide_puzzle, [tuple(instruction) for instruction in wide]) == len(graph.order())
