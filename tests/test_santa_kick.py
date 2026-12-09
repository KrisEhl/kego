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


def one_step(values: set[int], target: int) -> bool:
    """Whether ``target`` is ``a op b`` for some a, b in ``values``."""
    for a in values:
        for b in values:
            if target in (a + b, a - b, a * b) or (b and a % b == 0 and a // b == target):
                return True
    return False


@pytest.mark.parametrize("shape", ["horner", "factor"])
def test_deep_plans_build_the_target(santa, shape):
    kick = santa["kick"]
    rebuilder = kick.LateralRebuilder(kick.torch.device("cpu"))
    available, limit = {2, 3, 5, 11}, 10**12
    values, costs = rebuilder.neighbourhood(available, limit)
    table = dict(zip(values.tolist(), costs.tolist()))
    two_step = sorted(value for value, cost in table.items() if cost == 2)
    one_steps = sorted(value for value, cost in table.items() if cost == 1)
    if shape == "horner":  # X = (V * 11) + 5 with V two steps away
        target = two_step[-1] * 11 + 5
    else:  # X = A * B - 2 with A, B one step away
        target = one_steps[-1] * one_steps[-2] - 2
    assert target not in table
    plans = rebuilder.deep_plans(target, max_cost=6)
    assert plans
    for cost, leaves, chain in plans:
        derived = [rebuilder.derive(leaf, available) for leaf in leaves]
        assert all(definitions is not None for definitions in derived)
        built = set(available)
        for definitions in derived:
            for value, _ in definitions:
                assert one_step(built, value)
                built.add(value)
        for value in chain:
            assert one_step(built, value)
            built.add(value)
        assert one_step(built, target)
        assert 1 + len({value for definitions in derived for value, _ in definitions} | set(chain)) <= cost


def test_bloom_lookup_finds_every_exact_rebuild(santa):
    kick = santa["kick"]
    rebuilder = kick.LateralRebuilder(kick.torch.device("cpu"))
    available, limit = {2, 3, 5, 11, 13}, 10**9
    values, costs = rebuilder.neighbourhood(available, limit)
    table = dict(zip(values.tolist(), costs.tolist()))
    target = max(value for value, cost in table.items() if cost == 2) + max(v for v, c in table.items() if c == 1)
    assert target not in table
    exact = rebuilder.candidates(target, values, costs, limit, max_cost=9, keep=10**6)
    left_values, left_costs, lookup = rebuilder.bloom_neighbourhood(available, limit, sample=0)
    bloom = rebuilder.candidates(target, left_values, left_costs, limit, max_cost=9, keep=10**6, lookup=lookup)
    near = {value for value, cost in table.items() if cost <= 1}

    def normal(option):  # + and * are commutative: compare them as unordered pairs
        cost, operator, left, right = option
        return (cost, operator, *sorted((left, right))) if operator in "+*" else option

    expected = {normal(option) for option in exact if option[2] in near or option[3] in near}
    assert expected and expected <= {normal(option) for option in bloom}
    plans = rebuilder.deep_plans(target, max_cost=6)
    assert all(
        rebuilder.derive(leaf, available) is not None or leaf not in table for _, leaves, _ in plans for leaf in leaves
    )
