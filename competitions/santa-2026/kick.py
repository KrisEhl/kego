"""GPU lateral rebuilds for long programs: inside the engine's walk, and as kicks before it.

The walk converges on long programs: no move it knows shortens them. A *lateral rebuild* replaces a
value X, and the values only X needs, by ``X = A op B`` where A and B are each at most two
instructions from the rest of the set. The two-step set holds ~1e8 values, so for most X some pair
works in at most five instructions. The join over ~1e8 x 6 partner candidates runs on the GPU
(torch: sort + searchsorted), in ``rebuild_server.py`` for the engine's walk (``--gpu-walk-share``)
and in this process for kicks (``--kicks``) applied before the walk.

On 64 long programs with 60 s walks: plain walk 17 saved; GPU moves at 30% of the walk 36 and 38;
at 50% 32; 15 kicks before the walk 18 (and kicks plus GPU moves 17). So the default is GPU moves
in the walk and no kicks.

uv run --extra gpu python kick.py --seconds 60 --gpu-walk-share 0.3 --min-length 150
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch
from calculator import InvalidProgramError, apply_operator
from improve import PATH_BINARY, build_engine
from puzzles import Puzzle
from store import PATH_OUTPUTS, load_set, offer, save, total_score

OPERATORS = ("+", "-", "*", "/")
Definition = tuple[str, int, int]
# Values (and sums of two) must fit in int64 on the GPU.
LARGEST_GPU_LIMIT = 2**62
# Candidate rows of the join processed per GPU chunk.
JOIN_CHUNK = 1 << 24


@dataclass
class ValueGraph:
    """A program as values and one definition each (``value = left op right``)."""

    puzzle: Puzzle
    definitions: dict[int, Definition] = field(default_factory=dict)

    @classmethod
    def from_program(cls, puzzle: Puzzle, program: list) -> ValueGraph:
        registers: list[int | None] = [None] * puzzle.registers
        for index, value in enumerate(puzzle.starting_values):
            registers[index] = value
        graph = cls(puzzle)
        for operator, left, right, destination in program:
            value_left, value_right = registers[left], registers[right]
            assert value_left is not None and value_right is not None, "the stored program is valid"
            value = apply_operator(operator, value_left, value_right)
            assert value is not None, "the stored program is valid"
            graph.definitions.setdefault(value, (operator, value_left, value_right))
            registers[destination] = value
        graph.prune()
        return graph

    @property
    def starts(self) -> set[int]:
        return set(self.puzzle.starting_values)

    def order(self) -> list[int]:
        """Values the targets need, in dependency order."""
        starts, seen, ordered = self.starts, set(), []
        for target in self.puzzle.targets:
            stack = [(target, False)]
            while stack:
                value, expanded = stack.pop()
                if expanded:
                    ordered.append(value)
                    continue
                if value in starts or value in seen:
                    continue
                seen.add(value)
                stack.append((value, True))
                _, left, right = self.definitions[value]
                stack.extend([(right, False), (left, False)])
        return ordered

    def prune(self) -> None:
        needed = set(self.order())
        self.definitions = {value: d for value, d in self.definitions.items() if value in needed}

    def readers(self) -> dict[int, set[int]]:
        readers: dict[int, set[int]] = {}
        for value, (_, left, right) in self.definitions.items():
            readers.setdefault(left, set()).add(value)
            readers.setdefault(right, set()).add(value)
        return readers

    def support(self, value: int, readers: dict[int, set[int]]) -> set[int]:
        """``value`` plus the non-target values only it (transitively) needs."""
        starts, targets = self.starts, set(self.puzzle.targets)
        support, stack = {value}, [value]
        while stack:
            _, left, right = self.definitions[stack.pop()]
            for operand in (left, right):
                if operand in support or operand in starts or operand in targets or operand not in self.definitions:
                    continue
                if readers[operand] <= support:
                    support.add(operand)
                    stack.append(operand)
        return support

    def downstream(self, value: int, readers: dict[int, set[int]]) -> set[int]:
        result, stack = set(), [value]
        while stack:
            for reader in readers.get(stack.pop(), ()):
                if reader not in result:
                    result.add(reader)
                    stack.append(reader)
        return result

    def wide_program(self) -> list[list]:
        """The program with one register per value (the engine fits it into the real registers)."""
        slots = {value: index for index, value in enumerate(self.puzzle.starting_values)}
        program = []
        for value in self.order():
            operator, left, right = self.definitions[value]
            program.append([operator, slots[left], slots[right], len(slots)])
            slots[value] = len(slots)
        return program


BLOOM_BITS = 29
BLOOM_SIZE = 1 << BLOOM_BITS
# Odd 63-bit multipliers for multiplicative hashing (the product wraps in int64).
BLOOM_MULTIPLIERS = (0x5E3779B97F4A7C15, 0x2545F4914F6CDD1D)


def _bloom_slots(values: torch.Tensor, multiplier: int) -> torch.Tensor:
    """Bloom filter slots of ``values``: the top bits of a multiplicative hash."""
    return ((values * multiplier) >> (63 - BLOOM_BITS)) & (BLOOM_SIZE - 1)


class LateralRebuilder:
    """GPU join: the cheapest ways to write X = A op B with A, B at most two steps from a value set."""

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def _tensor(self, values) -> torch.Tensor:
        return torch.tensor(sorted(values), dtype=torch.int64, device=self.device)

    def _combine(self, left: torch.Tensor, right: torch.Tensor, limit: int) -> torch.Tensor:
        """All valid ``l op r`` (both orders for - and /) over the outer product, as a flat tensor."""
        a = left[:, None].expand(-1, right.numel())
        b = right[None, :].expand(left.numel(), -1)
        results = [a + b]  # sums of values <= limit < 2^62 do not overflow
        results.append(torch.where(a > b, a - b, b - a))
        safe_b = torch.where(b > 0, b, torch.ones_like(b))
        product_ok = a <= torch.div(limit, safe_b, rounding_mode="floor")
        results.append(torch.where(product_ok, a * b, torch.zeros_like(a)))
        safe_a = torch.where(a > 0, a, torch.ones_like(a))
        results.append(torch.where((b > 0) & (a % safe_b == 0), torch.div(a, safe_b, rounding_mode="floor"), 0))
        results.append(torch.where((a > 0) & (b % safe_a == 0), torch.div(b, safe_a, rounding_mode="floor"), 0))
        flat = torch.cat([result.reshape(-1) for result in results])
        return flat[(flat > 0) & (flat <= limit)]

    def neighbourhood(self, available: set[int], limit: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sorted unique values within two steps of ``available`` and their cost (0, 1 or 2)."""
        base = self._tensor(available)
        one_step = torch.unique(self._combine(base, base, limit))
        self.base, self.one_step, self.limit = base, one_step, limit
        # One sort over base, one-step and the raw two-step values (the stable sort keeps each value's
        # cheapest copy first): cheaper than deduplicating the two-step chunks on their own first.
        rows = max(1, (1 << 27) // max(1, 5 * one_step.numel()))
        parts = [base, one_step] + [
            self._combine(base[start : start + rows], one_step, limit) for start in range(0, base.numel(), rows)
        ]
        values = torch.cat(parts)
        costs = torch.cat([torch.full_like(part, min(index, 2), dtype=torch.int8) for index, part in enumerate(parts)])
        values, order = torch.sort(values, stable=True)
        costs = costs[order]
        first = torch.ones_like(values, dtype=torch.bool)
        first[1:] = values[1:] != values[:-1]
        values, costs = values[first], costs[first]
        self.near, self.near_costs = values[costs <= 1], costs[costs <= 1]

        def lookup(partner: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            index = torch.searchsorted(values, partner).clamp(max=values.numel() - 1)
            return values[index] == partner, costs[index].to(torch.int16)

        self.lookup = lookup
        return values, costs

    def bloom_neighbourhood(
        self, available: set[int], limit: int, sample: int
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]:
        """Like ``neighbourhood`` without sorting the two-step values: they go into a Bloom filter.

        Returns the join's left operands (every value at most one step away and about ``sample``
        random two-step values, cheapest cost not guaranteed for those) and a partner lookup: exact
        for values at most one step away, Bloom (cost 2, rare false hits) for the rest."""
        base = self._tensor(available)
        one_step = torch.unique(self._combine(base, base, limit))
        self.base, self.one_step, self.limit = base, one_step, limit
        near = torch.cat([base, one_step])
        near_costs = torch.cat([torch.zeros_like(base, dtype=torch.int8), torch.ones_like(one_step, dtype=torch.int8)])
        near, order = torch.sort(near, stable=True)
        near_costs = near_costs[order]
        first = torch.ones_like(near, dtype=torch.bool)
        first[1:] = near[1:] != near[:-1]
        near, near_costs = near[first], near_costs[first]
        if getattr(self, "bloom", None) is None:
            self.bloom = torch.zeros(BLOOM_SIZE, dtype=torch.bool, device=self.device)
        else:
            self.bloom.zero_()
        samples = []
        rows = max(1, (1 << 27) // max(1, 5 * one_step.numel()))
        for start in range(0, base.numel(), rows):
            raw = self._combine(base[start : start + rows], one_step, limit)
            for multiplier in BLOOM_MULTIPLIERS:
                self.bloom[_bloom_slots(raw, multiplier)] = True
            wanted = sample * min(rows, base.numel() - start) // max(1, base.numel())
            if wanted and raw.numel():
                samples.append(raw[torch.randint(raw.numel(), (wanted,), device=self.device)])
        far = torch.cat(samples) if samples else near[:0]
        left_values = torch.cat([near, far])
        left_costs = torch.cat([near_costs, torch.full_like(far, 2, dtype=torch.int8)])
        bloom = self.bloom

        def lookup(partner: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            index = torch.searchsorted(near, partner).clamp(max=near.numel() - 1)
            exact = near[index] == partner
            in_bloom = torch.ones_like(exact)
            for multiplier in BLOOM_MULTIPLIERS:
                in_bloom &= bloom[_bloom_slots(partner, multiplier)]
            in_bloom &= partner > 0
            cost = torch.where(exact, near_costs[index].to(torch.int16), torch.full_like(partner, 2, dtype=torch.int16))
            return exact | in_bloom, cost

        self.near, self.near_costs, self.lookup = near, near_costs, lookup
        return left_values, left_costs, lookup

    def candidates(
        self,
        target: int,
        values: torch.Tensor,
        costs: torch.Tensor,
        limit: int,
        max_cost: int,
        keep: int,
        sample: int = 0,
        lookup: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> list[tuple[int, str, int, int]]:
        """Rebuilds ``(cost, op, left, right)`` of ``target`` with cost <= max_cost, cheapest first,
        at most ``keep`` per cost level (a random sample).

        ``sample``: pair every value at most one step away, but only about this many random two-step
        values, as the left operand A (0: all); B is still looked up in the whole set. A target's
        five-instruction rebuilds usually come in many pairs, so the sample finds most of them.

        ``lookup``: partner -> (found, cost); by default an exact search of ``values``. A Bloom
        lookup (``bloom_neighbourhood``) may report false partners, which ``derive`` then rejects."""
        if lookup is None:

            def lookup(partner: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                index = torch.searchsorted(values, partner).clamp(max=values.numel() - 1)
                return values[index] == partner, costs[index].to(torch.int16)

        found: dict[int, list[tuple[str, int, int]]] = {}
        left_values, left_costs = values, costs
        far = torch.nonzero(costs == 2).flatten()
        if sample and far.numel() > sample:
            rows = torch.cat(
                [torch.nonzero(costs <= 1).flatten(), far[torch.randperm(far.numel(), device=far.device)[:sample]]]
            )
            left_values, left_costs = values[rows], costs[rows]
        for start in range(0, left_values.numel(), JOIN_CHUNK):
            a = left_values[start : start + JOIN_CHUNK]
            cost_a = left_costs[start : start + JOIN_CHUNK].to(torch.int16)
            safe_a = torch.where(a > 0, a, torch.ones_like(a))
            forms = (
                # (operator, partner b, valid, (left, right) as "ab" or "ba")
                ("+", target - a, a < target, "ab"),
                ("-", a - target, a > target, "ab"),
                ("-", target + a, a <= limit - target, "ba"),
                ("*", torch.div(target, safe_a, rounding_mode="floor"), (a > 1) & (target % safe_a == 0), "ab"),
                ("/", torch.div(a, target, rounding_mode="floor"), (a > target) & (a % target == 0), "ab"),
                ("/", a * target, a <= limit // target, "ba"),
            )
            for operator, partner, valid, layout in forms:
                partner = torch.where(valid, partner, torch.zeros_like(partner))
                found_partner, partner_cost = lookup(partner)
                hit = valid & found_partner & (partner != target) & (a != target)
                total = 1 + cost_a + partner_cost
                hit &= total <= max_cost
                if not bool(hit.any()):
                    continue
                for level in torch.unique(total[hit]).tolist():
                    rows = torch.nonzero(hit & (total == level)).flatten()
                    if rows.numel() > keep:
                        rows = rows[torch.randperm(rows.numel(), device=rows.device)[:keep]]
                    lefts, rights = a[rows].tolist(), partner[rows].tolist()
                    pairs = zip(lefts, rights) if layout == "ab" else zip(rights, lefts)
                    found.setdefault(level, []).extend((operator, left, right) for left, right in pairs)
        return [(level, *rebuild) for level in sorted(found) for rebuild in found[level]]

    def deep_plans(self, target: int, max_cost: int, keep: int = 8) -> list[tuple[int, list[int], list[int]]]:
        """Rebuilds of ``target`` in shapes the two-step join cannot see, as ``(cost, leaves, chain)``:
        the ``leaves`` are table values (two steps at most) still to derive, the ``chain`` the new
        values above them in order (``target`` excluded). Uses the last neighbourhood (either kind).

        * Horner: ``X = W op a``, ``W = V op b`` with ``a, b`` in the set and V at most two steps away.
        * Factor offset: ``X = P +- a`` (or ``a - P``) with ``P = A * B``, A and B one step away.
          The join misses these: P is three steps from the set.
        """
        base, limit = self.base, self.limit
        plans: list[tuple[int, list[int], list[int]]] = []
        if base.numel() == 0 or max_cost < 3:
            return plans

        # Horner: W from X and a, then V from W and b.
        for _, w, valid_w, _ in self._partners(target, base):
            valid_w = valid_w & (w > 0) & (w <= limit) & (w != target)
            w_values = torch.unique(w[valid_w])
            if w_values.numel() == 0:
                continue
            for _, v, valid_v, _ in self._partners_of(w_values[:, None], base[None, :]):
                valid_v = valid_v & (v > 0) & (v <= limit)
                v_flat = torch.where(valid_v, v, torch.zeros_like(v)).reshape(-1)
                found, v_cost = self.lookup(v_flat)
                total = v_cost + 2
                hit = found & valid_v.reshape(-1) & (v_cost >= 1) & (total <= max_cost)
                rows = torch.nonzero(hit).flatten()
                if rows.numel() == 0:
                    continue
                rows = rows[torch.argsort(total[rows])][:keep]
                columns = base.numel()
                for row, cost in zip(rows.tolist(), total[rows].tolist()):
                    plans.append((cost, [int(v_flat[row])], [int(w_values[row // columns])]))
        # Factor offset: P = X - a, X + a or a - X, and P = A * B with A, B at most one step away.
        near, near_costs = self.near, self.near_costs.to(torch.int16)
        divisors_mask = near > 1
        divisors, divisor_costs = near[divisors_mask], near_costs[divisors_mask]
        products = torch.unique(torch.cat([target - base, target + base, base - target]))
        products = products[(products > 1) & (products <= limit) & (products != target)]
        chunk = max(1, (1 << 24) // max(1, divisors.numel()))
        for start in range(0, products.numel(), chunk):
            block = products[start : start + chunk]
            divides = (block[:, None] % divisors[None, :] == 0) & (
                divisors[None, :] * divisors[None, :] <= block[:, None]
            )
            pairs = torch.nonzero(divides)
            if pairs.numel() == 0:
                continue
            product, divisor = block[pairs[:, 0]], divisors[pairs[:, 1]]
            quotient = torch.div(product, divisor, rounding_mode="floor")
            index = torch.searchsorted(near, quotient).clamp(max=near.numel() - 1)
            found = near[index] == quotient
            total = 2 + divisor_costs[pairs[:, 1]] + near_costs[index]
            hit = found & (total <= max_cost) & (total >= 3)
            rows = torch.nonzero(hit).flatten()
            rows = rows[torch.argsort(total[rows])][:keep]
            for row in rows.tolist():
                p_value, a_value, b_value = int(product[row]), int(divisor[row]), int(quotient[row])
                plans.append((int(total[row]), [a_value, b_value], [p_value]))
        plans.sort(key=lambda plan: plan[0])
        return plans

    def _partners_of(self, value: torch.Tensor, a: torch.Tensor) -> list[tuple[str, torch.Tensor, torch.Tensor, bool]]:
        """``_partners`` for a tensor of values (broadcast against ``a``)."""
        limit = self.limit
        safe_a = torch.where(a > 0, a, torch.ones_like(a))
        safe_value = torch.where(value > 0, value, torch.ones_like(value))
        return [
            ("+", value - a, a < value, False),
            ("-", a - value, a > value, False),
            ("-", value + a, a <= limit - value, True),
            ("*", torch.div(value, safe_a, rounding_mode="floor"), (a > 1) & (value % safe_a == 0), False),
            ("/", torch.div(a, safe_value, rounding_mode="floor"), (a > value) & (a % safe_value == 0), False),
            ("/", a * value, a <= torch.div(limit, safe_value, rounding_mode="floor"), True),
        ]

    def _partners(self, value: int, a: torch.Tensor) -> list[tuple[str, torch.Tensor, torch.Tensor, bool]]:
        """For each operator form, the partner b with ``value = a op b`` (``swapped``: ``b op a``)."""
        limit = self.limit
        safe_a = torch.where(a > 0, a, torch.ones_like(a))
        return [
            ("+", value - a, a < value, False),
            ("-", a - value, a > value, False),
            ("-", value + a, a <= limit - value, True),
            ("*", torch.div(value, safe_a, rounding_mode="floor"), (a > 1) & (value % safe_a == 0), False),
            ("/", torch.div(a, value, rounding_mode="floor"), (a > value) & (a % value == 0), False),
            ("/", a * value, a <= limit // value, True),
        ]

    def _definition_from(self, value: int, a: torch.Tensor, b: torch.Tensor) -> Definition | None:
        """A definition ``value = x op y`` with x in ``a`` and y in the sorted tensor ``b``.

        All six operator forms are checked in one pass, so the GPU is waited on once."""
        if b.numel() == 0:
            return None
        forms = self._partners(value, a)
        partners = torch.stack(
            [torch.where(valid, partner, torch.zeros_like(partner)) for _, partner, valid, _ in forms]
        )
        valid = torch.stack([valid for _, _, valid, _ in forms])
        index = torch.searchsorted(b, partners.reshape(-1)).clamp(max=b.numel() - 1).reshape(partners.shape)
        hits = torch.nonzero(valid & (b[index] == partners))
        if hits.numel() == 0:
            return None
        form, row = (int(v) for v in hits[0].tolist())
        operator, _, _, swapped = forms[form]
        left, right = int(a[row]), int(partners[form, row])
        return (operator, right, left) if swapped else (operator, left, right)

    def derive(self, value: int, available: set[int]) -> list[tuple[int, Definition]] | None:
        """New definitions (at most two) that make ``value`` available, from the last neighbourhood."""
        if value in available:
            return []
        definition = self._definition_from(value, self.base, self.base)
        if definition is not None:
            return [(value, definition)]
        definition = self._definition_from(value, self.base, self.one_step)
        if definition is None:
            return None
        operator, left, right = definition
        middle = right if left in available else left
        middle_definition = self._definition_from(middle, self.base, self.base)
        if middle_definition is None:
            return None
        return [(middle, middle_definition), (value, definition)]


def kick(
    graph: ValueGraph, rebuilder: LateralRebuilder, kicks: int, min_support: int, generator: random.Random
) -> tuple[ValueGraph, int, int]:
    """Apply rebuilds that save, plus up to ``kicks`` random equal-cost ones; returns (graph, saved, kicked)."""
    limit = graph.puzzle.value_limit
    saved = kicked = 0
    tried: set[int] = set()
    while True:
        readers = graph.readers()
        candidates = [
            (len(support), value)
            for value in graph.definitions
            if value not in tried and len(support := graph.support(value, readers)) >= min_support
        ]
        generator.shuffle(candidates)
        applied = False
        for support_size, value in candidates:
            tried.add(value)
            if kicked >= kicks and support_size <= 5:
                continue  # only a saving is still wanted, and five instructions is the usual cost
            support = graph.support(value, readers)
            downstream = graph.downstream(value, readers)
            available = graph.starts | (set(graph.definitions) - support - downstream)
            values, costs = rebuilder.neighbourhood(available, limit)
            max_cost = support_size if kicked < kicks else support_size - 1
            options = rebuilder.candidates(value, values, costs, limit, max_cost, keep=64)
            if not options:
                continue
            best_cost = options[0][0]
            cheapest = [option for option in options if option[0] == best_cost]
            for cost, operator, left, right in generator.sample(cheapest, min(8, len(cheapest))):
                new_left = rebuilder.derive(left, available)
                new_right = rebuilder.derive(right, available)
                if new_left is None or new_right is None:
                    continue
                for removed in support:
                    del graph.definitions[removed]
                for new_value, definition in [*new_left, *new_right, (value, (operator, left, right))]:
                    graph.definitions.setdefault(new_value, definition)
                graph.prune()
                if cost < support_size:
                    saved += support_size - cost
                    tried.clear()
                else:
                    kicked += 1
                applied = True
                break
            if applied:
                break
        if not applied:
            return graph, saved, kicked


def task_line(puzzle: Puzzle, program: list, seed_program: list | None) -> str:
    """An engine task; without a seed program the walk starts from ``program`` itself."""
    task = {
        "id": puzzle.puzzle_id,
        "starting_values": list(puzzle.starting_values),
        "targets": list(puzzle.targets),
        "value_limit": puzzle.value_limit,
        "registers": puzzle.registers,
        "program": program,
    }
    if seed_program is not None:
        task["seed_program"] = seed_program
    return json.dumps(task)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=60.0, help="engine walk per kicked program")
    parser.add_argument(
        "--kicks", type=int, default=0, help="equal-cost rebuilds per program and round (0: walk the stored program)"
    )
    parser.add_argument("--min-length", type=int, default=150, help="only programs at least this long")
    parser.add_argument("--min-support", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0, help="engine threads (0: all cores)")
    parser.add_argument("--limit", type=int, default=0, help="at most this many puzzles (0: all)")
    parser.add_argument("--chunks", type=int, default=4, help="kick the next chunk while the engine walks one")
    parser.add_argument(
        "--fresh-hours", type=float, default=0, help="walk only programs changed this recently (0: all; none: all)"
    )
    parser.add_argument("--gpu-deep", action="store_true", help="GPU moves also try Horner and factor-offset shapes")
    parser.add_argument("--gpu-bloom", action="store_true", help="GPU moves look two-step values up in a Bloom filter")
    parser.add_argument("--store", choices=["scored", "frontier"], default="scored", help="which store to improve")
    parser.add_argument("--workers-per-device", type=int, default=3, help="concurrent kicks per GPU")
    parser.add_argument(
        "--gpu-sample", type=int, default=0, help="two-step values per in-walk GPU request, about (0: all)"
    )
    parser.add_argument("--variants", type=int, default=1, help="kicked versions per program; the shortest is walked")
    parser.add_argument(
        "--gpu-walk-share", type=float, default=0.3, help="share of the walk spent on GPU rebuild moves (0: none)"
    )
    arguments, engine_flags = parser.parse_known_args()  # the rest goes to the engine

    build_engine()
    puzzles, best = load_set(arguments.store)
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    selected = [
        puzzle
        for puzzle in puzzles
        if puzzle.puzzle_id in best
        and len(best[puzzle.puzzle_id]["program"]) >= arguments.min_length
        and puzzle.value_limit <= LARGEST_GPU_LIMIT
    ]
    random.Random(arguments.seed).shuffle(selected)
    if arguments.fresh_hours:
        since = time.time() - 3600 * arguments.fresh_hours
        fresh = [puzzle for puzzle in selected if best[puzzle.puzzle_id].get("changed", 0) >= since]
        print(f"{len(fresh)} of {len(selected)} programs changed in the last {arguments.fresh_hours} h", flush=True)
        selected = fresh or selected
    if arguments.limit:
        selected = selected[: arguments.limit]
    devices = (
        [torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count())]
        if torch.cuda.is_available()
        else [torch.device("cpu")]
    )
    print(
        f"current best {total_score(best)}; kicking {len(selected)} programs on {', '.join(map(str, devices))}",
        flush=True,
    )

    def kick_one(index_and_puzzle: tuple[int, Puzzle]) -> tuple[Puzzle, list | None, int, int]:
        index, puzzle = index_and_puzzle
        if arguments.kicks == 0:
            return puzzle, None, 0, 0  # walk the stored program itself
        rebuilder = LateralRebuilder(devices[index % len(devices)])
        generator = random.Random(arguments.seed * 1_000_003 + index)
        variants = []
        for _ in range(arguments.variants):
            graph = ValueGraph.from_program(puzzle, best[puzzle.puzzle_id]["program"])
            variants.append(kick(graph, rebuilder, arguments.kicks, arguments.min_support, generator))
        graph, saved, kicked = min(variants, key=lambda variant: len(variant[0].definitions))
        return puzzle, graph.wide_program(), saved, kicked

    def launch(kicked_programs: list, chunk: int) -> tuple[subprocess.Popen, Path]:
        """Start the engine on one kicked chunk; it walks while the GPUs kick the next chunk."""
        PATH_OUTPUTS.mkdir(parents=True, exist_ok=True)
        path_tasks = PATH_OUTPUTS / f"kick_tasks_seed{arguments.seed}_{chunk}.jsonl"
        path_results = PATH_OUTPUTS / f"kick_results_seed{arguments.seed}_{chunk}.jsonl"
        with open(path_tasks, "w") as handle:
            for puzzle, seed_program, _, _ in kicked_programs:
                handle.write(task_line(puzzle, best[puzzle.puzzle_id]["program"], seed_program) + "\n")
        command = [str(PATH_BINARY), "--input", str(path_tasks), "--output", str(path_results)]
        command += ["--seconds", str(arguments.seconds), "--seed", str(arguments.seed)]
        command += ["--threads", str(arguments.threads), *engine_flags]
        if arguments.kicks > 0:
            command += ["--walk-from-seed", "true"]
        if server is not None:
            command += ["--gpu-socket", str(path_socket), "--gpu-share", str(arguments.gpu_walk_share)]
        return subprocess.Popen(command), path_results

    def finish(engine: subprocess.Popen, path_results: Path) -> tuple[int, int]:
        engine.wait()
        kept = rejected = 0
        if path_results.exists():
            for line in open(path_results):
                result = json.loads(line)
                program = [tuple(instruction) for instruction in result["program"]]
                try:
                    kept += offer(best, puzzles_by_id[result["id"]], program, "kick")  # type: ignore[arg-type]
                except InvalidProgramError as error:
                    rejected += 1
                    print(f"rejected {result['id']}: {error}")
        return kept, rejected

    server = None
    path_socket = Path(f"/tmp/kego-rebuild-{os.getpid()}.sock")
    if arguments.gpu_walk_share > 0:
        server_command = [
            sys.executable,
            str(Path(__file__).parent / "rebuild_server.py"),
            "--socket",
            str(path_socket),
        ]
        server_command += [
            "--workers-per-device",
            str(arguments.workers_per_device),
            "--sample",
            str(arguments.gpu_sample),
        ]
        server_command += ["--deep"] * arguments.gpu_deep + ["--bloom"] * arguments.gpu_bloom
        server = subprocess.Popen(server_command)
        while not path_socket.exists():
            time.sleep(0.2)
    chunk_size = -(-len(selected) // max(1, arguments.chunks))
    chunks = [list(enumerate(selected))[start : start + chunk_size] for start in range(0, len(selected), chunk_size)]
    running = None
    kept = rejected = 0
    with ThreadPoolExecutor(len(devices) * arguments.workers_per_device) as pool:
        for chunk, members in enumerate(chunks):
            started = time.monotonic()
            kicked_programs = list(pool.map(kick_one, members))
            saved = sum(result[2] for result in kicked_programs)
            kicks = sum(result[3] for result in kicked_programs)
            print(
                f"chunk {chunk + 1}/{len(chunks)}: {kicks} equal-cost kicks, {saved} saved before fitting, "
                f"{time.monotonic() - started:.0f} s kicking",
                flush=True,
            )
            if running is not None:
                chunk_kept, chunk_rejected = finish(*running)
                kept, rejected = kept + chunk_kept, rejected + chunk_rejected
            running = launch(kicked_programs, chunk)
    if running is not None:
        chunk_kept, chunk_rejected = finish(*running)
        kept, rejected = kept + chunk_kept, rejected + chunk_rejected
    if server is not None:
        server.terminate()
        server.wait()
        path_socket.unlink(missing_ok=True)
    save(best, puzzles, arguments.store)
    print(f"kick round: kept {kept}, rejected {rejected}; new best {total_score(best)}", flush=True)


if __name__ == "__main__":
    main()
