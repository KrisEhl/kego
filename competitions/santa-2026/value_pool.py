"""A growing pool of computed values plus the table of everything one more instruction can reach."""

from __future__ import annotations

from program_builder import Definition, Definitions


class ValuePool:
    """Values available so far, how each was built, and all ``a op b`` results over pool pairs.

    ``reachable`` maps every value one instruction away from the pool (not already in it) to one
    definition, and is updated incrementally as values are added, so "is ``v`` one step away?" is a
    dictionary lookup.
    """

    def __init__(self, starting_values: tuple[int, ...], value_limit: int) -> None:
        self.value_limit = value_limit
        self.values: list[int] = []
        self.value_set: set[int] = set()
        self.definitions: Definitions = {}
        self.reachable: dict[int, Definition] = {}
        for value in starting_values:
            self._insert(value)

    def __contains__(self, value: int) -> bool:
        return value in self.value_set

    def add(self, value: int, definition: Definition) -> None:
        if value in self.value_set:
            return
        self.definitions[value] = definition
        self._insert(value)

    def add_reachable(self, value: int) -> None:
        """Add a value that is one instruction away, using its recorded definition."""
        self.add(value, self.reachable[value])

    def _insert(self, value: int) -> None:
        if value in self.value_set:
            return
        self.values.append(value)
        self.value_set.add(value)
        self.reachable.pop(value, None)
        for other in self.values:
            for result, definition in self._results(value, other):
                if result not in self.value_set and result not in self.reachable:
                    self.reachable[result] = definition

    def _results(self, value: int, other: int) -> list[tuple[int, Definition]]:
        results: list[tuple[int, Definition]] = [(value + other, ("+", value, other))]
        product = value * other
        if product <= self.value_limit:
            results.append((product, ("*", value, other)))
        if value > other:
            results.append((value - other, ("-", value, other)))
            if value % other == 0:
                results.append((value // other, ("/", value, other)))
        elif other > value:
            results.append((other - value, ("-", other, value)))
            if other % value == 0:
                results.append((other // value, ("/", other, value)))
        else:
            results.append((1, ("/", value, value)))
        return [(result, definition) for result, definition in results if result <= self.value_limit]

    def partner_candidates(self, target: int, partner: int) -> list[tuple[int, Definition]]:
        """Values ``w`` with ``target = partner op w`` or ``target = w op partner``, and that instruction."""
        candidates: list[tuple[int, Definition]] = []
        if target > partner:
            candidates.append((target - partner, ("+", partner, target - partner)))
        candidates.append((target + partner, ("-", target + partner, partner)))
        if partner > target:
            candidates.append((partner - target, ("-", partner, partner - target)))
        if partner > 1 and target % partner == 0:
            candidates.append((target // partner, ("*", partner, target // partner)))
        if target * partner <= self.value_limit:
            candidates.append((target * partner, ("/", target * partner, partner)))
        if partner % target == 0 and partner > target:
            candidates.append((partner // target, ("/", partner, partner // target)))
        return [(value, definition) for value, definition in candidates if 0 < value <= self.value_limit]
