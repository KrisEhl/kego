"""kego solutions plugin: Santa 2026 programs, scored by instruction count (lower is better)."""

from __future__ import annotations

import time
from typing import Any

from calculator import score_program
from store import load_set, save

from kego.solutions import SolutionPlugin

PUZZLE_SET = "scored"


class Plugin(SolutionPlugin):
    direction = "minimize"

    def __init__(self) -> None:
        self.puzzles, _ = load_set(PUZZLE_SET)
        self.puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in self.puzzles}

    def load(self) -> dict[str, Any]:
        _, best = load_set(PUZZLE_SET)
        return {puzzle_id: entry["program"] for puzzle_id, entry in best.items()}

    def save(self, solutions: dict[str, Any]) -> None:
        _, best = load_set(PUZZLE_SET)
        for puzzle_id, program in solutions.items():
            if best.get(puzzle_id, {}).get("program") != program:
                best[puzzle_id] = {"solver": "fleet", "program": program, "changed": time.time()}
        save(best, self.puzzles, PUZZLE_SET)

    def score(self, instance_id: str, solution: Any) -> float:
        program = [tuple(instruction) for instruction in solution]
        return float(score_program(self.puzzles_by_id[instance_id], program))  # type: ignore[arg-type]
