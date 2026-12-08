"""Loading Santa 2026 puzzles and reading/writing submissions."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from kego.constants import PATH_DATA

PATH_COMPETITION_DATA = PATH_DATA / "santa" / "santa-2026"
PATH_PUZZLES = PATH_COMPETITION_DATA / "puzzles.csv"
PATH_PRACTICE_PUZZLES = PATH_COMPETITION_DATA / "practice_puzzles.csv"
PATH_SAMPLE_SUBMISSION = PATH_COMPETITION_DATA / "sample_submission.csv"

REGISTERS = 48

Instruction = tuple[str, int, int, int]
Program = list[Instruction]


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int = REGISTERS
    family: str | None = None
    design_tier: str | None = None

    @property
    def lower_bound(self) -> int:
        """Targets not present at the start: each instruction covers at most one new target."""
        return len(set(self.targets) - set(self.starting_values))


def load_puzzles(path: Path = PATH_PUZZLES) -> list[Puzzle]:
    puzzles = []
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            puzzles.append(
                Puzzle(
                    puzzle_id=row["id"],
                    starting_values=tuple(json.loads(row["starting_values"])),
                    targets=tuple(json.loads(row["targets"])),
                    value_limit=int(row["value_limit"]),
                    registers=int(row["registers"]),
                    family=row.get("family"),
                    design_tier=row.get("design_tier"),
                )
            )
    return puzzles


def parse_program(cell: str) -> Program:
    return [
        (operator, int(source_a), int(source_b), int(destination))
        for operator, source_a, source_b, destination in json.loads(cell)
    ]


def format_program(program: Program) -> str:
    return json.dumps([list(instruction) for instruction in program], separators=(",", ":"))


def load_submission(path: Path) -> dict[str, Program]:
    with open(path, newline="") as file:
        return {row["id"]: parse_program(row["program"]) for row in csv.DictReader(file)}


def write_submission(programs: dict[str, Program], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "program"])
        for puzzle_id in sorted(programs):
            writer.writerow([puzzle_id, format_program(programs[puzzle_id])])
    return path
