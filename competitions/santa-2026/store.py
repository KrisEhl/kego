"""The best program found so far for every puzzle, shared by all solvers and the engine.

Stored in ``outputs/best_<puzzle set>.json`` as
``{puzzle_id: {"solver": ..., "program": [...], "changed": unix time}}``;
the scored set is seeded from the sample submission. ``frontier`` holds the same puzzles as
``scored`` in a separate store that may also take public programs (``seed_frontier.py``), so
``scored`` keeps measuring our own search alone. Every program is replayed by the validator
before it is saved, and the submission CSV is rewritten from the store.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from calculator import score_program
from puzzles import (
    PATH_PRACTICE_PUZZLES,
    PATH_PUZZLES,
    PATH_SAMPLE_SUBMISSION,
    Program,
    Puzzle,
    load_puzzles,
    load_submission,
    write_submission,
)

PATH_OUTPUTS = Path(__file__).parent / "outputs"
PUZZLE_SETS = {"scored": PATH_PUZZLES, "frontier": PATH_PUZZLES, "practice": PATH_PRACTICE_PUZZLES}

BestPrograms = dict[str, dict]


def path_best(puzzle_set: str) -> Path:
    return PATH_OUTPUTS / f"best_{puzzle_set}.json"


def load_set(puzzle_set: str) -> tuple[list[Puzzle], BestPrograms]:
    puzzles = load_puzzles(PUZZLE_SETS[puzzle_set])
    path = path_best(puzzle_set)
    if path.exists():
        return puzzles, json.loads(path.read_text())
    best: BestPrograms = {}
    if puzzle_set == "scored":
        for puzzle_id, program in load_submission(PATH_SAMPLE_SUBMISSION).items():
            best[puzzle_id] = {"solver": "sample", "program": [list(instruction) for instruction in program]}
    return puzzles, best


def total_score(best: BestPrograms) -> int:
    return sum(len(entry["program"]) for entry in best.values())


def offer(best: BestPrograms, puzzle: Puzzle, program: Program, solver: str) -> bool:
    """Keep ``program`` if it is valid and shorter than the stored one; return whether it was kept."""
    current = best.get(puzzle.puzzle_id)
    if current is not None and len(program) >= len(current["program"]):
        return False
    score_program(puzzle, program)
    best[puzzle.puzzle_id] = {
        "solver": solver,
        "program": [list(instruction) for instruction in program],
        "changed": time.time(),
    }
    return True


def save(best: BestPrograms, puzzles: list[Puzzle], puzzle_set: str) -> None:
    """Re-validate everything, write the store and, when complete, the submission CSV."""
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    programs: dict[str, Program] = {
        puzzle_id: [(operator, left, right, destination) for operator, left, right, destination in entry["program"]]
        for puzzle_id, entry in best.items()
    }
    for puzzle_id, program in programs.items():
        score_program(puzzles_by_id[puzzle_id], program)
    PATH_OUTPUTS.mkdir(parents=True, exist_ok=True)
    path_best(puzzle_set).write_text(json.dumps(best))
    if len(programs) == len(puzzles):
        path_submission = write_submission(programs, PATH_OUTPUTS / f"submission_{puzzle_set}.csv")
        print(f"wrote {path_submission} ({total_score(best)})")
