"""The best program found so far for every puzzle, shared by all solvers and the engine.

Stored in ``outputs/best_<puzzle set>.json`` as
``{puzzle_id: {"solver": ..., "program": [...], "changed": unix time}}``;
the scored set is seeded from the sample submission. ``frontier`` holds the same puzzles as
``scored`` in a separate store that may also take public programs (``seed_frontier.py``), so
``scored`` keeps measuring our own search alone. Every program is replayed by the validator
before it is saved, and the submission CSV is rewritten from the store.

Several processes share one store (crunch, kick, merge_stores.py), each holding an in-memory
copy for a long time. ``save`` therefore takes a lock, folds in any shorter program already on
disk and writes atomically, so a late writer never discards another writer's gains.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from calculator import InvalidProgramError, score_program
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


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``path`` (via a ``.lock`` file beside it) for read-merge-write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(path.suffix + ".lock"), "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def write_atomic(path: Path, text: str) -> None:
    path_temporary = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    path_temporary.write_text(text)
    os.replace(path_temporary, path)


def merge_from_disk(best: BestPrograms, puzzles_by_id: dict[str, Puzzle], path: Path) -> int:
    """Take every valid program on disk that is shorter than ours into ``best``; return how many."""
    if not path.exists():
        return 0
    taken = 0
    for puzzle_id, entry in json.loads(path.read_text()).items():
        current = best.get(puzzle_id)
        if current is not None and len(entry["program"]) >= len(current["program"]):
            continue
        try:
            score_program(puzzles_by_id[puzzle_id], [tuple(instruction) for instruction in entry["program"]])
        except InvalidProgramError:
            continue
        best[puzzle_id] = entry
        taken += 1
    return taken


def save(best: BestPrograms, puzzles: list[Puzzle], puzzle_set: str, path: Path | None = None) -> None:
    """Merge with the store on disk, re-validate, write it and, when complete, the submission CSV.

    ``best`` is updated in place with programs other processes saved meanwhile.
    """
    path = path or path_best(puzzle_set)
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    with locked(path):
        taken = merge_from_disk(best, puzzles_by_id, path)
        if taken:
            print(f"save: kept {taken} shorter programs already on disk")
        programs: dict[str, Program] = {
            puzzle_id: [(operator, left, right, destination) for operator, left, right, destination in entry["program"]]
            for puzzle_id, entry in best.items()
        }
        for puzzle_id, program in programs.items():
            score_program(puzzles_by_id[puzzle_id], program)
        write_atomic(path, json.dumps(best))
    if len(programs) == len(puzzles) and path == path_best(puzzle_set):
        path_submission = write_submission(programs, PATH_OUTPUTS / f"submission_{puzzle_set}.csv")
        print(f"wrote {path_submission} ({total_score(best)})")
