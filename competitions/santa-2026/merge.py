"""Merge another machine's store into ours, keeping the shorter valid program per puzzle.

uv run python merge.py --from /path/to/other/best_scored.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calculator import InvalidProgramError
from store import load_set, offer, save, total_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", type=Path, required=True, help="the other store (best_<set>.json)")
    parser.add_argument("--puzzle-set", default="scored")
    arguments = parser.parse_args()

    puzzles, best = load_set(arguments.puzzle_set)
    before = total_score(best)
    other = json.loads(arguments.source.read_text())
    kept, rejected = 0, 0
    for puzzle in puzzles:
        entry = other.get(puzzle.puzzle_id)
        if entry is None:
            continue
        program = [tuple(instruction) for instruction in entry["program"]]
        try:
            kept += offer(best, puzzle, program, entry.get("solver", "merged"))  # type: ignore[arg-type]
        except InvalidProgramError as error:
            rejected += 1
            print(f"rejected {puzzle.puzzle_id}: {error}")
    print(f"merged {kept} shorter programs, rejected {rejected}; {before} -> {total_score(best)}")
    save(best, puzzles, arguments.puzzle_set)


if __name__ == "__main__":
    main()
