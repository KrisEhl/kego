"""Seed or refresh the ``frontier`` store: our ``scored`` programs plus public submission files.

Every program is replayed before it is kept, and only shorter programs replace stored ones. The
``scored`` store is never changed, so it keeps measuring our own search alone.

uv run python seed_frontier.py path/to/submission.csv [more.csv ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from puzzles import load_submission
from store import load_set, offer, path_best, save, total_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("submissions", nargs="+", type=Path, help="public submission CSVs")
    arguments = parser.parse_args()
    puzzles, scored = load_set("scored")
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    _, best = load_set("frontier") if path_best("frontier").exists() else (puzzles, {})
    for puzzle_id, entry in scored.items():
        offer(best, puzzles_by_id[puzzle_id], [tuple(instruction) for instruction in entry["program"]], entry["solver"])
    print(f"ours: {total_score(best)}")
    for path in arguments.submissions:
        kept = invalid = 0
        for puzzle_id, program in load_submission(path).items():
            try:
                kept += offer(best, puzzles_by_id[puzzle_id], program, f"public:{path.parent.name}")
            except (KeyError, ValueError, AssertionError):
                invalid += 1
        print(f"{path.parent.name}: {kept} kept, {invalid} invalid, total {total_score(best)}")
    save(best, puzzles, "frontier")


if __name__ == "__main__":
    main()
