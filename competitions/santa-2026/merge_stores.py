"""Merge best_scored stores into the first: keep the shortest valid program per puzzle.

Usage: PYTHONPATH=. uv run python merge_stores.py outputs/best_scored.json OTHER.json [...]
"""

import json
import sys

from calculator import InvalidProgramError, run_program
from puzzles import load_puzzles
from store import PATH_PUZZLES

puzzles = {puzzle.puzzle_id: puzzle for puzzle in load_puzzles(PATH_PUZZLES)}
local_path = sys.argv[1]
merged = json.load(open(local_path))
before = sum(len(entry["program"]) for entry in merged.values())
for path in sys.argv[2:]:
    taken = 0
    for puzzle_id, entry in json.load(open(path)).items():
        if puzzle_id in merged and len(entry["program"]) >= len(merged[puzzle_id]["program"]):
            continue
        try:
            run_program(puzzles[puzzle_id], [tuple(instruction) for instruction in entry["program"]])
        except InvalidProgramError:
            continue
        merged[puzzle_id] = entry
        taken += 1
    print(path, "taken", taken)
after = sum(len(entry["program"]) for entry in merged.values())
print("total", before, "->", after)
json.dump(merged, open(local_path, "w"))
