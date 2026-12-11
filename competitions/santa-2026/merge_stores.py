"""Merge best_scored stores into the first: keep the shortest valid program per puzzle.

Goes through ``store.save``, so it is safe to run while crunch or kick jobs write the same store.

Usage: PYTHONPATH=. uv run python merge_stores.py outputs/best_scored.json OTHER.json [...]
"""

import json
import sys
from pathlib import Path

from puzzles import load_puzzles
from store import PATH_PUZZLES, merge_from_disk, save, total_score

puzzles = load_puzzles(PATH_PUZZLES)
puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
local_path = Path(sys.argv[1])
merged = json.loads(local_path.read_text())
before = total_score(merged)
for path in sys.argv[2:]:
    print(path, "taken", merge_from_disk(merged, puzzles_by_id, Path(path)))
save(merged, puzzles, "scored", path=local_path)
print("total", before, "->", total_score(merged))
