"""``store.save`` must never discard a shorter program another process saved meanwhile."""

import json

from puzzles import Puzzle
from store import save, total_score

PUZZLE = Puzzle(puzzle_id="double", starting_values=(3,), targets=(12,), value_limit=24)
LONG = [["+", 0, 0, 1], ["+", 1, 0, 2], ["+", 2, 0, 3]]  # 6, 9, 12
SHORT = [["+", 0, 0, 1], ["+", 1, 1, 1]]  # 6, 12


def test_save_keeps_shorter_program_on_disk(tmp_path):
    path = tmp_path / "best.json"
    path.write_text(json.dumps({"double": {"solver": "other", "program": SHORT}}))
    stale = {"double": {"solver": "mine", "program": LONG}}
    save(stale, [PUZZLE], "scored", path=path)
    assert json.loads(path.read_text())["double"]["program"] == SHORT
    assert total_score(stale) == 2


def test_save_writes_own_shorter_program(tmp_path):
    path = tmp_path / "best.json"
    path.write_text(json.dumps({"double": {"solver": "other", "program": LONG}}))
    save({"double": {"solver": "mine", "program": SHORT}}, [PUZZLE], "scored", path=path)
    assert json.loads(path.read_text())["double"]["solver"] == "mine"


def test_save_ignores_invalid_program_on_disk(tmp_path):
    path = tmp_path / "best.json"
    path.write_text(json.dumps({"double": {"solver": "broken", "program": [["+", 0, 0, 1]]}}))
    save({"double": {"solver": "mine", "program": SHORT}}, [PUZZLE], "scored", path=path)
    assert json.loads(path.read_text())["double"]["solver"] == "mine"
