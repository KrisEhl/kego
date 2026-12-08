"""Improve the stored best programs with the Rust engine (``engine/``) and keep validated gains.

uv run python improve.py --seconds 2
uv run python improve.py --puzzle-set practice --seconds 1 --seed 7
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from calculator import InvalidProgramError
from puzzles import Puzzle
from store import PATH_OUTPUTS, PUZZLE_SETS, load_set, offer, save, total_score

PATH_ENGINE = Path(__file__).parent / "engine"
PATH_BINARY = PATH_ENGINE / "target" / "release" / "elf-engine"


def build_engine() -> None:
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=PATH_ENGINE, check=True)


def write_tasks(puzzles: list[Puzzle], best: dict[str, dict], path: Path) -> None:
    with open(path, "w") as file:
        for puzzle in puzzles:
            entry = best.get(puzzle.puzzle_id)
            task = {
                "id": puzzle.puzzle_id,
                "starting_values": list(puzzle.starting_values),
                "targets": list(puzzle.targets),
                "value_limit": puzzle.value_limit,
                "registers": puzzle.registers,
                "program": entry["program"] if entry else None,
            }
            file.write(json.dumps(task) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--puzzle-set", choices=sorted(PUZZLE_SETS), default="scored")
    parser.add_argument("--seconds", type=float, default=2.0, help="search time per puzzle")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0, help="engine threads (0: all cores)")
    arguments = parser.parse_args()

    build_engine()
    puzzles, best = load_set(arguments.puzzle_set)
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
    print(f"current best: {total_score(best)} over {len(best)}/{len(puzzles)} puzzles")

    PATH_OUTPUTS.mkdir(parents=True, exist_ok=True)
    path_tasks = PATH_OUTPUTS / f"engine_tasks_{arguments.puzzle_set}.jsonl"
    path_results = PATH_OUTPUTS / f"engine_results_{arguments.puzzle_set}_seed{arguments.seed}.jsonl"
    write_tasks(puzzles, best, path_tasks)
    command = [str(PATH_BINARY), "--input", str(path_tasks), "--output", str(path_results)]
    command += ["--seconds", str(arguments.seconds), "--seed", str(arguments.seed), "--threads", str(arguments.threads)]
    subprocess.run(command, check=True)

    kept, rejected = 0, 0
    with open(path_results) as file:
        for line in file:
            result = json.loads(line)
            program = [tuple(instruction) for instruction in result["program"]]
            try:
                kept += offer(best, puzzles_by_id[result["id"]], program, "engine")  # type: ignore[arg-type]
            except InvalidProgramError as error:
                rejected += 1
                print(f"rejected engine program for {result['id']}: {error}")
    print(f"engine: kept {kept} improvements, rejected {rejected} invalid programs; new best {total_score(best)}")
    save(best, puzzles, arguments.puzzle_set)


if __name__ == "__main__":
    main()
