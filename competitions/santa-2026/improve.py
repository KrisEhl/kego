"""Improve the stored best programs with the Rust engine (``engine/``) and keep validated gains.

uv run python improve.py --seconds 2
uv run python improve.py --puzzle-set practice --seconds 1 --seed 7
uv run python improve.py --seconds 10 --size-exponent 2   # unknown options go to the engine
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


def write_tasks(
    puzzles: list[Puzzle], best: dict[str, dict], path: Path, max_length: int = 0, min_length: int = 0
) -> None:
    """One engine task per puzzle; only programs within ``min_length..max_length`` (0: no bound)."""
    with open(path, "w") as file:
        for puzzle in puzzles:
            entry = best.get(puzzle.puzzle_id)
            length = len(entry["program"]) if entry else 0
            if (max_length and length > max_length) or length < min_length:
                continue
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
    parser.add_argument(
        "--max-length", type=int, default=0, help="only programs at most this long (0: all), e.g. for CPU-only machines"
    )
    parser.add_argument("--min-length", type=int, default=0, help="only programs at least this long")
    parser.add_argument(
        "--ingest-only", action="store_true", help="skip the engine; ingest this seed's existing results"
    )
    arguments, engine_flags = parser.parse_known_args()
    arguments.engine_flags = engine_flags

    if not arguments.ingest_only:
        build_engine()
    puzzles, best = load_set(arguments.puzzle_set)
    print(f"current best: {total_score(best)} over {len(best)}/{len(puzzles)} puzzles")

    PATH_OUTPUTS.mkdir(parents=True, exist_ok=True)
    path_tasks = PATH_OUTPUTS / f"engine_tasks_{arguments.puzzle_set}.jsonl"
    path_results = PATH_OUTPUTS / f"engine_results_{arguments.puzzle_set}_seed{arguments.seed}.jsonl"
    if not arguments.ingest_only:
        run_engine(puzzles, best, path_tasks, path_results, arguments)
    ingest_results(best, puzzles, path_results, arguments.puzzle_set)


def run_engine(
    puzzles: list[Puzzle], best: dict[str, dict], path_tasks: Path, path_results: Path, arguments: argparse.Namespace
) -> None:
    write_tasks(puzzles, best, path_tasks, arguments.max_length, arguments.min_length)
    command = [str(PATH_BINARY), "--input", str(path_tasks), "--output", str(path_results)]
    command += ["--seconds", str(arguments.seconds), "--seed", str(arguments.seed), "--threads", str(arguments.threads)]
    command += arguments.engine_flags
    completed = subprocess.run(command)
    if completed.returncode != 0:
        # Results are written as each puzzle finishes: keep what is there.
        print(f"engine exited with code {completed.returncode}; ingesting the results written so far")


def ingest_results(best: dict[str, dict], puzzles: list[Puzzle], path_results: Path, puzzle_set: str) -> None:
    puzzles_by_id = {puzzle.puzzle_id: puzzle for puzzle in puzzles}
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
    save(best, puzzles, puzzle_set)


if __name__ == "__main__":
    main()
