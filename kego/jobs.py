"""Fleet jobs: named, repeatable work that a challenge declares in its ``kego.toml``.

A job is a shell command template run from the challenge directory, for example::

    [jobs.crunch]
    description = "one improvement pass over every puzzle"
    command = "uv run python improve.py --seconds {seconds} --seed {seed}"
    defaults = { seconds = "10" }
    repeat = true            # run again with the next seed until stopped
    collect = "solutions"    # how results come back: "solutions", "registry" or "none"

``kego job run crunch`` runs it here; ``--target <machine>`` ships the tree to a fleet machine
and runs it there (see ``kego.dispatch``). Every job is one MLflow run on the hub. What a job
produces flows back through its ``collect`` mode:

* ``solutions``: the challenge keeps a best solution per instance (see ``kego.solutions``).
  Before each repetition the job pulls the fleet's best into the local store; after it, the
  local store is published. Merging keeps the better valid solution per instance, so any number
  of machines can run without coordinating.
* ``registry``: the command registers what it trains itself (model registry, league ratings).
* ``none``: only the run's logs and metrics.
"""

from __future__ import annotations

import shlex
import subprocess
import time
import tomllib
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from kego.fleet import machine_name
from kego.fleet import repo_root as find_repo_root

COLLECT_MODES = ("none", "solutions", "registry")


@dataclass(frozen=True)
class JobSpec:
    name: str
    command: str
    description: str = ""
    defaults: dict[str, str] = field(default_factory=dict)
    repeat: bool = False
    collect: str = "none"

    def render(self, overrides: dict[str, str], seed: int) -> list[str]:
        """The command as argv: ``{name}`` placeholders are filled from defaults, overrides and
        ``seed`` before splitting, so a value may hold several flags or be empty. Raises
        ``KeyError`` naming a placeholder that has no value."""
        values = {**self.defaults, **overrides, "seed": str(seed)}
        try:
            return shlex.split(self.command.format(**values))
        except KeyError as error:
            raise KeyError(f"job {self.name!r} needs a value for {error.args[0]!r} (pass --set)") from None


def challenge_directory(task_name: str, repo_root: Path | None = None) -> Path:
    return (repo_root or find_repo_root()) / "competitions" / task_name


def load_challenge_config(directory: Path) -> dict:
    path = directory / "kego.toml"
    if not path.exists():
        return {}
    return tomllib.loads(path.read_text())


def load_jobs(directory: Path) -> dict[str, JobSpec]:
    """Jobs declared under ``[jobs.<name>]`` in the challenge's ``kego.toml``."""
    jobs = {}
    for name, table in load_challenge_config(directory).get("jobs", {}).items():
        collect = table.get("collect", "none")
        if collect not in COLLECT_MODES:
            raise ValueError(f"job {name!r}: collect must be one of {COLLECT_MODES}, not {collect!r}")
        jobs[name] = JobSpec(
            name=name,
            command=table["command"],
            description=table.get("description", ""),
            defaults={key: str(value) for key, value in table.get("defaults", {}).items()},
            repeat=bool(table.get("repeat", False)),
            collect=collect,
        )
    return jobs


def parse_overrides(pairs: list[str] | None) -> dict[str, str]:
    overrides = {}
    for pair in pairs or []:
        key, separator, value = pair.partition("=")
        if not separator:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        overrides[key] = value
    return overrides


def default_first_seed(machine: str, now: float | None = None) -> int:
    """A first seed unlikely to collide across machines and restarts: a per-machine block of a
    million seeds, offset by the minute the job starts."""
    minute = int((now if now is not None else time.time()) // 60)
    return (zlib.crc32(machine.encode()) % 1000) * 1_000_000 + (minute % 100_000) * 10


@dataclass
class JobHooks:
    """What happens around each repetition; the defaults do nothing (``collect = "none"``)."""

    before: Callable[[int], dict[str, float]] = lambda repetition: {}
    after: Callable[[int], dict[str, float]] = lambda repetition: {}


def run_job(
    job: JobSpec,
    directory: Path,
    overrides: dict[str, str],
    first_seed: int,
    repetitions: int | None,
    hooks: JobHooks,
    log_metrics: Callable[[dict[str, float], int], None],
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    """Run ``job`` here: once, or (``repeat``) with seeds ``first_seed, first_seed + 1, ...``
    until ``repetitions`` is reached or the command fails. Returns the last exit code."""
    count = repetitions if repetitions is not None else (None if job.repeat else 1)
    repetition = 0
    while count is None or repetition < count:
        seed = first_seed + repetition
        metrics = dict(hooks.before(repetition))
        argv = job.render(overrides, seed)
        print(f"[{job.name} #{repetition} seed {seed}] {shlex.join(argv)}", flush=True)
        started = time.monotonic()
        completed = runner(argv, cwd=directory)
        metrics["seconds"] = time.monotonic() - started
        metrics["seed"] = float(seed)
        if completed.returncode != 0:
            log_metrics(metrics, repetition)
            print(f"[{job.name}] command exited with {completed.returncode}; stopping", flush=True)
            return completed.returncode
        metrics.update(hooks.after(repetition))
        log_metrics(metrics, repetition)
        repetition += 1
    return 0


def job_run_tags(task_name: str, job: JobSpec) -> dict[str, str]:
    return {"machine": machine_name(), "task": task_name, "job": job.name, "collect": job.collect}
