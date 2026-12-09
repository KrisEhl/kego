"""``kego job`` and ``kego solutions``: run a challenge's declared jobs anywhere in the fleet.

See ``kego.jobs`` for the job model and ``kego.solutions`` for best-solution sharing.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

from kego.dispatch import DEFAULT_EXCLUDES, dispatch, other_competition_excludes
from kego.fleet import git_sha, load_fleet, machine_name
from kego.fleet import repo_root as find_repo_root
from kego.jobs import (
    JobHooks,
    JobSpec,
    challenge_directory,
    default_first_seed,
    job_run_tags,
    load_challenge_config,
    load_jobs,
    run_job,
)
from kego.solutions import SolutionPlugin, load_plugin, publish, pull, score_all, status_rows
from kego.tracking import Tracker, create_run, default_tracking_uri

TEMPLATE_PACKAGE = "kego.templates.challenge"


def _plugin_for(task_name: str) -> SolutionPlugin:
    directory = challenge_directory(task_name)
    spec = load_challenge_config(directory).get("solutions", {}).get("plugin")
    if not spec:
        raise ValueError(f"{directory / 'kego.toml'} has no [solutions] plugin = 'module:Class'")
    return load_plugin(directory, spec)


def list_jobs(task_name: str) -> int:
    jobs = load_jobs(challenge_directory(task_name))
    if not jobs:
        print(f"{task_name}: no [jobs] in kego.toml (start from `kego job init`)")
        return 1
    for job in jobs.values():
        flags = ", ".join(filter(None, ["repeat" if job.repeat else "", f"collect={job.collect}"]))
        print(f"{job.name:16} {job.description}  ({flags})")
        print(f"{'':16} {job.command}")
        if job.defaults:
            print(f"{'':16} defaults: {', '.join(f'{k}={v}' for k, v in job.defaults.items())}")
    return 0


def _solution_hooks(task_name: str, uri: str, tracker: Tracker) -> JobHooks:
    plugin = _plugin_for(task_name)

    def before(repetition: int) -> dict[str, float]:
        solutions = plugin.load()
        scores = score_all(plugin, solutions)
        try:
            report = pull(uri, task_name, plugin, solutions, scores)
        except Exception as error:  # hub down: work from the local store
            print(f"[solutions] pull skipped ({error})", flush=True)
            return {"total_start": plugin.total(scores)}
        if report.kept:
            plugin.save(solutions)
        print(f"[solutions] pulled {report.kept} better ({report.rejected} invalid): {report.total_after}", flush=True)
        return {"total_start": report.total_after, "pulled": float(report.kept)}

    def after(repetition: int) -> dict[str, float]:
        solutions = plugin.load()
        scores = score_all(plugin, solutions)
        with contextlib.suppress(Exception):
            publish(uri, task_name, plugin, solutions, scores, run_id=tracker.run_id)
        return {"total": plugin.total(scores)}

    return JobHooks(before=before, after=after)


def run_job_here(
    task_name: str,
    job_name: str,
    overrides: dict[str, str],
    first_seed: int | None,
    repetitions: int | None,
) -> int:
    directory = challenge_directory(task_name)
    jobs = load_jobs(directory)
    if job_name not in jobs:
        print(f"{task_name}: no job {job_name!r} (have {sorted(jobs)})")
        return 1
    job = jobs[job_name]
    uri = default_tracking_uri()
    tracker = Tracker.open(
        uri,
        experiment=task_name,
        run_id=os.environ.get("KEGO_MLFLOW_RUN_ID"),
        run_name=f"{machine_name()}-{job.name}",
        tags={**job_run_tags(task_name, job), "git_sha": git_sha(find_repo_root())},
    )
    tracker.log_params({f"job.{key}": value for key, value in {**job.defaults, **overrides}.items()})
    hooks = _solution_hooks(task_name, uri, tracker) if job.collect == "solutions" else JobHooks()
    seed = first_seed if first_seed is not None else default_first_seed(machine_name())

    def log_metrics(metrics: dict[str, float], step: int) -> None:
        for name, value in metrics.items():
            tracker.log_metric(name, value, step=step)

    try:
        return run_job(job, directory, overrides, seed, repetitions, hooks, log_metrics)
    finally:
        tracker.close()


def _archive_ref(repo_root: Path, ref: str, destination: Path) -> str:
    """Export the tree at ``ref`` (no uncommitted changes) into ``destination``; returns its sha."""
    sha = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--short", ref],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    archive = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar", sha],  # noqa: S607
        capture_output=True,
        check=True,
    )
    subprocess.run(["tar", "-x", "-C", str(destination)], input=archive.stdout, check=True)  # noqa: S607
    (destination / ".kego_git_sha").write_text(sha + "\n")
    return sha


def dispatch_job(
    task_name: str,
    job_name: str,
    target: str,
    overrides: dict[str, str],
    first_seed: int | None,
    repetitions: int | None,
    ref: str | None,
) -> int:
    """Ship the tree (the working tree, or the commit ``ref``) to ``target`` and start the job."""
    repo_root = find_repo_root()
    fleet_path = repo_root / "fleet.toml"
    jobs = load_jobs(challenge_directory(task_name, repo_root))
    if job_name not in jobs:
        print(f"{task_name}: no job {job_name!r} (have {sorted(jobs)})")
        return 1
    try:
        machine = load_fleet(fleet_path).machine(target)
    except (FileNotFoundError, KeyError) as error:
        print(f"Error: {error}")
        return 1
    cmd_args = ["job", "run", job_name, "--task", task_name]
    for key, value in overrides.items():
        cmd_args += ["--set", f"{key}={value}"]
    if first_seed is not None:
        cmd_args += ["--first-seed", str(first_seed)]
    if repetitions is not None:
        cmd_args += ["--repetitions", str(repetitions)]

    with tempfile.TemporaryDirectory() as exported:
        local_dir = repo_root
        sha = git_sha(repo_root)
        if ref:
            local_dir = Path(exported)
            sha = _archive_ref(repo_root, ref, local_dir)
        uri = default_tracking_uri(fleet_path)
        tags = {
            **job_run_tags(task_name, jobs[job_name]),
            "machine": machine.name,
            "git_sha": sha,
            "dispatched_from": machine_name(),
            "target": target,
        }
        run_id = create_run(uri, experiment=task_name, run_name=f"{machine.name}-{job_name}", tags=tags)
        if not run_id:
            print(f"Could not create an MLflow run at {uri} (hub unreachable); not dispatching.")
            return 1
        excludes = DEFAULT_EXCLUDES + other_competition_excludes(local_dir, keep=task_name)
        print(f"Dispatching {task_name}/{job_name} at {sha} to {machine.name} ({machine.ssh}) — run {run_id}")
        try:
            dispatch(machine, cmd_args, run_id=run_id, local_dir=str(local_dir), excludes=excludes)
        except Exception as error:
            print(f"Dispatch failed: {error}")
            return 1
    print(
        f"Running on {machine.name}. Logs: kego logs {machine.name} {run_id} --tail · stop: kego cancel {machine.name}"
    )
    return 0


def init_challenge(task_name: str, kind: str) -> int:
    """Write the challenge template (``kego.toml`` and, for solutions, ``kego_plugin.py``)."""
    directory = challenge_directory(task_name)
    directory.mkdir(parents=True, exist_ok=True)
    templates = resources.files(TEMPLATE_PACKAGE)
    files = {"kego.toml": f"kego_{kind}.toml"}
    if kind == "solutions":
        files["kego_plugin.py"] = "kego_plugin.py.template"
    for name, template in files.items():
        path = directory / name
        if path.exists():
            print(f"kept existing {path} (template: {template} in {TEMPLATE_PACKAGE})")
            continue
        path.write_text(templates.joinpath(template).read_text().replace("{task}", task_name))
        print(f"wrote {path}")
    print(
        f"Next: fill in the TODOs, then `kego job list --task {task_name}` and `kego job run <job> --task {task_name}`"
    )
    return 0


def solutions_command(task_name: str, action: str) -> int:
    uri = default_tracking_uri()
    if action == "status":
        rows = status_rows(uri, task_name)
        if not rows:
            print(f"{task_name}: nothing published at {uri}")
            return 0
        print(f"{task_name} — published stores at {uri}")
        for row in rows:
            print(f"  {row['machine']:24} {row['job']:10} total {row['total']:>14}  {row['status']:9} {row['run']}")
        return 0
    plugin = _plugin_for(task_name)
    solutions = plugin.load()
    scores = score_all(plugin, solutions)
    if action == "pull":
        report = pull(uri, task_name, plugin, solutions, scores)
        if report.kept:
            plugin.save(solutions)
        print(f"pulled {report.kept} better, {report.rejected} invalid: {report.total_before} -> {report.total_after}")
        return 0
    run_id = publish(uri, task_name, plugin, solutions, scores)
    print(f"published total {plugin.total(scores)} as run {run_id}")
    return 0


__all__ = ["JobSpec", "dispatch_job", "init_challenge", "list_jobs", "run_job_here", "solutions_command"]
