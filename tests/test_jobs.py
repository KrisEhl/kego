"""Fleet jobs and best-solution sharing, exercised on two different challenges: Santa 2026
(a search challenge, ``collect = "solutions"``) and Pokemon TCG (training, ``"registry"``)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from kego.cli.commands import job as job_command
from kego.fleet import Fleet, Hub, Machine
from kego.jobs import JobHooks, JobSpec, default_first_seed, load_jobs, parse_overrides, run_job
from kego.solutions import SolutionPlugin, load_plugin, merge, publish, pull, score_all

REPO = Path(__file__).parent.parent
SANTA = REPO / "competitions" / "santa-2026"
POKEMON = REPO / "competitions" / "pokemon-tcg-ai-battle"


def test_both_challenges_declare_jobs():
    santa = load_jobs(SANTA)
    pokemon = load_jobs(POKEMON)
    assert santa["crunch"].collect == "solutions" and santa["crunch"].repeat
    gpu_walk = santa["gpu-walk"].render({}, seed=3)
    assert gpu_walk[:4] == ["uv", "run", "--extra", "gpu"] and "--gpu-walk-share" in gpu_walk
    assert {"train", "league"} <= set(pokemon)
    assert all(job.collect == "registry" for job in pokemon.values())


def test_render_fills_placeholders_and_drops_empty_values():
    train = load_jobs(POKEMON)["train"]
    argv = train.render({"epochs": "200"}, seed=7)
    assert argv[:4] == ["uv", "run", "kego", "train-agent"]
    assert "--epochs" in argv and argv[argv.index("--epochs") + 1] == "200"
    assert "" not in argv  # empty init_flag disappears
    warm = train.render({"init_flag": "--init-checkpoint registry:12"}, seed=7)
    assert warm[-2:] == ["--init-checkpoint", "registry:12"]
    crunch = load_jobs(SANTA)["crunch"].render({"engine_flags": ""}, seed=41)
    assert crunch == ["uv", "run", "python", "improve.py", "--seconds", "10", "--seed", "41"]
    weighted = load_jobs(SANTA)["crunch"].render({}, seed=41)
    assert weighted[-2:] == ["--size-exponent", "2"]


def test_render_names_a_missing_placeholder():
    job = JobSpec(name="x", command="run {missing}")
    with pytest.raises(KeyError, match="missing"):
        job.render({}, seed=1)


def test_parse_overrides():
    assert parse_overrides(["a=1", "flags=--x --y"]) == {"a": "1", "flags": "--x --y"}
    with pytest.raises(ValueError, match="key=value"):
        parse_overrides(["oops"])


def test_first_seeds_differ_by_machine():
    assert default_first_seed("omarchyd", now=0) != default_first_seed("macbook", now=0)
    assert default_first_seed("omarchyd", now=0) != default_first_seed("omarchyd", now=600)


def test_run_job_repeats_with_new_seeds_and_stops_on_failure(tmp_path):
    job = JobSpec(name="loop", command="solve --seed {seed}", repeat=True)
    calls: list[list[str]] = []
    exits = iter([0, 0, 3])

    def runner(argv, cwd):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, next(exits))

    events: list[str] = []
    hooks = JobHooks(
        before=lambda repetition: events.append(f"pull {repetition}") or {},
        after=lambda repetition: events.append(f"publish {repetition}") or {"total": 1.0},
    )
    logged: list[tuple[dict, int]] = []
    code = run_job(job, tmp_path, {}, 100, None, hooks, lambda metrics, step: logged.append((metrics, step)), runner)
    assert code == 3
    assert [argv[-1] for argv in calls] == ["100", "101", "102"]
    assert events == ["pull 0", "publish 0", "pull 1", "publish 1", "pull 2"]
    assert [step for _, step in logged] == [0, 1, 2] and logged[0][0]["total"] == 1.0


def test_run_job_runs_once_unless_repeating(tmp_path):
    job = JobSpec(name="once", command="train")
    calls = []
    run_job(
        job,
        tmp_path,
        {},
        1,
        None,
        JobHooks(),
        lambda metrics, step: None,
        lambda argv, cwd: calls.append(argv) or subprocess.CompletedProcess(argv, 0),
    )
    assert len(calls) == 1


def test_dispatch_ships_a_pokemon_job_with_overrides(monkeypatch):
    machine = Machine(name="omarchyd", ssh="k@omarchyd", role="gpu", repo="/home/k/kego")
    monkeypatch.setattr(job_command, "load_fleet", lambda path: Fleet(Hub("omarchyd", "http://hub"), (machine,)))
    monkeypatch.setattr(job_command, "create_run", lambda uri, experiment, run_name, tags: "run123")
    shipped = {}

    def fake_dispatch(target, cmd_args, run_id, local_dir, excludes):
        shipped.update(target=target, cmd_args=cmd_args, run_id=run_id, local_dir=local_dir, excludes=excludes)

    monkeypatch.setattr(job_command, "dispatch", fake_dispatch)
    code = job_command.dispatch_job(
        "pokemon-tcg-ai-battle", "train", "omarchyd", {"epochs": "200"}, None, None, ref=None
    )
    assert code == 0
    assert shipped["cmd_args"] == ["job", "run", "train", "--task", "pokemon-tcg-ai-battle", "--set", "epochs=200"]
    assert shipped["run_id"] == "run123" and shipped["target"] is machine
    assert "/competitions/santa-2026" in shipped["excludes"]


def test_archive_ref_exports_a_commit(tmp_path):
    sha = job_command._archive_ref(REPO, "HEAD", tmp_path)
    assert (tmp_path / "pyproject.toml").exists()
    assert (tmp_path / ".kego_git_sha").read_text().strip() == sha


class LengthPlugin(SolutionPlugin):
    """Toy search challenge: a solution is a list, shorter is better, 'bad' is invalid."""

    def __init__(self, store: dict[str, Any] | None = None) -> None:
        self.store = dict(store or {})

    def load(self) -> dict[str, Any]:
        return dict(self.store)

    def save(self, solutions: dict[str, Any]) -> None:
        self.store = dict(solutions)

    def score(self, instance_id: str, solution: Any) -> float:
        if "bad" in solution:
            raise ValueError("invalid")
        return float(len(solution))


def test_merge_keeps_better_valid_solutions():
    plugin = LengthPlugin()
    solutions = {"a": [1, 2, 3], "b": [1]}
    scores = score_all(plugin, solutions)
    report = merge(plugin, solutions, scores, {"a": [1], "b": [1, 2], "c": ["bad"], "d": [4, 5]})
    assert solutions == {"a": [1], "b": [1], "d": [4, 5]}
    assert (report.kept, report.rejected, report.total_before, report.total_after) == (2, 1, 4.0, 4.0)


def test_merge_skips_entries_whose_claimed_score_is_not_better():
    plugin = LengthPlugin()
    solutions = {"a": [1]}
    scores = score_all(plugin, solutions)
    report = merge(plugin, solutions, scores, {"a": ["bad"]}, claimed={"a": 5.0})
    assert report.rejected == 0 and solutions == {"a": [1]}


def test_publish_and_pull_merge_stores_from_two_machines(mlflow_db, monkeypatch):
    monkeypatch.setenv("KEGO_MACHINE", "first")
    first = LengthPlugin({"a": [1], "b": [1, 2, 3]})
    publish(mlflow_db, "toy", first, first.load(), score_all(first, first.load()))
    monkeypatch.setenv("KEGO_MACHINE", "second")
    second = LengthPlugin({"a": [1, 2], "b": [1], "c": [7]})
    publish(mlflow_db, "toy", second, second.load(), score_all(second, second.load()))

    local = LengthPlugin({"a": [1, 2, 3, 4]})
    solutions = local.load()
    scores = score_all(local, solutions)
    report = pull(mlflow_db, "toy", local, solutions, scores)
    assert solutions == {"a": [1], "b": [1], "c": [7]}
    assert report.total_after == 3.0


def test_init_writes_templates_that_load(tmp_path, monkeypatch):
    monkeypatch.setattr(job_command, "challenge_directory", lambda task: tmp_path / task)
    assert job_command.init_challenge("toy-challenge", "solutions") == 0
    directory = tmp_path / "toy-challenge"
    jobs = load_jobs(directory)
    assert jobs["improve"].collect == "solutions"
    assert "{seed}" in jobs["improve"].command
    plugin = load_plugin(directory, "kego_plugin:Plugin")
    assert plugin.load() == {}
    with pytest.raises(NotImplementedError):
        plugin.score("x", [])
    assert job_command.init_challenge("toy-registry", "registry") == 0
    assert load_jobs(tmp_path / "toy-registry")["train"].collect == "registry"


@pytest.mark.skipif(not (REPO / "data" / "santa" / "santa-2026" / "puzzles.csv").exists(), reason="no Santa data")
def test_santa_plugin_scores_and_rejects():
    plugin = load_plugin(SANTA, "kego_plugin:Plugin")
    solutions = plugin.load()
    puzzle_id, program = next(iter(solutions.items()))
    assert plugin.score(puzzle_id, program) == len(program)
    with pytest.raises(Exception):  # noqa: B017 - any validation error
        plugin.score(puzzle_id, [["+", 47, 47, 0], *program])  # register 47 is empty at the start
