"""Best-solution sharing for search challenges: one best solution per instance, fleet-wide.

A challenge plugs in by subclassing :class:`SolutionPlugin` (see ``kego job init``): how to load
and save its local store, and how to score one solution (raising if it is invalid). Everything
else is generic:

* :func:`merge` keeps, per instance, the better *valid* solution. Merging is order-independent
  and idempotent, so machines never need to coordinate: a stale store only costs effort.
* :func:`publish` logs the local store as the artifact ``solutions/best.json`` of an MLflow run
  tagged ``kego.solutions = best`` on the hub.
* :func:`pull` merges the stores the fleet published most recently into the local one.

Scores in a published artifact are only hints for which entries to look at: every incoming
solution is re-scored by the plugin before it is kept.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kego.fleet import machine_name

SOLUTIONS_TAG = "kego.solutions"
ARTIFACT_DIRECTORY = "solutions"
ARTIFACT_NAME = "best.json"


class SolutionPlugin(ABC):
    """A challenge's solution store. ``direction`` says whether lower or higher scores win."""

    direction: str = "minimize"

    @abstractmethod
    def load(self) -> dict[str, Any]:
        """The local best solution per instance id (JSON-serializable values)."""

    @abstractmethod
    def save(self, solutions: dict[str, Any]) -> None:
        """Write the local store (and, typically, the submission file)."""

    @abstractmethod
    def score(self, instance_id: str, solution: Any) -> float:
        """Score of a valid solution; raise any exception if it is invalid."""

    def total(self, scores: dict[str, float]) -> float:
        """The challenge's overall score from per-instance scores (default: the sum)."""
        return sum(scores.values())


def load_plugin(directory: Path, spec: str) -> SolutionPlugin:
    """Instantiate ``module:Class`` from the challenge directory (put on ``sys.path`` first, so
    the plugin can import the challenge's own modules)."""
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise ValueError(f"solutions plugin must be 'module:Class', got {spec!r}")
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    # Load by path under a per-challenge name: plugins of different challenges share a module
    # name (kego_plugin), and a cached import would hand back the wrong challenge's plugin.
    unique_name = f"_kego_plugin_{zlib.crc32(str(directory.resolve()).encode())}_{module_name}"
    location = importlib.util.spec_from_file_location(unique_name, directory / f"{module_name}.py")
    if location is None or location.loader is None:
        raise ImportError(f"cannot load {module_name}.py from {directory}")
    module = importlib.util.module_from_spec(location)
    sys.modules[unique_name] = module
    location.loader.exec_module(module)
    plugin = getattr(module, class_name)()
    if not isinstance(plugin, SolutionPlugin):
        raise TypeError(f"{spec} is not a kego.solutions.SolutionPlugin")
    return plugin


def better(plugin: SolutionPlugin, new: float, old: float | None) -> bool:
    if old is None or math.isnan(old):
        return True
    return new < old if plugin.direction == "minimize" else new > old


@dataclass
class MergeReport:
    kept: int
    rejected: int
    total_before: float
    total_after: float


def score_all(plugin: SolutionPlugin, solutions: dict[str, Any]) -> dict[str, float]:
    return {instance_id: plugin.score(instance_id, solution) for instance_id, solution in solutions.items()}


def merge(
    plugin: SolutionPlugin,
    solutions: dict[str, Any],
    scores: dict[str, float],
    incoming: dict[str, Any],
    claimed: dict[str, float] | None = None,
) -> MergeReport:
    """Merge ``incoming`` into ``solutions``/``scores`` in place, keeping better valid ones.
    ``claimed`` scores, when given, skip entries that cannot be better without re-scoring."""
    total_before = plugin.total(scores)
    kept = rejected = 0
    for instance_id, solution in incoming.items():
        hint = (claimed or {}).get(instance_id)
        if hint is not None and not better(plugin, hint, scores.get(instance_id)):
            continue
        try:
            value = plugin.score(instance_id, solution)
        except Exception:
            rejected += 1
            continue
        if better(plugin, value, scores.get(instance_id)):
            solutions[instance_id] = solution
            scores[instance_id] = value
            kept += 1
    return MergeReport(kept, rejected, total_before, plugin.total(scores))


def _client(uri: str):
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=uri)


def _experiment_id(client, task_name: str) -> str:
    experiment = client.get_experiment_by_name(task_name)
    return experiment.experiment_id if experiment else client.create_experiment(task_name)


def publish(
    uri: str,
    task_name: str,
    plugin: SolutionPlugin,
    solutions: dict[str, Any],
    scores: dict[str, float],
    run_id: str | None = None,
) -> str:
    """Log the store as ``solutions/best.json`` of ``run_id`` (or of a new run); returns the run id."""
    client = _client(uri)
    finish = run_id is None
    target: str = (
        run_id
        or client.create_run(
            _experiment_id(client, task_name),
            tags={"mlflow.runName": f"{machine_name()}-publish", "machine": machine_name(), "task": task_name},
        ).info.run_id
    )
    total = plugin.total(scores)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / ARTIFACT_NAME
        payload = {
            "task": task_name,
            "machine": machine_name(),
            "direction": plugin.direction,
            "total": total,
            "scores": scores,
            "solutions": solutions,
        }
        path.write_text(json.dumps(payload))
        client.log_artifact(target, str(path), artifact_path=ARTIFACT_DIRECTORY)
    client.set_tag(target, SOLUTIONS_TAG, "best")
    client.set_tag(target, "solutions_total", str(total))
    client.log_metric(target, "solutions_total", total)
    if finish:
        client.set_terminated(target)
    return target


def published_runs(uri: str, task_name: str, limit: int = 20) -> list:
    """The most recent runs that published a store for ``task_name``, newest first."""
    client = _client(uri)
    experiment = client.get_experiment_by_name(task_name)
    if experiment is None:
        return []
    return client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.`{SOLUTIONS_TAG}` = 'best'",
        order_by=["attributes.start_time DESC"],
        max_results=limit,
    )


def download_store(uri: str, run_id: str) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        path = _client(uri).download_artifacts(run_id, f"{ARTIFACT_DIRECTORY}/{ARTIFACT_NAME}", directory)
        return json.loads(Path(path).read_text())


def pull(
    uri: str,
    task_name: str,
    plugin: SolutionPlugin,
    solutions: dict[str, Any],
    scores: dict[str, float],
    limit: int = 20,
) -> MergeReport:
    """Merge the fleet's recently published stores into ``solutions``/``scores`` in place."""
    total_before = plugin.total(scores)
    kept = rejected = 0
    for run in published_runs(uri, task_name, limit):
        try:
            payload = download_store(uri, run.info.run_id)
        except Exception as error:
            print(f"[solutions] skipped run {run.info.run_id[:12]}: {error}")
            continue
        report = merge(plugin, solutions, scores, payload.get("solutions", {}), payload.get("scores"))
        kept += report.kept
        rejected += report.rejected
    return MergeReport(kept, rejected, total_before, plugin.total(scores))


def status_rows(uri: str, task_name: str, limit: int = 20) -> list[dict[str, str]]:
    """One row per published run: machine, total, when, run id."""
    rows = []
    for run in published_runs(uri, task_name, limit):
        rows.append(
            {
                "machine": run.data.tags.get("machine", "?"),
                "job": run.data.tags.get("job", "-"),
                "total": run.data.tags.get("solutions_total", "?"),
                "status": run.info.status,
                "run": run.info.run_id[:12],
            }
        )
    return rows
