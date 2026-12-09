"""``kego ps``: what is running on every fleet machine.

Each machine in ``fleet.toml`` is asked in parallel (over ssh, or directly for this machine) for
its load, GPU use and the user's work processes: kego jobs, Python scripts, shell scripts and
solver binaries, whether started by ``kego job run`` or by hand. A process whose parent is also
listed is folded into that parent, so a job shows as one line with the CPU of its whole tree.
MLflow runs still marked RUNNING are listed per machine, flagged when no kego process backs them
(a run killed without being ended stays RUNNING).
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from mlflow.tracking import MlflowClient

from kego.fleet import Machine, load_fleet, machine_name
from kego.fleet import repo_root as find_repo_root
from kego.tracking.resolve import default_tracking_uri

# Work processes: kego commands, Python and shell scripts, and solver binaries under a repo.
WORK_PATTERN = re.compile(
    r"kego (job|league|train-agent|run)|train[-_]agent|run_league|\.py\b|\bbash \S+\.sh\b|/target/release/"
)
# Interactive tools and editors that also run Python; not fleet work.
IGNORE_PATTERN = re.compile(
    r"vscode|cursor-server|jupyter|ipykernel|pylsp|pyright|mypy|ruff|sshd|grep |shell-snapshots|^ssh |kego ps|/usr/(share|lib)/"
)
_SSH_TIMEOUT_SECONDS = 8
_COMMAND_WIDTH = 110

REPORT_SCRIPT = r"""
echo "CORES $(nproc 2>/dev/null || sysctl -n hw.ncpu)"
echo "LOAD $(cut -d' ' -f1 /proc/loadavg 2>/dev/null || sysctl -n vm.loadavg | awk '{print $2}')"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
        | sed 's/^/GPU /'
fi
ps -u "$(id -u)" -o pid=,ppid=,etime=,pcpu=,args= 2>/dev/null | sed 's/^/PROC /'
"""


@dataclass
class Process:
    pid: int
    parent: int
    elapsed: str
    cpu: float
    command: str
    children: int = 0


@dataclass
class MachineReport:
    name: str
    cores: int = 0
    load: float = 0.0
    gpus: list[tuple[int, int, int]] = field(default_factory=list)  # utilisation %, MiB used, MiB total
    processes: list[Process] = field(default_factory=list)
    error: str | None = None


def parse_report(name: str, text: str) -> MachineReport:
    """Parse ``REPORT_SCRIPT`` output into a report holding only the root work processes."""
    report = MachineReport(name)
    processes: list[Process] = []
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        with contextlib.suppress(ValueError):
            if kind == "CORES":
                report.cores = int(rest)
            elif kind == "LOAD":
                report.load = float(rest)
            elif kind == "GPU":
                utilisation, used, total = (int(part.strip()) for part in rest.split(","))
                report.gpus.append((utilisation, used, total))
            elif kind == "PROC":
                pid, parent, elapsed, cpu, command = rest.split(None, 4)
                processes.append(Process(int(pid), int(parent), elapsed, float(cpu), command))
    report.processes = work_roots(processes)
    return report


def work_roots(processes: list[Process]) -> list[Process]:
    """Work processes with their work descendants folded in (CPU summed, ``children`` counted)."""
    by_pid = {process.pid: process for process in processes}
    work = {
        process.pid
        for process in processes
        if WORK_PATTERN.search(process.command) and not IGNORE_PATTERN.search(process.command)
    }

    def work_root(pid: int) -> int:
        root, current = pid, by_pid[pid].parent
        seen = {pid}
        while current in by_pid and current not in seen:
            seen.add(current)
            if current in work:
                root = current
            current = by_pid[current].parent
        return root

    roots: dict[int, Process] = {}
    for pid in sorted(work):
        root_pid = work_root(pid)
        root = roots.setdefault(root_pid, dataclasses.replace(by_pid[root_pid], cpu=0.0, children=-1))
        root.cpu += by_pid[pid].cpu
        root.children += 1
        # A launcher shell (``bash -lc ... kego job run ...``) says less than the job it started.
        if pid != root_pid and root.command.startswith(("bash -lc", "bash -c", "nohup ")):
            command = by_pid[pid].command
            if re.search(r"kego job run", command) and "bash -lc" not in command:
                root.command = command
    return sorted(roots.values(), key=lambda process: process.pid)


def query_machine(machine: Machine) -> MachineReport:
    """Run ``REPORT_SCRIPT`` on ``machine`` (locally when it is this machine)."""
    is_local = False
    with contextlib.suppress(Exception):
        is_local = machine.name == machine_name()
    if is_local:
        command = ["bash", "-c", REPORT_SCRIPT]
    else:
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={_SSH_TIMEOUT_SECONDS}",
            machine.ssh,
            f"bash -c {shlex.quote(REPORT_SCRIPT)}",
        ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=_SSH_TIMEOUT_SECONDS + 7)
    except subprocess.TimeoutExpired:
        return MachineReport(machine.name, error="timed out")
    if result.returncode != 0 and not result.stdout:
        return MachineReport(machine.name, error=(result.stderr.strip().splitlines() or ["unreachable"])[-1])
    return parse_report(machine.name, result.stdout)


def running_mlflow_runs() -> dict[str, list[tuple[str, str]]]:
    """Machine -> [(run id, job or run name)] of MLflow runs still marked RUNNING."""
    runs_by_machine: dict[str, list[tuple[str, str]]] = {}
    with contextlib.suppress(Exception):
        client = MlflowClient(tracking_uri=default_tracking_uri())
        experiment_ids: list[str] = [str(experiment.experiment_id) for experiment in client.search_experiments()]
        runs = client.search_runs(
            experiment_ids, filter_string="attributes.status = 'RUNNING'", max_results=500, order_by=["start_time DESC"]
        )
        for run in runs:
            machine = run.data.tags.get("machine", "?")
            label = run.data.tags.get("job") or run.info.run_name or ""
            runs_by_machine.setdefault(machine, []).append((run.info.run_id, label))
    return runs_by_machine


def format_report(report: MachineReport, runs: list[tuple[str, str]]) -> list[str]:
    if report.error:
        return [f"{report.name}: {report.error}"]
    header = f"{report.name}: load {report.load:.1f}/{report.cores} cores"
    if report.gpus:
        header += "  GPU " + "  ".join(
            f"{used / 1024:.1f}/{total / 1024:.0f} GB {util}%" for util, used, total in report.gpus
        )
    lines = [header]
    if not report.processes:
        lines.append("  (no work processes)")
    for process in report.processes:
        command = (
            process.command if len(process.command) <= _COMMAND_WIDTH else process.command[: _COMMAND_WIDTH - 1] + "…"
        )
        extra = f" +{process.children}" if process.children else ""
        lines.append(f"  {process.pid:>7} {process.elapsed:>11} {process.cpu:>6.0f}%{extra:>4}  {command}")
    jobs = sum("kego job run" in process.command for process in report.processes)
    # A killed run is never ended, so MLflow keeps it RUNNING: show runs only as many as live jobs.
    for run_id, label in runs[:jobs]:
        lines.append(f"  MLflow RUNNING {run_id[:8]} {label}")
    if len(runs) > jobs:
        lines.append(f"  ({len(runs) - jobs} more MLflow runs marked RUNNING with no kego job process: stale)")
    return lines


def run_ps() -> int:
    fleet_path = find_repo_root() / "fleet.toml"
    if not fleet_path.exists():
        print(f"No fleet.toml at {fleet_path}.")
        return 1
    machines = list({machine.name: machine for machine in load_fleet(fleet_path).machines}.values())
    with ThreadPoolExecutor(len(machines) + 1) as pool:
        runs_future = pool.submit(running_mlflow_runs)
        reports = list(pool.map(query_machine, machines))
        runs = runs_future.result()
    print(f"{'':>2} {'PID':>7} {'ELAPSED':>11} {'CPU':>7}{'+N':>4}  COMMAND   (+N: folded child processes)")
    for report in reports:
        print("\n".join(format_report(report, runs.get(report.name, []))))
    unknown = sum(
        len(machine_runs) for machine, machine_runs in runs.items() if machine not in {r.name for r in reports}
    )
    if unknown:
        print(f"({unknown} MLflow runs marked RUNNING on machines not in fleet.toml)")
    return 0
