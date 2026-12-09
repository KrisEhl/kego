"""``kego ps``: what is running on every fleet machine, one line per machine.

Each machine in ``fleet.toml`` is asked in parallel (over ssh, or directly for this machine) for
its load, GPU use and the user's work processes: kego jobs, Python and shell scripts and solver
binaries, whether started by ``kego job run`` or by hand. Child processes are folded into their
root, so a job is one entry with the CPU of its whole tree.

A fleet job's MLflow run is ended only when the job exits normally; a job that is killed, crashes
or loses its machine leaves its run RUNNING for ever. ``kego ps`` matches runs to processes through
the ``KEGO_MLFLOW_RUN_ID`` each dispatched job carries, counts the RUNNING runs that no process
backs as stale, and ``kego ps --clean`` marks those KILLED (``kego cancel`` does so for the runs it
kills). Runs on unreachable machines are left alone.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
import shlex
import subprocess
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from mlflow.tracking import MlflowClient

from kego.fleet import Machine, load_fleet, machine_name, tailscale_offline
from kego.fleet import repo_root as find_repo_root
from kego.tracking.resolve import default_tracking_uri

# Work processes: kego commands, Python and shell scripts, and solver binaries under a repo.
WORK_PATTERN = re.compile(
    r"kego (job|league|train-agent|run)|train[-_]agent|run_league|\.py\b|\bbash \S+\.sh\b|/target/release/"
)
# Interactive tools, system scripts and this command itself: not fleet work.
IGNORE_PATTERN = re.compile(
    r"vscode|cursor-server|jupyter|ipykernel|pylsp|pyright|mypy|ruff|sshd|grep |shell-snapshots|^ssh |kego ps"
    r"|/usr/(share|lib)/"
)
JOB_PATTERN = re.compile(r"kego (job run|league|train-agent)|train[-_]agent|run_league")
RUN_ID_PATTERN = re.compile(r"KEGO_MLFLOW_RUN_ID=([0-9a-f]{32})")
# Runs with no machine tag cannot be checked against processes; they count as stale after this.
UNTAGGED_STALE_SECONDS = 24 * 3600
_SSH_TIMEOUT_SECONDS = 3  # offline tailnet hosts are skipped before ssh; this is the fallback
_JOB_PROCESSES = "kego job run|kego league|kego train-agent|train_agent|run_league"

REPORT_SCRIPT = rf"""
echo "CORES $(nproc 2>/dev/null || sysctl -n hw.ncpu)"
echo "LOAD $(cut -d' ' -f1 /proc/loadavg 2>/dev/null || sysctl -n vm.loadavg | awk '{{print $2}}')"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits \
        2>/dev/null \
        | sed 's/^/GPU /'
fi
for hwmon in /sys/class/hwmon/hwmon*; do  # CPU package sensors (AMD k10temp/zenpower, Intel coretemp)
    case "$(cat "$hwmon/name" 2>/dev/null)" in
        k10temp|zenpower|coretemp|cpu_thermal) echo "CPUTEMP $(cat "$hwmon/temp1_input" 2>/dev/null)" ;;
    esac
done
ps -u "$(id -u)" -o pid=,ppid=,etime=,pcpu=,args= 2>/dev/null | sed 's/^/PROC /'
for pid in $(pgrep -u "$(id -u)" -f '{_JOB_PROCESSES}' 2>/dev/null); do
    tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | sed -n 's/^KEGO_MLFLOW_RUN_ID=/RUNID /p'
done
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
    gpus: list[tuple[int, int, int, int]] = field(default_factory=list)  # utilisation %, MiB used, MiB total, °C
    cpu_temperature: float | None = None  # °C, hottest CPU sensor (not visible under WSL or macOS)
    processes: list[Process] = field(default_factory=list)
    run_ids: set[str] = field(default_factory=set)  # MLflow runs that a live process carries
    jobs: int = 0  # live kego job processes
    error: str | None = None


@dataclass(frozen=True)
class Run:
    run_id: str
    machine: str | None
    label: str
    started: float  # unix seconds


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
                utilisation, used, total, temperature = (int(float(part.strip())) for part in rest.split(","))
                report.gpus.append((utilisation, used, total, temperature))
            elif kind == "CPUTEMP":
                celsius = int(rest) / 1000
                report.cpu_temperature = max(report.cpu_temperature or celsius, celsius)
            elif kind == "RUNID":
                report.run_ids.add(rest.strip())
            elif kind == "PROC":
                pid, parent, elapsed, cpu, command = rest.split(None, 4)
                processes.append(Process(int(pid), int(parent), elapsed, float(cpu), command))
                report.run_ids.update(RUN_ID_PATTERN.findall(command))
    report.processes = work_roots(processes)
    report.jobs = sum(bool(JOB_PATTERN.search(process.command)) for process in report.processes)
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
            if "kego job run" in command and "bash -lc" not in command:
                root.command = command
    return sorted(roots.values(), key=lambda process: process.pid)


def split_runs(report: MachineReport, runs: list[Run]) -> tuple[list[Run], list[Run]]:
    """``runs`` (this machine's RUNNING runs) as (live, stale). A run is live when a process
    carries its id; live jobs whose id is unknown (started here, not dispatched) keep the newest
    unmatched runs live. Nothing is stale on a machine that could not be reached."""
    if report.error:
        return runs, []
    live = [run for run in runs if run.run_id in report.run_ids]
    unmatched = sorted((run for run in runs if run.run_id not in report.run_ids), key=lambda run: -run.started)
    spare = max(0, report.jobs - len(live))
    return live + unmatched[:spare], unmatched[spare:]


def query_machine(machine: Machine, local_name: str = "", offline: frozenset[str] = frozenset()) -> MachineReport:
    """Run ``REPORT_SCRIPT`` on ``machine`` (locally when it is ``local_name``); a host Tailscale
    reports offline is not tried."""
    if machine.ssh.rpartition("@")[2].lower() in offline:
        return MachineReport(machine.name, error="offline")
    if machine.name == local_name:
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
        return MachineReport(machine.name, error="offline (timed out)")
    if result.returncode != 0 and not result.stdout:
        reason = (result.stderr.strip().splitlines() or ["unreachable"])[-1]
        if "timed out" in reason or "No route" in reason or "Could not resolve" in reason:
            reason = "offline"
        return MachineReport(machine.name, error=reason)
    return parse_report(machine.name, result.stdout)


def running_runs(client: MlflowClient) -> list[Run]:
    """Every MLflow run still marked RUNNING, in any experiment."""
    experiment_ids: list[str] = [str(experiment.experiment_id) for experiment in client.search_experiments()]
    found = client.search_runs(
        experiment_ids, filter_string="attributes.status = 'RUNNING'", max_results=1000, order_by=["start_time DESC"]
    )
    return [
        Run(
            run.info.run_id,
            run.data.tags.get("machine"),
            run.data.tags.get("job") or run.info.run_name or "",
            (run.info.start_time or 0) / 1000,
        )
        for run in found
    ]


def survey(
    machines: Iterable[Machine],
) -> tuple[list[MachineReport], dict[str, tuple[list[Run], list[Run]]], list[Run]]:
    """Reports for ``machines``, their (live, stale) runs, and stale runs with no machine tag."""
    machines = list(machines)
    client = MlflowClient(tracking_uri=default_tracking_uri())
    with ThreadPoolExecutor(len(machines) + 1) as pool:
        runs_future = pool.submit(running_runs, client)
        offline = frozenset(tailscale_offline())
        local_name = ""
        with contextlib.suppress(Exception):
            local_name = machine_name()
        reports = list(pool.map(lambda machine: query_machine(machine, local_name, offline), machines))
        runs: list[Run] = []
        with contextlib.suppress(Exception):
            runs = runs_future.result()
    names = {report.name for report in reports}
    split = {report.name: split_runs(report, [run for run in runs if run.machine == report.name]) for report in reports}
    cutoff = time.time() - UNTAGGED_STALE_SECONDS
    orphans = [run for run in runs if run.machine not in names and run.started < cutoff]
    return reports, split, orphans


def end_runs(runs: Iterable[Run]) -> int:
    """Mark ``runs`` KILLED; returns how many were marked."""
    client = MlflowClient(tracking_uri=default_tracking_uri())
    ended = 0
    for run in runs:
        with contextlib.suppress(Exception):
            client.set_terminated(run.run_id, status="KILLED")
            ended += 1
    return ended


def end_stale_runs(machines: Iterable[Machine]) -> int:
    """Mark the stale RUNNING runs of ``machines`` KILLED (for ``kego cancel``)."""
    _, split, _ = survey(machines)
    return end_runs(run for _, stale in split.values() for run in stale)


def short_time(elapsed: str) -> str:
    """ps ``[[dd-]hh:]mm:ss`` as ``2d3h``, ``1h05m`` or ``7m``."""
    days, _, clock = elapsed.rpartition("-")
    parts = [int(part) for part in clock.split(":")]
    hours, minutes = (parts[0], parts[1]) if len(parts) == 3 else (0, parts[0])
    if days:
        return f"{int(days)}d{hours}h"
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m"


def describe(process: Process, runs: list[Run]) -> str:
    """One process (tree) as ``what it is (time, cores)``."""
    match = re.search(r"kego job run (\S+).*?--task (\S+)", process.command)
    if match:
        what = f"job {match.group(1)} [{match.group(2)}]"
        run = next((run for run in runs if run.label == match.group(1)), None)
        if run:
            what += f" run {run.run_id[:8]}"
    else:
        what = process.command if len(process.command) <= 60 else process.command[:59] + "…"
    return f"{what} ({short_time(process.elapsed)}, {process.cpu / 100:.0f} cores)"


def format_table(reports: list[MachineReport], split: dict[str, tuple[list[Run], list[Run]]]) -> list[str]:
    """One line per reachable machine; machines that cannot be reached are skipped."""
    reports = [report for report in reports if not report.error]
    if not reports:
        return ["No fleet machine reachable."]
    width = max(len(report.name) for report in reports)
    lines = [f"{'MACHINE':<{width}}  {'LOAD':>7}  {'GPUS':<20}  {'TEMP °C':<17}  RUNNING"]
    for report in reports:
        load = f"{report.load:.0f}/{report.cores}"
        gpus = " ".join(f"{gpu[0]}%" for gpu in report.gpus) or "-"
        if report.gpus:
            gpus += (
                f" {sum(gpu[1] for gpu in report.gpus) / 1024:.0f}/{sum(gpu[2] for gpu in report.gpus) / 1024:.0f}GB"
            )
        temperatures = []
        if report.cpu_temperature is not None:
            temperatures.append(f"cpu {report.cpu_temperature:.0f}")
        if report.gpus:
            temperatures.append("gpu " + " ".join(str(gpu[3]) for gpu in report.gpus))
        temperature = " ".join(temperatures) or "-"
        live = split[report.name][0]
        entries = [describe(process, live) for process in report.processes] or ["idle"]
        lines.append(f"{report.name:<{width}}  {load:>7}  {gpus:<20}  {temperature:<17}  {entries[0]}")
        lines += [f"{'':<{width}}  {'':>7}  {'':<20}  {'':<17}  {entry}" for entry in entries[1:]]
    return lines


def run_ps(clean: bool = False) -> int:
    fleet_path = find_repo_root() / "fleet.toml"
    if not fleet_path.exists():
        print(f"No fleet.toml at {fleet_path}.")
        return 1
    machines = list({machine.name: machine for machine in load_fleet(fleet_path).machines}.values())
    reports, split, orphans = survey(machines)
    print("\n".join(format_table(reports, split)))
    stale = [run for _, machine_stale in split.values() for run in machine_stale] + orphans
    if stale and clean:
        print(f"\nMarked {end_runs(stale)} stale MLflow runs KILLED.")
    elif stale:
        print(
            f"\n{len(stale)} MLflow runs are marked RUNNING with no process behind them; `kego ps --clean` ends them."
        )
    return 0
