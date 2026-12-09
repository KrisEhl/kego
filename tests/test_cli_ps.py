"""``kego ps``: parsing a machine's report, folding job trees, and telling live runs from stale."""

from kego.cli.commands import ps
from kego.cli.commands.ps import Run, format_table, parse_report, short_time, split_runs
from kego.fleet import Machine

RUN_ID = "b528e4609f5f4d6689d96b0e8dcc4371"
REPORT = f"""CORES 24
LOAD 21.5
GPU 69, 2400, 24576, 71
GPU 0, 400, 24576, 45
CPUTEMP 91875
CPUTEMP 94500
PROC 100 1 01:00:00 0.0 bash -lc cd santa && nohup bash -lc 'exec env KEGO_MLFLOW_RUN_ID={RUN_ID} uv run kego job run gpu-walk --task santa-2026'
PROC 101 100 01:00:00 0.0 uv run kego job run gpu-walk --task santa-2026
PROC 102 101 01:00:00 0.5 python kego job run gpu-walk --task santa-2026
PROC 103 102 00:10:00 1.0 python kick.py --seconds 60
PROC 104 103 00:05:00 2200.0 /home/k/santa/engine/target/release/elf-engine --input tasks.jsonl
PROC 200 1 06:35 0.0 bash /tmp/bench_queue.sh
PROC 300 1 05:00:00 0.1 /usr/bin/python3 /usr/share/omarchy/screensaver.py
PROC 400 1 02:00:00 3.0 /usr/bin/vim notes.txt
"""


def test_parse_report_folds_job_trees_and_drops_non_work():
    report = parse_report("omarchyd", REPORT)
    assert (report.cores, report.load, report.jobs) == (24, 21.5, 1)
    assert report.gpus == [(69, 2400, 24576, 71), (0, 400, 24576, 45)]
    assert report.cpu_temperature == 94.5
    assert report.run_ids == {RUN_ID}
    by_pid = {process.pid: process for process in report.processes}
    assert sorted(by_pid) == [100, 200]  # screensaver (system path) and vim (not work) are gone
    assert by_pid[100].children == 4 and by_pid[100].cpu == 2201.5
    assert by_pid[100].command == "uv run kego job run gpu-walk --task santa-2026"  # launcher shows its job


def test_split_runs_matches_ids_and_keeps_unreachable_machines_alone():
    report = parse_report("omarchyd", REPORT)
    live_run = Run(RUN_ID, "omarchyd", "gpu-walk", 3.0)
    old = [Run("a" * 32, "omarchyd", "crunch", 1.0), Run("b" * 32, "omarchyd", "kick", 2.0)]
    assert split_runs(report, [live_run, *old]) == ([live_run], old[::-1])  # stale newest first
    unreachable = parse_report("omarchyl", "")
    unreachable.error = "offline"
    assert split_runs(unreachable, old) == (old, [])


def test_job_without_known_run_id_keeps_its_newest_run_live():
    report = parse_report("mac", "PROC 10 1 03:00 50.0 python kego job run crunch --task santa-2026\n")
    newer, older = Run("c" * 32, "mac", "crunch", 5.0), Run("d" * 32, "mac", "crunch", 1.0)
    assert split_runs(report, [older, newer]) == ([newer], [older])


def test_table_has_one_line_per_machine():
    report = parse_report("omarchyd", REPORT)
    offline = parse_report("omarchyl", "")
    offline.error = "offline"
    live_run = Run(RUN_ID, "omarchyd", "gpu-walk", 3.0)
    lines = format_table([report, offline], {"omarchyd": ([live_run], []), "omarchyl": ([], [])})
    assert lines[1].split() == [
        "omarchyd",
        "22/24",
        "69%",
        "0%",
        "3/48GB",
        "cpu",
        "94",
        "gpu",
        "71",
        "45",
        "job",
        "gpu-walk",
        "[santa-2026]",
        "run",
        "b528e460",
        "(1h00m,",
        "22",
        "cores)",
    ]
    assert lines[2].endswith("bash /tmp/bench_queue.sh (6m, 0 cores)")
    assert len(lines) == 3  # the offline machine is skipped


def test_short_time():
    assert [short_time(text) for text in ("06:35", "01:00:02", "2-03:04:05")] == ["6m", "1h00m", "2d3h"]


def test_offline_tailnet_host_is_not_tried(monkeypatch):
    def no_ssh(*arguments, **keywords):
        raise AssertionError("ssh to an offline host")

    monkeypatch.setattr(ps.subprocess, "run", no_ssh)
    machine = Machine(name="omarchyl", ssh="kristian@omarchyl", role="gpu", repo="/home/kristian/projects/kego")
    assert ps.query_machine(machine, "mac", frozenset({"omarchyl"})).error == "offline"
