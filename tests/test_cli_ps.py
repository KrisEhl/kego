"""``kego ps``: parsing a machine's report and folding job trees."""

from kego.cli.commands.ps import format_report, parse_report

REPORT = """CORES 24
LOAD 21.5
GPU 69, 2400, 24576
GPU 0, 400, 24576
PROC 100 1 01:00:00 0.0 bash -lc cd santa && nohup bash -lc 'uv run kego job run gpu-walk --task santa-2026'
PROC 101 100 01:00:00 0.0 uv run kego job run gpu-walk --task santa-2026
PROC 102 101 01:00:00 0.5 python kego job run gpu-walk --task santa-2026
PROC 103 102 00:10:00 1.0 python kick.py --seconds 60
PROC 104 103 00:05:00 2200.0 /home/k/santa/engine/target/release/elf-engine --input tasks.jsonl
PROC 200 1 00:03:00 0.0 bash /tmp/bench_queue.sh
PROC 300 1 05:00:00 0.1 /usr/bin/python3 /usr/share/omarchy/screensaver.py
PROC 400 1 02:00:00 3.0 /usr/bin/vim notes.txt
"""


def test_parse_report_folds_job_trees_and_drops_non_work():
    report = parse_report("omarchyd", REPORT)
    assert (report.cores, report.load) == (24, 21.5)
    assert report.gpus == [(69, 2400, 24576), (0, 400, 24576)]
    by_pid = {process.pid: process for process in report.processes}
    assert sorted(by_pid) == [100, 200]  # screensaver (system path) and vim (not work) are gone
    job = by_pid[100]
    assert job.children == 4 and job.cpu == 2201.5
    assert job.command == "uv run kego job run gpu-walk --task santa-2026"  # launcher shows its job


def test_format_report_shows_runs_per_live_job_and_counts_stale_ones():
    report = parse_report("omarchyd", REPORT)
    lines = format_report(report, [("b528e4609f5f", "gpu-walk"), ("aaaa0000", "old"), ("bbbb1111", "older")])
    assert lines[0] == "omarchyd: load 21.5/24 cores  GPU 2.3/24 GB 69%  0.4/24 GB 0%"
    assert "  MLflow RUNNING b528e460 gpu-walk" in lines
    assert lines[-1] == "  (2 more MLflow runs marked RUNNING with no kego job process: stale)"


def test_unreachable_machine_reports_its_error():
    report = parse_report("omarchyl", "")
    report.error = "ssh: connect to host omarchyl port 22: Operation timed out"
    assert format_report(report, []) == ["omarchyl: ssh: connect to host omarchyl port 22: Operation timed out"]
