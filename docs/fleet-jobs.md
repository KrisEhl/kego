# Fleet jobs: run any challenge's work on any machine

A challenge declares its long-running work as **jobs** in its `kego.toml`. kego runs a job
here or on any machine in `fleet.toml`, records it as one MLflow run on the hub, and brings its
results back in one of three ways (`collect`):

| `collect` | Results are | Brought back by | Example |
|---|---|---|---|
| `solutions` | one best solution per instance | kego: pull before, publish after each repetition | Santa 2026 (`crunch`) |
| `registry` | trained models | the job itself (model registry, league ratings) | Pokemon TCG (`train`, `league`) |
| `none` | logs and metrics only | the MLflow run | quick experiments |

## Commands

```bash
kego job init --task my-challenge [--kind solutions|registry]   # write kego.toml (+ plugin) template
kego job list --task my-challenge                                # jobs, commands and defaults
kego job run crunch --task santa-2026                            # run here (repeats until stopped)
kego job run crunch --task santa-2026 --set seconds=20 --repetitions 3
kego job run crunch --task santa-2026 --target omarchyd --ref HEAD   # run a commit on a fleet machine
kego logs omarchyd <run> --tail   ·   kego cancel omarchyd               # follow or stop it

kego solutions status --task santa-2026   # what each machine published, and its total
kego solutions pull --task santa-2026     # merge the fleet's best into the local store
kego solutions publish --task santa-2026  # publish the local store
```

`--target` ships the working tree (or, with `--ref`, the given commit, so development
elsewhere never leaks into a long run) with rsync, then starts the job over SSH. `outputs/`,
`data/` and `.venv` are never shipped or deleted, so a machine keeps its own store and data.

## Declaring jobs

```toml
[jobs.crunch]
description = "one improvement pass over every puzzle"
command = "uv run python improve.py --seconds {seconds} --seed {seed} {engine_flags}"
defaults = { seconds = "10", engine_flags = "" }
repeat = true          # run again with the next seed until stopped or --repetitions
collect = "solutions"
```

`{name}` placeholders come from `defaults`, then `--set name=value`, and `{seed}` is filled per
repetition (by default from a per-machine block, so machines never share seeds). Values are
substituted before the command is split, so one value may carry several flags, and an empty
value disappears.

## Search challenges: the solutions plugin

For `collect = "solutions"`, add `[solutions] plugin = "kego_plugin:Plugin"` and implement
`kego.solutions.SolutionPlugin` in `kego_plugin.py` (the template has the skeleton):

```python
class Plugin(SolutionPlugin):
    direction = "minimize"                      # or "maximize"
    def load(self) -> dict[str, Any]: ...       # local best solution per instance id
    def save(self, solutions) -> None: ...      # write the store (and submission file)
    def score(self, instance_id, solution) -> float: ...   # exact validation; raise if invalid
```

Around each repetition kego pulls the stores the fleet published most recently, keeps the better
**valid** solution per instance (every incoming solution is re-scored by `score`), and after the
command publishes the local store as the run's `solutions/best.json` artifact. Merging is
order-independent and idempotent, so any number of machines can run without coordinating.

## Adding a machine

On the new machine: clone the repo, `uv sync`, put the challenge data under `data/`, and run
`make fleet-register` to append it to `fleet.toml` (commit that). Jobs can then target it by name.
