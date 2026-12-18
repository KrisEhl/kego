# ConStellaration (Proxima Fusion stellarator benchmarks)

Not a Kaggle competition: three optimization benchmarks with a public leaderboard on
Hugging Face. You submit one stellarator plasma boundary (80 Fourier coefficients) per
problem, and a VMEC++ ideal-MHD solve scores it.

- Paper: Cadena et al., NeurIPS 2025 D&B, https://arxiv.org/abs/2506.19583
- Code: https://github.com/proximafusion/constellaration (MIT)
- Data: https://huggingface.co/datasets/proxima-fusion/constellaration (~600 MB default config)
- Leaderboard: https://huggingface.co/spaces/proxima-fusion/constellaration-bench
- Follow-up for coils: CoilStellaration, https://arxiv.org/abs/2611.12689

## Problems (constellaration==0.2.6, the leaderboard's frozen version)

| Problem | Objective | Constraints (1 % relative tolerance) | Score |
|---|---|---|---|
| `geometrical` | min max elongation | aspect ratio ≤ 4, avg triangularity ≤ −0.5, edge ι/Nfp ≥ 0.3 | 1 − (elong − 1)/9 |
| `simple_to_build` | max min normalized ∇B scale length | AR ≤ 10, ι/Nfp ≥ 0.25, log10 QI ≤ −4, mirror ≤ 0.2, elong ≤ 5 | L∇B / 20 |
| `mhd_stable` | Pareto: max L∇B, min AR (list of boundaries) | ι/Nfp ≥ 0.25, log10 QI ≤ −3.5, mirror ≤ 0.25, flux compression ≤ 0.9, vacuum well ≥ 0 | hypervolume, ref (1, 20) |

Infeasible designs score 0. Paper baselines (ALM-NGOpt, cluster-sized budget): 0.969 / 0.431 / 130.0.
The best public geometric score we know of is 0.9763 (Weißberg et al., arXiv 2608.28224, May 2026 snapshot).

## Setup

Not a uv workspace member: constellaration pins old versions of pandas, scikit-learn,
matplotlib and datasets, and the workspace is on Python 3.13. It gets its own venv.

```bash
brew install netcdf                      # macOS; Ubuntu: apt install libnetcdf-dev
cd competitions/constellaration
uv venv .venv --python 3.12
CMAKE_PREFIX_PATH=/opt/homebrew uv pip install --python .venv/bin/python -r pyproject.toml
# data (only needed for screen.py)
mkdir -p ../../data/constellaration && cd ../../data/constellaration
for i in 0 1 2; do curl -sLO "https://huggingface.co/datasets/proxima-fusion/constellaration/resolve/main/data/train-0000$i-of-00003.parquet"; done
```

## Scripts

- `screen.py`: applies each problem's feasibility check and score to the stored dataset
  metrics (no VMEC++ calls, 7 s). Writes `output/<problem>.json` if anything is feasible.
- `alm_baseline.py`: the reference augmented-Lagrangian + Nevergrad NGOpt optimizer from
  `optimization_examples/`, with laptop budgets, a wall-clock limit, per-iteration
  checkpoints, and a final official high-fidelity score. Writes the submission file
  `output/<problem>.json`, plus `_result.json`, `_log.json` and `_current.json`.

Submission file format: the boundary's `SurfaceRZFourier.model_dump_json()` for the
single-objective problems; a JSON list of those strings for `mhd_stable`.

## Timing (M-series Mac, 14 cores)

- Low-fidelity forward model (used inside the optimizer): about 0.5 s per design.
- Official high-fidelity evaluation: about 60 s per design.

## Log

### 2026-12-17: setup and first baseline

- Screening: 158,685 rows have metrics, and **none is feasible for any of the three
  problems**. The closest designs still violate a constraint by 20–27 % (relative).
  So the dataset is training data for surrogates and generative models, not a pool of
  ready answers. Constraints that are rarely met: geometric AR ≤ 4 (0.3 % of rows),
  simple-to-build mirror ≤ 0.2 (0 %), MHD log10 QI ≤ −3.5 (0.1 %).
- Baseline 1, run 1 (`--workers 12 --hours 1.75`, before the thread fix): 7 outer
  iterations / 4,200 low-fidelity evaluations in 67 min. Max raw constraint violation
  0.48 → 0.019, max elongation ≈ 3.8 (score ≈ 0.69 if it turns out feasible). Stopped
  by the 2 h background-job limit during iteration 8; design saved in
  `output/run1/geometrical_current.json`. **Not yet scored at high fidelity**: the
  check ran > 30 min, but the Mac was asleep for much of that time (see below), so
  this says nothing about the design.
- Speed problems found: (1) constellaration sets VMEC++ to 16 threads per call, so 12
  workers oversubscribed 14 cores; fixed with `VmecPresetSettings(multithreaded=False)`.
  (2) The laptop was on battery and went to sleep with only short maintenance wakes
  (`pmset -g log`), which stalled run 2 and the scoring. Run long jobs on mains power
  with `caffeinate -i`, or on the Ray cluster.
- Run 2 stopped before its first iteration for that reason. No submission yet.

### 2026-12-18: runs on omarchyd, first feasible design

- omarchyd has no NetCDF and no sudo, so runs use Docker:
  `docker build -t constellaration:0.2.6 .` with the `Dockerfile` in
  `~/constellaration-baseline` (python:3.12-bookworm + libnetcdf-dev, cmake, ninja,
  gfortran, lapack, eigen). Then `docker run -v $PWD:/work constellaration:0.2.6 ...`.
  A high-fidelity evaluation takes 4–6 min there with the machine otherwise loaded.
- Run 1's design at high fidelity: AR 4.011, triangularity −0.481, ι/Nfp 0.309.
  Triangularity misses by 3.8 % (tolerance 1 %), so score 0.
- **The low-fidelity optimizer is not optimistic.** On the same design the low- and
  high-fidelity triangularity agree to 4 digits. What misled me: the reference
  `objective_constraints` returns *raw* differences (e.g. triangularity + 0.5), while
  feasibility uses *normalized* ones (divided by |bound|). A raw 0.019 on triangularity
  is 3.8 % normalized. The run had simply not converged; triangularity is the last
  constraint to close.
- Added `--margin` (tighten bounds for the optimizer only), `--init` (warm start) and
  `--bounds-initial`. Runs 4 (fresh) and 5 (warm start from run 1) used `--margin 0.04`,
  11 workers each, 2.5 h. Run 5's warm start did worse (elongation went up, violations
  slow to close). Run 4 after 6 iterations / 5,400 evals: elongation 3.662,
  triangularity −0.4926 (1.48 % violation).
- Polish: a one-coefficient scan around run 4's design (low fidelity, 37 evals, ~1 min)
  found `z_sin[m=3, n=0] += 0.005`, which closes triangularity. High fidelity:
  AR 3.830, triangularity −0.5055, ι/Nfp 0.3074, max elongation 3.684,
  **feasible, score 0.7018**. Saved as `output/submission/geometrical.json`. Best known
  score is ≈ 0.976, so this is a weak but valid baseline.
- Run 4's own final design (7 iterations, scored automatically at the deadline):
  max elongation 3.656, feasibility 0.0, **score 0.7049**, slightly better than the
  polished one (`output/submission/geometrical_run4_final.json`).
- Submitted both to the leaderboard Space as `aldisued` (geometrical): the polished one at 12:49 UTC, then run 4's final one
  shortly after. The upload of the first is confirmed in
  `proxima-fusion/constellaration-bench-submissions` (identical coefficients,
  `evaluated: False` at upload). Submission is three Gradio calls in one client
  session: `/lambda` (username) → `/submit_boundary` → `/evaluate_boundary`.

### Next

1. Better scores need a better optimizer, not more of this one: e.g. gradient-based
   (VMEC++ has adjoints in newer releases), or the generative/surrogate route in the
   Bonn paper (arXiv 2608.28224).
