SUBMISSION := outputs/submission_scored.csv
MESSAGE ?= $(shell git rev-parse --short HEAD) local $(shell uv run python -c "import json; print(sum(len(e[\"program\"]) for e in json.load(open(\"outputs/best_scored.json\")).values()))")

# Run all solvers on the scored puzzles and update outputs/best_scored.json + the submission CSV.
solve:
	uv run python solve.py

SECONDS_PER_PUZZLE ?= 3
SEED ?= 1

# Improve the stored best programs with the Rust engine (engine/), keeping only validated gains.
improve:
	uv run python improve.py --seconds $(SECONDS_PER_PUZZLE) --seed $(SEED)

# Improvement passes on any fleet machine, sharing the best programs through MLflow:
#   make crunch                      # here, until stopped
#   make crunch MACHINE=omarchyd     # on a fleet machine (ships the committed HEAD)
crunch:
	uv run kego job run crunch --task santa-2026 --set seconds=$(SECONDS_PER_PUZZLE) $(if $(MACHINE),--target $(MACHINE) --ref HEAD,)

# Fleet-wide best programs: who published what, and merging them into the local store.
fleet-status:
	uv run kego solutions status --task santa-2026

fleet-pull:
	uv run kego solutions pull --task santa-2026

test:
	uv run pytest tests -q -n0
	cd engine && cargo test --release --quiet

# --with six: kaggle 2.2.5 imports six but does not declare it (https://github.com/Kaggle/kaggle-cli/issues/1248).
submit:
	uv tool run --with six kaggle competitions submit -c santa-2026 -f $(SUBMISSION) -m "$(MESSAGE)"

submissions:
	uv tool run --with six kaggle competitions submissions -c santa-2026 | head -8

.PHONY: solve improve crunch fleet-status fleet-pull test submit submissions
