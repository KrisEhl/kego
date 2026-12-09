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

FIRST_SEED ?= 100
LAST_SEED ?= 999

# Run passes with consecutive seeds until LAST_SEED (or Ctrl-C); every pass keeps its gains.
crunch:
	for seed in $$(seq $(FIRST_SEED) $(LAST_SEED)); do uv run python improve.py --seconds $(SECONDS_PER_PUZZLE) --seed $$seed || break; done

# Merge another machine's store: make merge FROM=/path/to/best_scored.json
merge:
	uv run python merge.py --from $(FROM)

test:
	uv run pytest tests -q -n0
	cd engine && cargo test --release --quiet

# --with six: kaggle 2.2.5 imports six but does not declare it (https://github.com/Kaggle/kaggle-cli/issues/1248).
submit:
	uv tool run --with six kaggle competitions submit -c santa-2026 -f $(SUBMISSION) -m "$(MESSAGE)"

submissions:
	uv tool run --with six kaggle competitions submissions -c santa-2026 | head -8

.PHONY: solve improve crunch merge test submit submissions
