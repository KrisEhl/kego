SUBMISSION := outputs/submission_scored.csv
MESSAGE ?= $(shell git rev-parse --short HEAD) local $(shell uv run python -c "import json; print(sum(len(e[\"program\"]) for e in json.load(open(\"outputs/best_scored.json\")).values()))")

# Run all solvers on the scored puzzles and update outputs/best_scored.json + the submission CSV.
solve:
	uv run python solve.py

test:
	uv run pytest tests -q -n0

# --with six: kaggle 2.2.5 imports six but does not declare it (https://github.com/Kaggle/kaggle-cli/issues/1248).
submit:
	uv tool run --with six kaggle competitions submit -c santa-2026 -f $(SUBMISSION) -m "$(MESSAGE)"

submissions:
	uv tool run --with six kaggle competitions submissions -c santa-2026 | head -8

.PHONY: solve test submit submissions
