#!/usr/bin/env bash
# Runs every AutoML baseline in sequence (heart first, then fraud), about 14 hours on a laptop.
# Finished sizes are skipped, so rerunning this script resumes an interrupted batch.
# Start detached:  nohup caffeinate -i automl/run_all.sh > benchmark/logs/automl.log 2>&1 &
set -u
cd "$(dirname "$0")"
for dataset in heart fraud; do
    for framework in flaml autogluon; do
        echo "=== $dataset $framework $(date '+%F %T')"
        uv run python automl_runner.py --dataset "$dataset" --framework "$framework" || echo "=== $dataset $framework failed"
    done
done
echo "=== all done $(date '+%F %T')"
