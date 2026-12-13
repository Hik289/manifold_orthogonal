#!/usr/bin/env bash
# Mixture classifiers (4 Gaussians per class) on four tabular data sets and three image data sets: 112 runs.
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/run_jobs.py experiments/jobs/classifiers.txt "${WORKERS:-8}"
