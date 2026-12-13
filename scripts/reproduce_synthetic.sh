#!/usr/bin/env bash
# One Gaussian in d = 8 and d = 32 with log-scale spreads 2, 4, 6, 8: 128 runs of 2000 epochs on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/run_jobs.py experiments/jobs/synthetic.txt "${WORKERS:-8}"
