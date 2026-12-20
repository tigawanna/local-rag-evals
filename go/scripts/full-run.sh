#!/usr/bin/env bash
# Fills the variant files (../.cache/index) with vectors for every dataset and
# sweep, then writes the reports into results/. Embedding is the slow part
# (hours on a laptop CPU); every batch is written to the files as it
# finishes, so rerunning after an interruption resumes where it stopped.
# Run it detached so it survives closing the terminal:
#   setsid nohup scripts/full-run.sh > .cache/full-run.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
go build -o .cache/eval ./cmd/eval

step() { echo; echo "=== $(date '+%H:%M:%S') $*"; }

# 1. Embed. Order: what the headline tables need first, scale last.
step embed scifact;   .cache/eval -corpus scifact   -embed-only
step embed synthetic; .cache/eval -corpus synthetic -embed-only
step embed repos;     .cache/eval -corpus repos     -embed-only
step bundle check;    .cache/eval -corpus synthetic -bundles 440m,740m -download > results/bundles.md
for n in 1000 10000 50000; do
  step embed synthetic@$n; .cache/eval -corpus synthetic -scale $n -embed-only
done

# 2. Reports (all vectors stored now: seconds to minutes).
step report; .cache/eval -corpus scifact,synthetic,repos -out results
step scale;  .cache/eval -corpus synthetic -scale 1000,10000,50000 -out results
step done
