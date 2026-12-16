#!/usr/bin/env bash
# Runs automatically when a Codespace is created (postCreateCommand).
# Builds, tests, benchmarks, then pushes the log to branch
# `codespace-results` so results can be read without SSH access
# (gh codespace ssh key injection does not work with this custom image).
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=codespace-bench.log

{
  echo "=== machine ==="
  nproc
  free -h
  grep -m1 "model name" /proc/cpuinfo || true
  uname -a
  echo "=== build ==="
  cargo build --release --locked
  echo "=== test ==="
  cargo test --release --locked
  echo "=== compute 10M ==="
  /usr/bin/time -f 'wall=%es maxrss=%MkB' ./target/release/pi_engine compute 10M
  echo "=== compute 50M ==="
  /usr/bin/time -f 'wall=%es maxrss=%MkB' ./target/release/pi_engine compute 50M
} 2>&1 | tee "$LOG"

echo "=== pushing results branch ==="
git checkout -b codespace-results
git add "$LOG"
GIT_AUTHOR_NAME=codespace GIT_AUTHOR_EMAIL=codespace@localhost \
GIT_COMMITTER_NAME=codespace GIT_COMMITTER_EMAIL=codespace@localhost \
  git commit -m "Codespace benchmark results ($(date -u +%FT%TZ))"
git push -f origin codespace-results
