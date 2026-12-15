#!/usr/bin/env bash
# Run the prebuilt pi_engine from the attached `pi-rust-bin` dataset.
# No Rust install, no rebuild. Attach the dataset first (Add Input -> pi-rust-bin).
# Usage: ./run_prebuilt.sh [digits]   (default 50M)
set -euo pipefail
DIGITS="${1:-50M}"

BIN="$(find /kaggle/input -maxdepth 3 -type f -name pi_engine 2>/dev/null | head -n1 || true)"
if [ -z "${BIN}" ]; then
    echo "ERROR: prebuilt binary not found. Attach the dataset: Add Input -> pi-rust-bin" >&2
    exit 1
fi

cp -f "${BIN}" /kaggle/working/pi_engine
chmod +x /kaggle/working/pi_engine
exec /kaggle/working/pi_engine compute "${DIGITS}" --kaggle
