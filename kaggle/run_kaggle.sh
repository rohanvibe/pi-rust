#!/usr/bin/env bash
# One-shot Kaggle runner. Copy this folder to /kaggle/working first if you are
# running from a read-only /kaggle/input dataset.
set -euo pipefail

cd "$(dirname "$0")"
DIGITS="${1:-1B}"

echo "=== resources ==="
echo "cores: $(nproc)"
free -h

export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    echo "=== installing Rust ==="
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH"
fi

echo "=== building (native CPU) ==="
cargo build --release --locked --features mimalloc

echo "=== computing ${DIGITS} digits ==="
exec ./target/release/pi_engine compute "${DIGITS}" --kaggle
