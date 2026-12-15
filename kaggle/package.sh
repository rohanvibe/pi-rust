#!/usr/bin/env bash
# Builds ../kaggle-pi.zip from this folder, excluding build artifacts.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$(dirname "$HERE")/kaggle-pi"

python3 - "$HERE" "$OUT" <<'PY'
import os
import sys
import zipfile

src, out = sys.argv[1], sys.argv[2]
zip_path = out + ".zip"

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in (".git", "target", "__pycache__")]
        for name in files:
            if name.endswith(".zip"):
                continue
            path = os.path.join(root, name)
            arc = os.path.relpath(path, src)
            z.write(path, arc)

print(f"created {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
PY
