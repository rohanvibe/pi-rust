#!/usr/bin/env bash
# End-to-end Kaggle CLI setup: upload the source as a private dataset, then
# push + run the 1B-digit notebook. Requires ~/.kaggle/kaggle.json (or the
# KAGGLE_USERNAME / KAGGLE_KEY environment variables).
#
# Usage:
#   ./cli_setup.sh            # CPU notebook (4 cores / 30 GB) - default, safe
#   ./cli_setup.sh tpu        # default TPU (TpuV5E8); more cores if available
#   ./cli_setup.sh no-run     # save the notebook without executing it
#
# Note: the old "TPU VM v3-8" (tpu1vmv38) is retired on Kaggle and is silently
# replaced by the default TPU, so we do not request it by name.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/.local/bin:$PATH"

MODE="${1:-cpu}"

if ! command -v kaggle >/dev/null 2>&1; then
    echo "ERROR: kaggle CLI not found. Install with:" >&2
    echo "  python3 -m pip install --user --break-system-packages kaggle six" >&2
    exit 1
fi

# --- credentials -----------------------------------------------------------
USERNAME="${KAGGLE_USERNAME:-}"
if [ -z "${USERNAME}" ] && [ -f "$HOME/.kaggle/kaggle.json" ]; then
    USERNAME="$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')"
fi
if [ -z "${USERNAME}" ]; then
    echo "ERROR: no Kaggle credentials found." >&2
    echo "Place your API token at ~/.kaggle/kaggle.json (Account -> Create New API Token)," >&2
    echo "or export KAGGLE_USERNAME and KAGGLE_KEY." >&2
    exit 1
fi
echo "Kaggle user: ${USERNAME}"

DATASET_SLUG="${USERNAME}/pi-rust-kaggle"
KERNEL_SLUG="${USERNAME}/pi-rust-1b"

# --- stage a clean copy (no target/, no zip) -------------------------------
STAGE="$(mktemp -d /tmp/opencode/pi-rust-kaggle.XXXXXX)"
trap 'rm -rf "${STAGE}"' EXIT
cp -a "${HERE}/Cargo.toml" "${HERE}/Cargo.lock" "${HERE}/src" "${HERE}/.cargo" \
      "${HERE}/README_KAGGLE.md" "${HERE}/kaggle_pi.ipynb" "${HERE}/run_kaggle.sh" \
      "${STAGE}/"

# --- dataset metadata + upload --------------------------------------------
cat > "${STAGE}/dataset-metadata.json" <<EOF
{
  "title": "pi-rust-kaggle",
  "id": "${DATASET_SLUG}",
  "licenses": [{ "name": "CC0-1.0" }]
}
EOF

echo "=== Uploading dataset ${DATASET_SLUG} ==="
# -r zip is required: the default dir-mode "skip" drops src/ and .cargo/.
if kaggle datasets create -p "${STAGE}" -r zip -q; then
    echo "Dataset created."
else
    echo "Create failed (likely already exists); pushing a new version..."
    kaggle datasets version -p "${STAGE}" -r zip -m "Update pi-rust Kaggle source" -q
fi

# --- kernel metadata -------------------------------------------------------
ENABLE_TPU=false
ACC_ARGS=()
case "${MODE}" in
    tpu)
        ENABLE_TPU=true
        ACC_ARGS=(--accelerator TpuV5E8)
        ;;
    no-run)
        ACC_ARGS=(--no-run)
        ;;
    cpu|"")
        ;;
    *)
        echo "Unknown mode '${MODE}'. Use: cpu | tpu | no-run" >&2
        exit 1
        ;;
esac

cat > "${STAGE}/kernel-metadata.json" <<EOF
{
  "id": "${KERNEL_SLUG}",
  "title": "Pi Rust 1B",
  "code_file": "kaggle_pi.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": false,
  "enable_tpu": ${ENABLE_TPU},
  "enable_internet": true,
  "dataset_sources": ["${DATASET_SLUG}"],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
EOF

echo "=== Pushing notebook ${KERNEL_SLUG} (mode=${MODE}) ==="
kaggle kernels push -p "${STAGE}" "${ACC_ARGS[@]}"

echo
echo "Done. Follow the run with:"
echo "  kaggle kernels status ${KERNEL_SLUG}"
echo "  kaggle kernels output ${KERNEL_SLUG} -p /tmp/opencode/pi-output"
echo "Web: https://www.kaggle.com/code/${KERNEL_SLUG}"
