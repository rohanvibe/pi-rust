FROM mcr.microsoft.com/devcontainers/rust:1-bookworm

# Microsoft's Rust devcontainer image ships a `vscode` user, which is the
# user GitHub Codespaces injects its SSH key for (root injection fails) —
# so the image stays Codespaces-ready; we only add build extras on top.
# build-essential/pkg-config: cc + make are needed to build the bundled
# GMP/MPFR sources used by rug (gmp-mpfr-sys). `time`: GNU time for the
# wall-clock / peak-RSS benchmark commands in the README.
USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential pkg-config time \
 && rm -rf /var/lib/apt/lists/*
USER vscode
