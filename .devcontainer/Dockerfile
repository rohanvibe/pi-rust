FROM mcr.microsoft.com/devcontainers/rust:1-bookworm

# GitHub Codespaces' SSH key injection targets the devcontainer's
# remoteUser; root and vscode both failed here, while the universal
# Codespaces image's `codespace` user is the known-good configuration —
# so mirror it exactly. build-essential/pkg-config: cc + make are needed
# to build the bundled GMP/MPFR sources used by rug (gmp-mpfr-sys).
# `time`: GNU time for the wall-clock / peak-RSS benchmark commands.
USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential pkg-config time sudo m4 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -s /bin/bash codespace \
 && echo "codespace ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/codespace \
 && mkdir -p /home/codespace/.ssh \
 && chown -R codespace:codespace /home/codespace/.ssh \
 && chmod 700 /home/codespace/.ssh
USER codespace
