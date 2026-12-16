FROM rust:1-bookworm

# build-essential/pkg-config: cc + make are needed to build the bundled
# GMP/MPFR sources used by rug (gmp-mpfr-sys). `time`: GNU time for the
# wall-clock / peak-RSS benchmark commands in the README. openssh-server
# is also added by the sshd devcontainer feature; listing it here keeps
# plain `docker build` images ssh-able too.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential pkg-config time openssh-server \
 && mkdir -p /run/sshd \
 && rm -rf /var/lib/apt/lists/*
