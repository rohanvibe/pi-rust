# Kaggle-tuned π engine

This is a **standalone copy** of the project one directory up, tuned for Kaggle
notebooks. The original project is untouched.

It is still the same exact algorithm: **monolithic Chudnovsky binary splitting**,
no truncation, no chunked/streaming rewrite, no lossy shortcuts, and **no disk
output**. The 1,000,000,000-digit decimal string stays in RAM.

---

## Why Kaggle

Kaggle's free notebooks give more than this 8 GB desktop:

| Accelerator | Cores | RAM | Session limit |
|:---|---:|---:|---:|
| **None (CPU)** | 4 | 30 GB | 12 h |
| **TPU (default, `TpuV5E8`)** | varies | varies | 9 h |

> **Accelerator note:** the old **TPU VM v3-8** (96 cores / 330 GB) has been
> **retired** on Kaggle. Requesting it now silently lands on the default TPU
> (`TpuV5E8`), whose host specs differ. The **CPU notebook (4 cores / 30 GB)**
> is the reliable, guaranteed option and still fits 1B digits. The engine reads
> the actual RAM/cores at startup and sizes its multiply gates accordingly, so
> it adapts to whichever host it gets.

The memory wall we measured for 1B digits is the root-sized FFT scratch inside
Malachite (~10–14 GB per top-tier multiply), plus the tree and the 1 GB output
string. The 30 GB CPU notebook fits that. A larger-RAM TPU host can overlap
several such multiplies, and `--kaggle` scales up automatically when it sees the
extra memory.

---

## What is different in this copy

Everything below preserves exactness; none of it changes the mathematics.

1. **`--kaggle` mode**
   - Uses **every detected core** as a split worker (instead of `cores - 1`).
     The overlapped integer square root still runs on its own thread.
   - Sets `PI_MUL_CONCURRENCY` to the worker count, so the small-multiply gate
     does not throttle a 96-core machine at the original 3-slot default.
   - Reads the smaller of `/proc/meminfo` and the cgroup memory limit (so a
     containerised 30 GB session is never mistaken for its 330 GB host) and
     scales the multiply gates:
     - 30 GB CPU notebook → **1 huge slot, 4 large slots**
     - ≥200 GB host (large TPU) → **4 huge slots, 16 large slots**
   - Prints the detected configuration at startup.
   - Auto-enables when `/kaggle/working` exists or `KAGGLE_KERNEL_RUN_TYPE` is
     set; you can also pass `--kaggle` explicitly.

2. **Multiple huge multiply slots** (`PI_MUL_HUGE_SLOTS`)
   - Previously the top tier was a boolean exclusive lock.
   - Now `PI_MUL_HUGE_SLOTS=4` lets independent root-sized products overlap on a
     machine with enough RAM, while still draining smaller tiers first.
   - Default remains 1, which is what a small machine needs.

3. **Scheduling knobs** (defaults match the original)
   - `PI_LEAF_BLOCK` (default 64)
   - `PI_PAR_MIN_TERMS` (default 2048)
   - `PI_PAR_COMBINE_TERMS` (default 32768)

4. **Removed a redundant full-size clone**
   - `combine_final_owned` used to call `rq.clone()` and then
     `Integer::from(&rq2)`, copying the largest operand twice. It now forms `Q`
     first and moves the original `rq` into the `Integer`, saving one
     Q-sized allocation/copy per final combine.

5. **Faster large-index leaf construction**
   - `q_k = k^3 * C` used to fall back to `Natural::pow(3)` for `k > ~3.1e7`.
     At 1B digits about half the ~70.5M terms take that path. It now computes
     `k^3` in `u128` and does one small `Natural` multiply, which is exact and
     much cheaper.

6. **`mimalloc` allocator** (`--features mimalloc`)
   - Build with `cargo build --release --features mimalloc` to use mimalloc
     instead of the system allocator. Big-integer math is allocation-heavy and
     mimalloc typically reduces allocation latency. Opt-in; the default build
     uses the system allocator.
   - The Kaggle notebook builds with `--features mimalloc` by default.

7. **Kaggle-aware scheduling defaults** (`PI_KAGGLE=1` / `--kaggle`)
   - `PI_LEAF_BLOCK`: 128 (was 64) — fewer, bigger leaf tasks reduce rayon
     scheduling overhead.
   - `PI_PAR_MIN_TERMS`: 512 (was 2048) — exposes more parallelism on
     many-core machines.
   - `PI_PAR_COMBINE_TERMS`: 16384 (was 32768) — more parallel combines.
   - All still overridable via environment variables.

8. **Radix converter auto-selection**
   - The notebook benchmarks Malachite's `std` vs the parallel `pdc` converter
     at 10M digits and picks the faster one for the big run. On the 30 GB CPU
     notebook it keeps `std` (pdc's precomputed division data is unvalidated at
     1B+ digits within that memory budget).

The original memory-saving work is retained: root-`P` elimination, owned tree
reduction, consumed-tree division, and the size-tiered multiply gate.

---

## Local validation

On this 4-core / 8 GB machine, under the same system load:

| Run | Time | Peak RSS |
|:---|---:|---:|
| Original, 50M | 39.50 s | 1459.1 MB |
| This copy, 50M, default (3 workers) | 39.93 s | 1410.8 MB |
| This copy, 50M, `--kaggle` (4 workers, 4 large slots) | 39.69 s | 1453.2 MB |

So the 4-core behaviour is unchanged within run-to-run variance (~1%), with a
few percent lower peak RAM. `cargo test --release` passes all 10 tests. The
real gains are on Kaggle's 96-core / 330 GB TPU VM, where the original 3-slot
small gate and single huge slot would leave most of the machine idle.

`10M` on this copy: ~4.8 s / ~373 MB (original baseline: 5.0 s / ~368 MB,
measured under different load).

---

## Set up Kaggle (UI, recommended)

1. Create a Kaggle account and **verify your phone number**. Internet access in
   notebooks requires phone verification.

2. **Create the dataset**
   - Go to **Datasets → New Dataset**.
   - Upload `../kaggle-pi.zip` (run `./package.sh` in this folder to create it),
     or upload this folder as a zip.
   - The zip root must contain `Cargo.toml`, `src/`, `.cargo/`, etc.
   - Name it `pi-rust-kaggle`, make it **Private**, and create it.

3. **Create the notebook**
   - **Code → New Notebook**.
   - **File → Import Notebook** and upload `kaggle_pi.ipynb` (or paste its cells).
   - **Settings**:
     - **Accelerator**: `TPU VM v3-8` for maximum speed, or `None` for the
       4-core / 30 GB CPU notebook.
     - **Internet**: **On**.
   - **Add Input → Datasets → pi-rust-kaggle**.

4. **Run**
   - Run the cells top to bottom, or **Save Version → Save & Run All** for a
     clean batch run with the full session budget.
   - The notebook installs Rust, builds with `target-cpu=native`, runs a 1M
     correctness check, optionally benchmarks the `pdc` radix converter, then
     runs 1B with `--kaggle`.

The first build takes a few minutes (Rust install + crates). Later sessions
rebuild from the dataset; `/kaggle/working` is not a persistent toolchain cache.

---

## Set up Kaggle (CLI, automated)

`cli_setup.sh` does the whole thing: uploads the source as a private dataset and
pushes + runs the 1B notebook. It reads your username from `~/.kaggle/kaggle.json`.

```bash
# 1. Install the CLI (already done on this machine)
python3 -m pip install --user --break-system-packages kaggle six

# 2. Add your API token: Kaggle -> Account -> Create New API Token,
#    then place the downloaded file here:
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# 3. Upload dataset + push and run the notebook
cd /path/to/pi-rust/kaggle
./cli_setup.sh          # CPU notebook (4 cores / 30 GB) - default, safe
# ./cli_setup.sh tpu    # default TPU (TpuV5E8) instead
# ./cli_setup.sh no-run # save the notebook without executing
```

Follow the run:

```bash
kaggle kernels status <username>/pi-rust-1b
kaggle kernels output <username>/pi-rust-1b -p /tmp/opencode/pi-output
```

> The old `TPU VM v3-8` is retired; `cli_setup.sh tpu` requests the current
> default TPU (`TpuV5E8`). The engine auto-adapts its gates to the detected RAM.

---

## Manual run (inside a notebook)

If you prefer not to use the notebook:

```bash
cp -a /kaggle/input/pi-rust-kaggle /kaggle/working/pi-rust-kaggle
cd /kaggle/working/pi-rust-kaggle

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
  | sh -s -- -y --profile minimal
export PATH="$HOME/.cargo/bin:$PATH"

cargo build --release --locked
./target/release/pi_engine compute 1B --kaggle
```

Or simply:

```bash
cd /kaggle/working/pi-rust-kaggle
./run_kaggle.sh 1B
```

---

## What to expect

- **CPU notebook (4 cores / 30 GB)**: roughly tens of minutes for 1B digits.
  Peak RSS should land well below 30 GB; the engine prints the exact figure.
- **TPU VM (96 cores / 330 GB)**: much faster because the binary split uses all
  96 cores; the exact time depends on the host and memory bandwidth.

The summary prints:

- mathematical verification status and the first 50 digits,
- the last 10 digits,
- total elapsed time and **peak RSS**.

No decimal data is written to `/kaggle/working` or anywhere else.

---

## Tuning and failure recovery

### Out of memory on the 30 GB CPU notebook

```bash
PI_MUL_HUGE_SLOTS=1 PI_MUL_LARGE_SLOTS=2 PI_MUL_CONCURRENCY=2 \
  ./target/release/pi_engine compute 1B --kaggle
```

### Try a different worker count

```bash
./target/release/pi_engine compute 1B --kaggle --workers 3
```

### Scheduling experiments

```bash
PI_LEAF_BLOCK=128 \
PI_PAR_MIN_TERMS=512 \
PI_PAR_COMBINE_TERMS=8192 \
  ./target/release/pi_engine compute 1B --kaggle
```

Larger `PI_LEAF_BLOCK` reduces task overhead; smaller `PI_PAR_MIN_TERMS`
exposes more parallelism on 96 cores. Defaults are the safe, previously
benchmarked values.

### Radix converter

The default is Malachite's `std` converter. The notebook benchmarks `pdc` at
10M on the 330 GB TPU VM and picks the faster one for 1B. On the 30 GB CPU
notebook it keeps `std`, because `pdc`'s precomputed division data has not been
validated at 1B digits within that memory budget.

Manual override:

```bash
PI_RADIX=pdc ./target/release/pi_engine compute 1B --kaggle
```

### Inspect large-multiply activity

```bash
PI_MEM_TRACE=1 ./target/release/pi_engine compute 1B --kaggle
```

This prints the size and slot of each gated multiply, which is useful if you
need to tune `PI_MUL_HUGE_BITS` / `PI_MUL_LARGE_BITS`.

---

## Notes and limits

- Kaggle CPU/GPU sessions are capped at **12 h**, TPU sessions at **9 h**.
  Interactive sessions also have a 20-minute *idle* timeout; a running cell is
  not idle. For a long run, prefer **Save & Run All**.
- `/kaggle/working` is saved as notebook output with a **20 GB** cap. This
  project's source and build artifacts are far below that; the 1 GB digit
  string is never written there.
- The 1 GB digit string exists only in RAM, as required. If you later decide
  you want a file, `PI_OUTPUT=<path>` exists in the engine, but it uses the
  slower sequential streaming converter and writes to disk; it is not used by
  this Kaggle setup.
- `target-cpu=native` is correct because the notebook builds and runs in the
  same session. Do not reuse a binary built on a different CPU generation.
