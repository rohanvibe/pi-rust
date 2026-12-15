# π Engine (Rust Standalone)

A high-performance, standalone numerical computation and pattern search engine for $\pi$ (Pi), written entirely in pure **Rust**.

This project is completely independent: it requires **no Node.js, npm, JavaScript, or external C arithmetic libraries** (such as GMP). All mathematical operations, multi-threaded binary splitting, integer square roots, high-precision division, radix conversion, and zero-copy pattern searches are implemented natively in Rust.

---

## Architecture Overview

The codebase is organized into modular Rust components inside `src/`:

- **`src/arithmetic.rs`**: Chudnovsky constants ($A, B, C, D$), `SplitNode` structure, `u128` leaf evaluation for $n \le 10^7$ without heap allocations, sequential / parallel node reduction, and a size-tiered global gate that caps the number of concurrent large FFT multiplications.
- **`src/binary_split.rs`**: Adaptive multi-threaded divide-and-conquer binary splitting orchestrated using `rayon`.
- **`src/sqrt.rs`**: High-precision integer square root calculating $\lfloor \sqrt{10005 \times 10^{2P}} \rfloor$ with mathematical invariant testing ($S^2 \le N < (S+1)^2$).
- **`src/pi.rs`**: Full $\pi$ assembly pipeline with 10 guard digits, high-precision division, radix conversion, and verification against known reference digits.
- **`src/radix.rs`**: Base-10 radix conversion with two interchangeable backends — malachite's built-in converter and a divide-and-conquer converter using precomputed division data (selectable with `PI_RADIX=dc`).
- **`src/search.rs`**: Zero-copy pattern search with suffix notation parser (`100K`, `10M`, `1.5B`), context extractors, and Linux resident set size (RSS) memory tracking.
- **`src/benchmark.rs`**: Stage-by-stage diagnostic profiler reporting term throughput, phase timings, memory usage, and percentage runtime breakdowns.
- **`src/main.rs`**: Native CLI entry point supporting direct digit calculations, pattern searches, chunked streaming, and benchmark sweeps.

---

## Building

Requires a standard Rust toolchain (Rust 1.75+ or newer with Cargo).

```bash
cd pi-rust
cargo build --release
```

The optimized binary is produced at `pi-rust/target/release/pi_engine`.

Native hardware vectorization (`-C target-cpu=native` for AVX2/FMA) is automatically enabled via `.cargo/config.toml`. Memory allocation uses the system allocator.

---

## Usage & CLI Commands

### 1. Compute $\pi$ Digits
Compute decimal digits of $\pi$ and display progress and stage timings:

```bash
# Compute 10 million digits:
./target/release/pi_engine 10000000

# Suffix notation (K, M, B) is supported:
./target/release/pi_engine 10M

# Explicit compute subcommand:
./target/release/pi_engine compute 50M
```

### 2. Search for a Pattern
Search for an exact numeric sequence within calculated digits:

```bash
# Single-shot mode:
./target/release/pi_engine search 79759 10M all

# Chunked mode with incremental tree accumulation and early stopping:
./target/release/pi_engine search 79759 10M 500K

# Positional shorthand:
./target/release/pi_engine 79759 10M
```

### 3. Stage-by-Stage Performance Benchmark
Run an in-depth breakdown profiling each arithmetic phase independently:

```bash
./target/release/pi_engine benchmark 10M
```

### 4. Worker Thread Override
By default, the engine reserves 1 core (for the overlapped square-root thread and OS headroom) and uses the remaining cores for worker threads — 3 threads on a 4-core i5-6500T. This benchmarked fastest overall; 4 workers was slightly slower at 10M and used more RAM. You can override it with `--workers`:

```bash
./target/release/pi_engine search 79759 10M --workers 4
```

---

## Running the Automated Test Suite

Run the built-in unit tests to verify mathematical correctness:

```bash
cargo test
```

Tests include:
- Verification of the first 50 digits of $\pi$ against standard reference expansion.
- Verification of the first 300 digits against an independent Machin-formula reference.
- Equivalence of the full binary-split tree and the root-`P`-eliminated tree.
- Cross-checking of all three radix-conversion backends on random large values.
- Verification of integer square root bounds ($S^2 \le N < (S+1)^2$).
- Zero-copy pattern search offsets and 1-based decimal indexing.
- Suffix notation parsing and formatting.

---

## Performance

Measured on an Intel Core i5-6500T (4 cores) with 3 worker threads, computing **10,000,000 decimal digits**:

| Stage | Time | Share |
|:---|---:|---:|
| Binary splitting (705,138 Chudnovsky terms) | 2.5–3.7s | ~50% |
| Integer square root | 0.7–0.8s | ~12% |
| High-precision division | 0.7–0.9s | ~13% |
| Base-10 radix conversion | 1.5–1.7s | ~25% |
| **Total wall-clock** | **5.0–5.5s** | **100%** |

Peak resident memory is about **375 MB**. Timings vary by a few percent with system load.

This replaces the previous Dashu-based engine, whose 10M-digit breakdown was roughly 58.8s of stage time (28.69s splitting, 3.63s `isqrt`, 9.77s division, 10.24s radix conversion), an overall speedup of roughly **8.5–11×**.

### Memory optimization (large runs)

Malachite's FFT multiplication allocates a transient scratch buffer that is
several times the size of the product. At 133M digits a single
167M×167M-digit multiply briefly needs about **1.5 GB**, and running several
such multiplies at once multiplies that peak. The engine therefore uses a
size-tiered gate around large multiplications:

| Tier | Combined operand width | Concurrent slots |
|:---|---:|---:|
| Huge (root `Q`, `T × Qr`) | ≥ 1.0 Gbit | 1 (exclusive) |
| Large | ≥ 0.2 Gbit | 2 |
| Small | < 0.2 Gbit | Full worker parallelism |

Small multiplies are never gated. The tree is also consumed by the division
stage so the huge `Q` factor is released as soon as the numerator is formed.
All of this only changes scheduling and lifetimes — the arithmetic and the
output are unchanged.

Measured on the same i5-6500T with 3 workers:

| Digits | Before (peak RSS / time) | After (peak RSS / time) | RAM / Mdigit |
|:---|---:|---:|---:|
| 10M | ~375 MB / ~5.7s | ~376 MB / ~5.7s | 37.6 MB |
| 50M | ~1.67 GB / ~40s | ~1.45–1.50 GB / ~36–41s | ~29 MB |
| 133M | **4.09 GB / 149.7s** | **2.20 GB / 125.0s** | **16.6 MB** |

At 133M digits that is **≈46% less peak RAM** (30.75 → 16.56 MB per million
digits) while runtime is slightly *faster* than the original baseline. The
gate is tunable for experiments with `PI_MUL_CONCURRENCY`,
`PI_MUL_LARGE_BITS`, `PI_MUL_HUGE_BITS`, and `PI_MUL_LIMIT_BITS`.

### Radix conversion backends

`src/radix.rs` exposes four interchangeable base-10 converters (selectable with `PI_RADIX`). The default is malachite's built-in converter, which measured fastest at scale:

| `PI_RADIX` | Backend | 10M-digit time |
|:---|:---|---:|
| `std` (default) | Malachite `Display` | ~1.5–1.7s |
| `pdc` | Parallel divide-and-conquer (base 10^19) | ~1.7–1.9s |
| `limbs` | Base-10^19 limb extraction | ~2.7s |
| `dc` | Custom precomputed-inverse divide-and-conquer | ~3.6s |

```bash
PI_RADIX=dc ./target/release/pi_engine compute 10M
```

---

## Performance Highlights

- **Pure-Rust Arbitrary Precision (`malachite`)**: Toom-Cook, Karatsuba, and NTT/FFT multiplication algorithms, plus a divide-and-conquer integer square root and fast division.
- **Leaf Evaluation**: $(6n-5)(2n-1)(6n-1)$ evaluated within `u128` registers eliminates millions of BigInt allocations.
- **Owned Tree Reduction**: sequential combines consume their child nodes, avoiding large clones.
- **Root-`P` Elimination**: the final tree skips the one full-size multiplication whose result is never read.
- **Overlapped Square Root**: the integer square root (which only depends on the requested precision) is computed on a spare core while the binary split tree is being built, hiding its ~1s (10M) / ~7s (50M) cost from the critical path.
- **Parallel Limb Multiplication**: independent multiplications ($P_l \times P_r$, $Q_l \times Q_r$, $T_l \times Q_r$, $P_l \times T_r$) are dispatched concurrently, with a size-tiered gate limiting the largest ones so their FFT scratch buffers do not stack up in RAM.
- **Size-Tiered Memory Gate**: the two root products run exclusively, medium products two at a time, and small products keep full worker parallelism — cutting 133M-digit peak RSS by ~46% with no runtime penalty.
- **Zero-Copy Scanning**: pattern search runs directly on decimal string byte buffers without string cloning.
