# π Engine (Rust Standalone)

A high-performance, standalone numerical computation and pattern search engine for $\pi$ (Pi). The default engine uses pure-Rust **Malachite** arithmetic; an optional low-memory path uses **Rug/GMP** for large-integer arithmetic.

The project requires no Node.js, npm, or JavaScript. Its default path uses [`malachite`](https://crates.io/crates/malachite) for arbitrary-precision arithmetic. The optional `gmp` command uses [Rug](https://crates.io/crates/rug) with GMP for the Chudnovsky arithmetic, then transfers the result's limbs to Malachite for decimal formatting.

## Computation Pipeline

The engine evaluates the Chudnovsky series using these stages:

1. **Binary splitting** recursively combines ranges of series terms with Rayon. Leaves evaluate blocks of 256 terms, and the final tree omits `P` values on the right spine when they are not needed.
2. **Integer square root** computes $\lfloor\sqrt{10005 \times 10^{2P}}\rfloor$ with Malachite's `floor_sqrt`. This starts on a separate thread while binary splitting runs.
3. **Fixed-point division** forms $\lfloor 426880 \times \sqrt{10005 \times 10^{2P}} \times Q / T \rfloor$, using the root `Q` and `T` from the split tree.
4. **Decimal conversion** converts the resulting integer to base 10. Output can also be streamed to a file with `PI_OUTPUT` to avoid holding the full digit string in memory.

## Project Structure

- `src/arithmetic.rs`: Chudnovsky constants, split-node operations, leaf evaluation, and the size-tiered multiplication gate.
- `src/gmp_engine.rs`: alternate Chudnovsky binary-splitting engine using Rug/GMP.
- `src/binary_split.rs`: recursive binary splitting and the 256-term leaf block.
- `src/sqrt.rs`: integer square root for the Chudnovsky formula.
- `src/pi.rs`: computation pipeline, fixed-point division, streaming output, and reference-digit verification.
- `src/radix.rs`: decimal conversion backends and output sinks.
- `src/search.rs`: pattern search, suffix parsing, context formatting, and Linux RSS tracking.
- `src/benchmark.rs`: phase timings and performance reporting.
- `src/main.rs`: CLI parsing and compute, search, and benchmark modes.

---

## Architecture Overview

The codebase is organized into modular Rust components inside `src/`:

- **`src/arithmetic.rs`**: Chudnovsky constants ($A, B, C, D$), `SplitNode` structure, `u128` leaf evaluation for $n \le 10^7$ without heap allocations, sequential / parallel node reduction, and a size-tiered global gate that caps the number of concurrent large FFT multiplications.
- **`src/binary_split.rs`**: Adaptive multi-threaded divide-and-conquer binary splitting orchestrated using `rayon`.
- **`src/sqrt.rs`**: High-precision integer square root calculating $\lfloor \sqrt{10005 \times 10^{2P}} \rfloor$ with mathematical invariant testing ($S^2 \le N < (S+1)^2$).
- **`src/pi.rs`**: Full $\pi$ assembly pipeline with 10 guard digits, high-precision division, radix conversion, and verification against known reference digits.
- **`src/radix.rs`**: Base-10 radix conversion with four interchangeable backends: Malachite `Display`, parallel divide-and-conquer, sequential divide-and-conquer, and base-10^19 limb extraction.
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

On glibc, the engine tunes the allocator at startup: it caps per-thread malloc arenas at 3 and routes allocations of 128 KiB or more through `mmap`, so large temporary buffers are returned to the OS as soon as they are freed. This keeps peak RSS close to live working-set size (roughly 115 MB at 10M and 444 MB at 50M digits) at a modest page-fault cost on very large runs.

---

## Usage & CLI Commands

General form (the `--workers` option can be added to any command):

```text
pi_engine [--workers N] <command> [arguments]
```

Digit counts and chunk sizes accept plain numbers or suffixes: `K`, `M`, `B`,
`T`, or `Qa` (for example, `500K` or `50M`). With no arguments, the program
computes 1M digits.

### 1. Compute $\pi$ Digits
Compute decimal digits of $\pi$ and display a concise summary:

```bash
# Compute 10 million digits:
./target/release/pi_engine 10000000

# Suffix notation (K, M, B) is supported:
./target/release/pi_engine 10M

# Explicit compute subcommand:
./target/release/pi_engine compute 50M

# Explicitly select the lower-memory Rug/GMP backend:
./target/release/pi_engine gmp 50M
```

The compute command displays a summary by default. It extracts the displayed
leading and trailing digits directly from the computed integer, avoiding
conversion of the intervening digits to text. Set `PI_OUTPUT=path` to write
the full requested decimal expansion to a file. Setting `PI_RADIX` explicitly
also runs the selected full converter. Search and benchmark commands continue
to convert the complete expansion. The displayed trailing digits include the
internal guard digits, as in previous versions.

### 2. Search for a Pattern
Search for an exact numeric sequence within calculated digits:

```bash
# Automatic mode (uses chunks only when an early match is likely):
./target/release/pi_engine search 79759 10M

# Force single-shot mode:
./target/release/pi_engine search 79759 10M all

# Chunked mode with incremental tree accumulation and early stopping:
./target/release/pi_engine search 79759 10M 500K

# Positional shorthand:
./target/release/pi_engine 79759 10M
```

Search command forms:

```text
pi_engine search <pattern> <digits> [chunk]
pi_engine <pattern> <digits> [chunk]
```

With no chunk argument, the program estimates the chance of a match before the
limit. Below 80%, it computes the requested precision once. At or above 80%, it
chooses a chunk near one expected pattern interval (`10^pattern_length` digits).
An explicit chunk such as `500K` sets the increment. Use `all`, `single`, or `0`
as the chunk argument to force one pass. Chunked searches extend the accumulated
binary-split tree and scan only newly added digits plus a boundary overlap.

### 3. Stage-by-Stage Performance Benchmark
Run an in-depth breakdown profiling each arithmetic phase independently:

```bash
./target/release/pi_engine benchmark 10M
./target/release/pi_engine benchmark 10M 79759
```

### 4. Worker Thread Override
By default, the engine reserves 1 core (for the overlapped square-root thread and OS headroom) and uses the remaining cores for worker threads — 3 threads on a 4-core i5-6500T. This benchmarked fastest overall; 4 workers was slightly slower at 10M and used more RAM. You can override it with `--workers`:

```bash
./target/release/pi_engine search 79759 10M --workers 4
./target/release/pi_engine compute 50M --workers 4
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

Measured on an Intel Core i5-6500T (4 cores) with 3 worker threads. The low-memory configuration uses 256-term leaves and one large multiply slot:

| Digits | Binary splitting | Square root* | Division | Radix conversion | Total | Peak RSS |
|:---|---:|---:|---:|---:|---:|---:|
| 10M | 3.29s | 1.15s | 0.96s | 1.69s | **5.94s** | **371 MB** |
| 50M | 27.62s | 9.36s | 6.24s | 11.70s | **45.56s** | **1.02 GB** |

*Square root runs in parallel with binary splitting. Timings vary with system load. At 10M, the original 64-term leaf setting measured 7.14s and 385 MB; the latest run with 256-term leaves measured 5.94s and 371 MB (about **17% faster** and **4% lower peak RSS**). Other 256-term runs ranged from 6.05–6.39s and 346–364 MB. At 50M, two large multiply slots measured 44.40s and 1.39 GB; one slot measured 45.56s and 1.02 GB (about **27% lower peak RSS** for a **3% runtime increase**). Every run passed the built-in reference digit check.

### Alternate arithmetic backend: Rug/GMP

`pi_engine gmp <digits>` uses GMP for the Chudnovsky tree, square root, and division. It uses all detected worker cores by default, then hands the result's binary limbs to Malachite for decimal conversion. The stable pure-Rust copy is in `stable/`.

| Digits | Backend | Workers | Observed time | Observed peak RSS |
|:---|:---|---:|---:|---:|
| 10M | Malachite | 4 | 5.20s | 406 MB |
| 10M | Rug/GMP | 4 | 6.78–7.75s | 146–172 MB |
| 50M | Malachite | 4 | 46.33–47.89s | 1.00–1.02 GB |
| 50M | Rug/GMP | 4 | 43.15s* | 778 MB* |

The GMP backend lowers peak memory at both sizes. At 10M it used about **60% less memory** but took about **30% longer**. The best 50M run was about **7% faster** and used about **23% less peak memory** than the Malachite runs. *That 50M GMP result is a single low-load run; other runs varied substantially with system load.* Use `gmp` when memory headroom matters and compare locally before choosing it for speed. All runs passed the built-in reference-digit check. GMP is built from its bundled sources through `gmp-mpfr-sys`.

This replaces the previous Dashu-based engine, whose 10M-digit breakdown was roughly 58.8s of stage time (28.69s splitting, 3.63s `isqrt`, 9.77s division, 10.24s radix conversion), an overall speedup of roughly **8.5–11×**.

### Memory optimization (large runs)

Malachite's FFT multiplication allocates a transient scratch buffer that is
several times the size of the product. At 133M digits a single
167M×167M-digit multiply briefly needs about **1.5 GB**, and running several
such multiplies at once multiplies that peak. The engine therefore uses a
size-tiered gate around large multiplications:

| Tier | Combined operand width | Concurrent slots |
|:---|---:|---:|
| Huge (root `Q`, `T × Qr`) | ≥ 7.5 Gbit | 1 (exclusive) |
| Large | ≥ 0.09 Gbit | 1 by default (`PI_MUL_LARGE_SLOTS=2` favors speed) |
| Small (gated) | ≥ 0.064 Gbit | Up to `PI_MUL_CONCURRENCY` (3) |
| Below gate | < 0.064 Gbit | Full worker parallelism |

Small multiplies are never gated. The tree is also consumed by the division
stage so the huge `Q` factor is released as soon as the numerator is formed.
All of this only changes scheduling and lifetimes — the arithmetic and the
output are unchanged.

Measured on the same i5-6500T with 3 workers:

| Digits | Before (peak RSS / time) | After (peak RSS / time) | RAM / Mdigit |
|:---|---:|---:|---:|
| 10M | ~375 MB / ~5.7s | ~371 MB / ~5.9s | 37.1 MB |
| 50M | ~1.67 GB / ~40s | ~1.02 GB / ~45.6s | ~20 MB |
| 133M | **4.09 GB / 149.7s** | **2.20 GB / 125.0s** | **16.6 MB** |

At 133M digits that is **≈46% less peak RAM** (30.75 → 16.56 MB per million
digits) while runtime is slightly *faster* than the original baseline. For an
even lower-memory run at 50M, `PI_MUL_CONCURRENCY=1` measured 49.37s and
914 MB RSS; this is about 10% less memory than the default one-slot setting,
with an 8% runtime cost. The gate is tunable for experiments with `PI_MUL_CONCURRENCY`,
`PI_MUL_LARGE_SLOTS`, `PI_MUL_LARGE_BITS`, `PI_MUL_HUGE_BITS`, and `PI_MUL_LIMIT_BITS`.

For runs of roughly 1B+ digits the trade reverses: a little runtime is exchanged for a
much lower peak. Subtrees covering at least 70,513,671 terms (≈1B digits at the root;
deeper levels only on proportionally larger runs) spill their left child to a temporary
file while the right child is computed, then merge sequentially — one product and one
multiplication scratch live at a time — instead of merging in parallel. Multiplications
with at least 7.5 Gbit of combined operands (root products at 1B+ digits, and the
numerator/division stage) are routed to Rug/GMP, whose FFT scratch is far smaller than
Malachite's at a ~1.5× speed cost. Measured with these paths forced at 200M digits
(streamed output, byte-identical): peak RSS 3780MB → 2737MB (−28%) for 240.7s → 269.9s
(+12%) total. Tunable via `PI_SPILL_TERMS` and `PI_GMP_HUGE_BITS`; both default to
engaging only at ≈1B digits and above. Below 1B digits (including 800M runs) the normal
fast path is used unchanged — the same settings and behavior as 10M/50M runs, with no
runtime-for-RAM trade: the large-multiply gate keeps its normal defaults, radix
conversion uses the unrestricted parallel converter up to just under 1B digits, and no
disk spill, GMP routing, or bounded-workspace path is activated.

### Billion-digit runs (1B)

At 1B digits the root operands alone are `Q` ≈ 1.12 GB, `T` ≈ 1.12 GB, the
numerator `D·√·Q` ≈ 1.54 GB and `√` ≈ 415 MB, so every representation copy
and every FFT scratch buffer is a multi-GB decision. The bounded-workspace
paths engage automatically at that scale (defaults tuned so sub-1B-digit
behavior, including 800M, uses the same normal settings and timings as 10M/50M):

- **Owned Rug combines/division** (`combine_rug_owned`, `mul_div_gmp_owned`):
  operands are consumed into GMP once and dropped as soon as their last
  product is formed, instead of the previous copy-in/copy-out dispatch
  whose transient duplication exceeded the operands themselves.
- **Blocked limb multiplication** (`mul_limbs_blocked`/`mul_limbs_window`):
  for operands above ~512 MB (64M limbs) the product is accumulated block-wise
  (default block ≈ ¼ of the larger operand, capped at 128 MB), capping
  GMP's FFT scratch at block scale instead of ~2× the full product.
- **Reciprocal division** (`div_mag_reciprocal`): for denominators above
  ~1 GB (128M limbs), division uses a fixed-point Newton reciprocal with blocked
  products and exact correction rounds, instead of `mpz_div` whose
  workspace reaches ~3× the denominator (~3.5 GB at 1B digits).
- **GMP square root** at ≥1B digits (`PI_SQRT_GMP_DIGITS`): Malachite's
  `10^(2P)` power workspace alone extrapolates to ~5 GB at 1B digits.
- **Sequential sqrt** at ≥1B digits: the overlapped sqrt thread's
  workspace and retained result no longer sit on top of the split peak.
- **Disk spills, not `/tmp`**: spill files go to `.pi_spill/` in the output
  directory (or `PI_SPILL_DIR`), because `/tmp` is tmpfs on many systems —
  there a "spilled" subtree stays RAM-resident and defeats the spill.
  Spill write/read stream limbs through fixed buffers (no full-size copies).
- **Streamed output** is automatic at ≥1B digits when `PI_OUTPUT` is
  unset (to `pi_<digits>_digits.txt` in the working directory), and the
  streamed converter no longer clones the result integer or allocates the
  discarded overshoot power of 10^19.

Measured with the bounded paths forced at 200M digits on the i5-6500T (streamed, byte-identical SHA-256):
before that pass 281s / 2582 MB peak; after, **279s / 1753 MB peak** (−32%
peak, same runtime). Forcing the bounded paths at 50M digits measured
1420 MB → 535 MB peak at ~2.8× runtime — the trade the defaults only take
when the fast path no longer fits (now only at ≥1B digits).

```bash
# 1B digits (streamed; spills to ./.pi_spill, output to pi_1b.txt):
PI_OUTPUT=pi_1b.txt ./target/release/pi_engine compute 1B
```

Expect on the order of an hour-plus wall time (the bounded paths trade
runtime for the capped workspace) and a peak in the ~5 GB range on an
8 GB machine — estimated from the operand sizes above and the forced-path
200M measurement (byte-identical, 502s / 1992 MB at that size, where the
bounded paths' fixed transients still outweigh the scratch they save);
check `[mem]` stage lines in the log for the live RSS after
split/numerator/divide. Tunables: `PI_SPILL_DIR`, `PI_SPILL_TERMS`,
`PI_MUL_BLOCK_LIMBS`, `PI_DIV_RECIP_MIN_LIMBS`, `PI_COMBINE_LIMBS_MIN_LIMBS`,
`PI_SQRT_GMP_DIGITS`, `PI_GMP_HUGE_BITS`.

### Radix conversion backends

`src/radix.rs` exposes five interchangeable base-10 converters (selectable with `PI_RADIX`). The default is Malachite's built-in converter:

| `PI_RADIX` | Backend | 10M-digit time |
|:---|:---|---:|
| `std` (default) | Malachite `Display` | ~1.5–1.7s |
| `pdc` | Parallel divide-and-conquer (base 10^19) | ~1.7–1.9s |
| `pdc2` | Parallel plain-division splitting, top two levels sequential | ~1.5s |
| `limbs` | Base-10^19 limb extraction | ~2.7s |
| `dc` | Custom precomputed-inverse divide-and-conquer | ~3.6s |

`pdc`/`pdc2` remain opt-in: with only the top levels made sequential (to bound division workspace), `pdc2` measures only ~5% faster conversion at 50M digits, and at billion-digit scale its parallel lower-level divisions add workspace the sequential converter avoids. The streamed-output path (`PI_OUTPUT`) instead uses bounded batches (~1.25M digits) of the same plain-division splitting — measured streamed conversion at 10M digits improved from 4.74s to 1.84s with byte-identical output, at no extra peak memory.

```bash
PI_RADIX=dc ./target/release/pi_engine compute 10M
```

---

## Performance Highlights

- **Malachite backend**: pure-Rust arbitrary precision with Toom-Cook, Karatsuba, and NTT/FFT multiplication algorithms, plus a divide-and-conquer integer square root and fast division.
- **Leaf Evaluation**: 256-term blocks; each $(6n-5)(2n-1)(6n-1)$ leaf factor is evaluated within `u128` registers, eliminating millions of BigInt allocations.
- **Owned Tree Reduction**: sequential combines consume their child nodes, avoiding large clones. Mixed `Integer`/`Natural` multiplies and the final division operate on magnitudes via `unsigned_abs_ref()` (no operand-sized clones), leaf blocks multiply by reference instead of cloning the growing accumulator each term, owned combines drop each operand right after its last product, and radix conversion no longer retains the unused overshoot power of 10^19. In alternating old/new-binary runs at 10M digits (same session, to cancel machine drift) this measured a median of 5.38s / 374 MB before vs 5.04s / 368 MB after (~6% faster, peak unchanged within noise); streamed 1M-digit output is byte-identical.
- **Root-`P` Elimination**: the final tree skips the one full-size multiplication whose result is never read.
- **Overlapped Square Root**: the integer square root (which only depends on the requested precision) is computed on a spare core while the binary split tree is being built, hiding its ~1s (10M) / ~7s (50M) cost from the critical path.
- **Parallel Limb Multiplication**: independent multiplications ($P_l \times P_r$, $Q_l \times Q_r$, $T_l \times Q_r$, $P_l \times T_r$) are dispatched concurrently, with a size-tiered gate limiting the largest ones so their FFT scratch buffers do not stack up in RAM.
- **Size-Tiered Memory Gate**: the two root products run exclusively, large products one at a time by default, and small products keep worker parallelism. Set `PI_MUL_LARGE_SLOTS=2` to favor runtime.
- **Zero-Copy Scanning**: pattern search runs directly on decimal string byte buffers without string cloning.
