<div align="center">

# π Engine

### A standalone Rust engine for computing digits of π and searching for patterns

[![Rust](https://img.shields.io/badge/Rust-1.75%2B-orange?style=flat-square&logo=rust)](https://www.rust-lang.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/Platform-Linux-blue?style=flat-square&logo=linux&logoColor=white)](https://github.com/rohanvibe/pi-rust)

</div>

A single-binary Chudnovsky π calculator with parallel binary splitting, overlapped integer square root, streamed decimal output, pattern search, and an optional Rug/GMP backend.

---

## 📊 Benchmarks

All numbers below were measured on the machine and commit listed here. They are single runs, not averages, and timings vary with system load.

- **CPU:** Intel Core i5-6500T, 4 cores / 4 threads
- **RAM:** 7.6 GiB
- **OS:** Linux 7.0.0-48-generic
- **Toolchain:** rustc 1.100.0, Cargo 1.100.0
- **Commit:** `7c2cb8e`
- **Date:** 2026-12-31
- **Command shape:** `PI_OUTPUT=<file> ./target/release/pi_engine compute <digits>`
- **Threads:** default (4 workers on this 4-core machine)
- **Measurement:** `/usr/bin/time -v` wall time and maximum resident set size

### Full decimal output (Malachite, default backend)

Each run wrote the complete decimal expansion to disk and printed `(verified)` from the built-in reference-digit check.

| Digits | Wall time | Peak RSS | Output file |
|---:|---:|---:|---:|
| 1M | 0.34 s | 11.1 MiB | 1,000,001 bytes |
| 10M | 5.57 s | 59.6 MiB | 10,000,001 bytes |
| 50M | 37.01 s | 239.9 MiB | 50,000,001 bytes |
| 100M | 84.50 s | 471.9 MiB | 100,000,001 bytes |

Without `PI_OUTPUT`, `compute` skips full decimal conversion and reports only leading/trailing digits:

| Digits | Wall time | Peak RSS |
|---:|---:|---:|
| 10M | 3.11 s | 55.3 MiB |
| 50M | 21.16 s | 222.2 MiB |

### Stage breakdown

From `./target/release/pi_engine benchmark <digits>`, which performs the full in-memory calculation including radix conversion:

| Stage | 10M | 50M |
|---|---:|---:|
| Binary splitting | 2.229 s | 17.050 s |
| Integer square root | 1.152 s (overlapped) | 7.214 s (overlapped) |
| High-precision division | 0.806 s | 4.897 s |
| Radix conversion | 1.025 s | 7.017 s |
| **Total wall clock** | **4.060 s** | **28.964 s** |
| **Peak RSS** | **120.3 MiB** | **443.6 MiB** |
| Accuracy check | passed | passed |

The square root runs on its own thread while binary splitting runs, so it is not added to the total.

### Malachite vs Rug/GMP

Same machine and commit, both writing the full expansion with `PI_OUTPUT`:

| Digits | Backend | Wall time | Peak RSS |
|---:|---|---:|---:|
| 10M | Malachite (default) | 5.57 s | 59.6 MiB |
| 10M | Rug/GMP (`gmp`) | 7.24 s | 101.6 MiB |
| 50M | Malachite (default) | 37.01 s | 239.9 MiB |
| 50M | Rug/GMP (`gmp`) | 46.61 s | 509.2 MiB |

At these sizes the default Malachite path was faster and used less peak memory on this machine. Both outputs were checked with `cmp` and were byte-identical at 10M and 50M digits. GMP is built from bundled sources via `gmp-mpfr-sys`.

### Test suite

```bash
cargo test --release
```

Result on this commit: **18 passed, 0 failed** (0.34 s). Tests cover reference digits against known expansions and an independent Machin-formula check, tree equivalence, radix backends, square-root bounds, pattern search, and suffix parsing.

### Reproduce these runs

```bash
cargo build --release

/usr/bin/time -v env PI_OUTPUT=pi_10m.txt ./target/release/pi_engine compute 10M
/usr/bin/time -v env PI_OUTPUT=pi_50m.txt ./target/release/pi_engine compute 50M
/usr/bin/time -v env PI_OUTPUT=pi_100m.txt ./target/release/pi_engine compute 100M
/usr/bin/time -v ./target/release/pi_engine benchmark 10M
/usr/bin/time -v env PI_OUTPUT=pi_gmp_10m.txt ./target/release/pi_engine gmp 10M
cmp pi_10m.txt pi_gmp_10m.txt
```

---

## What it does

- Computes π to a requested decimal precision with the Chudnovsky series.
- Supports suffix notation (`100K`, `10M`, `50M`, `1B`).
- Searches for a digit pattern and can stop early in chunked mode.
- Streams huge decimal expansions directly to a file.
- Reports stage timings and peak RSS with `benchmark`.
- Offers a lower-memory Rug/GMP path with `gmp`.

---

## How it works

The engine evaluates the Chudnovsky series in four stages:

1. **Binary splitting** recursively combines ranges of series terms with Rayon. Leaves evaluate blocks of 256 terms, and the final tree omits `P` values on the right spine when they are not needed.
2. **Integer square root** computes $\lfloor\sqrt{10005 \times 10^{2P}}\rfloor$ with Malachite's `floor_sqrt`. This starts on a separate thread while binary splitting runs.
3. **Fixed-point division** forms $\lfloor 426880 \times \sqrt{10005 \times 10^{2P}} \times Q / T \rfloor$, using the root `Q` and `T` from the split tree.
4. **Decimal conversion** converts the resulting integer to base 10. Output can be streamed with `PI_OUTPUT` to avoid holding the full digit string in memory.

Additional implementation details:

- **Leaf evaluation:** 256-term blocks; factors are evaluated in `u128` where they fit.
- **Owned tree reduction:** sequential combines consume child nodes to avoid cloning.
- **Root-`P` elimination:** the final tree skips the full-size multiplication whose result is never read.
- **Overlapped square root:** runs on a separate thread while the split tree is built.
- **Size-tiered multiplication gate:** limits concurrent large FFT multiplications and their scratch memory.
- **Zero-copy scanning:** pattern search reads decimal byte buffers directly.
- **Large-run paths:** at billion-digit scale the engine activates disk spill, owned Rug combines, blocked limb multiplication, reciprocal division, GMP square root, and automatic streamed output.

---

## 📦 Quick Start

Requires Rust 1.75+ with Cargo.

```bash
git clone https://github.com/rohanvibe/pi-rust.git
cd pi-rust
cargo build --release
```

The binary is at `target/release/pi_engine`.

```bash
# Compute 10 million digits:
./target/release/pi_engine 10M

# Write the full expansion to a file:
PI_OUTPUT=pi_10m.txt ./target/release/pi_engine compute 10M

# Search for a pattern:
./target/release/pi_engine search 79759 10M

# Rug/GMP backend:
./target/release/pi_engine gmp 10M
```

---

## 📖 Usage & CLI Commands

General form (the `--workers` option can be added to any command):

```text
pi_engine [--workers N] <command> [arguments]
```

Digit counts and chunk sizes accept plain numbers or suffixes: `K`, `M`, `B`, `T`, or `Qa` (for example, `500K` or `50M`). With no arguments, the program computes 1M digits.

### Compute π digits

```bash
./target/release/pi_engine 10000000
./target/release/pi_engine 10M
./target/release/pi_engine compute 50M
./target/release/pi_engine gmp 50M
```

`compute` displays a summary by default: leading and trailing digits are extracted directly from the computed integer, avoiding conversion of the intervening digits to text. Set `PI_OUTPUT=path` to write the full requested decimal expansion. Setting `PI_RADIX` explicitly also runs the selected full converter. Search and benchmark commands convert the complete expansion. The displayed trailing digits include the internal guard digits.

### Search for a pattern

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

Search forms:

```text
pi_engine search <pattern> <digits> [chunk]
pi_engine <pattern> <digits> [chunk]
```

With no chunk argument, the program estimates the chance of a match before the limit. Below 80%, it computes the requested precision once. At or above 80%, it chooses a chunk near one expected pattern interval (`10^pattern_length` digits). An explicit chunk such as `500K` sets the increment. Use `all`, `single`, or `0` to force one pass. Chunked searches extend the accumulated binary-split tree and scan only newly added digits plus a boundary overlap.

### Stage-by-stage benchmark

```bash
./target/release/pi_engine benchmark 10M
./target/release/pi_engine benchmark 10M 79759
```

### Worker threads

By default the engine uses all detected cores as workers (4 on this 4-core machine). It can be overridden:

```bash
./target/release/pi_engine search 79759 10M --workers 4
./target/release/pi_engine compute 50M --workers 4
```

### Options and environment

```text
--workers <N>   Set explicit worker threads
--in-memory     Keep everything in RAM (no output streaming, no disk spill,
                and full decimal conversion in memory)
-h, --help      Display help
```

- `PI_OUTPUT=<path>`: stream computed digits to a file. Automatic at ≥1B digits when unset (default: `pi_<digits>_digits.txt` in the working directory).
- `PI_SPILL_DIR=<dir>`: directory for disk-spilled tree nodes at very large sizes (default: `.pi_spill` next to `PI_OUTPUT`, or in the cwd — deliberately not `/tmp`).
- `PI_RADIX=<backend>`: select a base-10 converter (`std` default, `pdc`, `pdc2`, `limbs`, `dc`).
- Additional tuning variables for multiplication gates, spills, and GMP paths: `PI_MUL_CONCURRENCY`, `PI_MUL_LARGE_SLOTS`, `PI_MUL_LARGE_BITS`, `PI_MUL_HUGE_BITS`, `PI_MUL_LIMIT_BITS`, `PI_SPILL_TERMS`, `PI_GMP_HUGE_BITS`, `PI_MUL_BLOCK_LIMBS`, `PI_DIV_RECIP_MIN_LIMBS`, `PI_COMBINE_LIMBS_MIN_LIMBS`, `PI_SQRT_GMP_DIGITS`.

---

## 🏗️ Project Structure

- `src/arithmetic.rs`: Chudnovsky constants, split-node operations, leaf evaluation, and the size-tiered multiplication gate.
- `src/gmp_engine.rs`: alternate Chudnovsky binary-splitting engine using Rug/GMP.
- `src/binary_split.rs`: recursive binary splitting and the 256-term leaf block.
- `src/binary_split_gcd.rs`: prime-factor-cancelling split pipeline with the native GMP path.
- `src/sqrt.rs`: integer square root for the Chudnovsky formula.
- `src/pi.rs`: computation pipeline, fixed-point division, streaming output, and reference-digit verification.
- `src/radix.rs`: decimal conversion backends and output sinks.
- `src/search.rs`: pattern search, suffix parsing, context formatting, and Linux RSS tracking.
- `src/benchmark.rs`: phase timings and performance reporting.
- `src/main.rs`: CLI parsing and compute, search, and benchmark modes.

---

## Billion-digit runs

At 1B digits the root operands are large enough that every representation copy and FFT scratch buffer matters. The bounded-workspace paths engage automatically at that scale:

- **Owned Rug combines/division** (`combine_rug_owned`, `mul_div_gmp_owned`): operands are consumed into GMP once and dropped as soon as their last product is formed.
- **Blocked limb multiplication** (`mul_limbs_blocked`/`mul_limbs_window`): for operands above ~512 MB (64M limbs) the product is accumulated block-wise (default block ≈ ¼ of the larger operand, capped at 128 MB), capping GMP's FFT scratch at block scale.
- **Reciprocal division** (`div_mag_reciprocal`): for denominators above ~1 GB (128M limbs), division uses a fixed-point Newton reciprocal with blocked products and exact correction rounds.
- **GMP square root** at ≥1B digits (`PI_SQRT_GMP_DIGITS`).
- **Sequential sqrt** at ≥1B digits: the overlapped sqrt thread's workspace and retained result no longer sit on top of the split peak.
- **Disk spills, not `/tmp`**: spill files go to `.pi_spill/` in the output directory (or `PI_SPILL_DIR`), because `/tmp` is tmpfs on many systems.
- **Streamed output** is automatic at ≥1B digits when `PI_OUTPUT` is unset.

```bash
# 1B digits (streamed; spills to ./.pi_spill, output to pi_1b.txt):
PI_OUTPUT=pi_1b.txt ./target/release/pi_engine compute 1B
```

---

## Radix conversion backends

`src/radix.rs` exposes five interchangeable base-10 converters, selectable with `PI_RADIX`:

| `PI_RADIX` | Backend |
|:---|:---|
| `std` (default) | Malachite `Display` |
| `pdc` | Parallel divide-and-conquer (base 10^19) |
| `pdc2` | Parallel plain-division splitting, top two levels sequential |
| `limbs` | Base-10^19 limb extraction |
| `dc` | Custom precomputed-inverse divide-and-conquer |

```bash
PI_RADIX=dc ./target/release/pi_engine compute 10M
```

The streamed-output path (`PI_OUTPUT`) uses bounded batches (~1.25M digits) of plain-division splitting.

---

## Testing

```bash
cargo test --release
```

Tests include:

- First 50 digits of π against the standard reference expansion.
- First 300 digits against an independent Machin-formula reference.
- Equivalence of the full binary-split tree and the root-`P`-eliminated tree.
- Cross-checking of radix-conversion backends on random large values.
- Integer square root bounds ($S^2 \le N < (S+1)^2$).
- Zero-copy pattern search offsets and 1-based decimal indexing.
- Suffix notation parsing and formatting.

---

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and follow the [Code of Conduct](CODE_OF_CONDUCT.md).

For security issues, see [SECURITY.md](SECURITY.md).

---

## License

MIT License. See [LICENSE](LICENSE).

---

**[⭐ Star this project](https://github.com/rohanvibe/pi-rust) · [Report a Bug](https://github.com/rohanvibe/pi-rust/issues/new)**
