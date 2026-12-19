mod arithmetic;
mod gmp_engine;
mod benchmark;
mod binary_split;
mod binary_split_gcd;
mod pi;
mod radix;
mod search;
mod sqrt;

use arithmetic::{combine_owned, combine_par, SplitNode};
use benchmark::run_benchmark;
use binary_split::{binary_split_range, binary_split_range_no_p_pow2};
use pi::{compute_pi_with_sqrt, compute_pi_with_sqrt_owned_pow2, compute_pi_with_sqrt_owned_stream_pow2, verify_reference_digits, KNOWN_FIRST_50_DIGITS};
use search::{format_suffix, format_surrounding, get_current_rss_mb, get_peak_rss_mb, parse_suffix_number, search_pattern_from};
use sqrt::sqrt_chudnovsky;
use std::env;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

fn print_help() {
    println!(
        r#"
High-Performance Standalone π Computation & Pattern Search Engine (Rust)

USAGE:
    pi_engine <digits>                          Compute π to specified decimal digits
    pi_engine search <pattern> <digits> [chunk] Search for pattern in π up to digit limit
    pi_engine compute <digits>                  Compute π and display stage timings
    pi_engine benchmark <digits> [pattern]      Run full benchmark breakdown for stages
    pi_engine gmp <digits>                       Compute π with Chudnovsky using Rug/GMP arithmetic
    pi_engine <pattern> <digits> [chunk]        Positional shorthand for pattern search

OPTIONS:
    --workers <N>   Set explicit worker threads (default: optimal for CPU core count)
    -h, --help      Display this help message

ENVIRONMENT:
    PI_OUTPUT=<path>  Stream computed digits to a file instead of holding
                      them in RAM (automatic at >=200M digits; default
                      file is pi_<digits>_digits.txt in the cwd)
    PI_SPILL_DIR=<dir> Directory for disk-spilled tree nodes at very
                      large sizes (default: .pi_spill next to PI_OUTPUT,
                      or in the cwd — deliberately not /tmp)

EXAMPLES:
    # Compute 10 million digits of π:
    pi_engine 10000000
    cargo run --release -- 10M

    # Search for pattern "79759" in 10M digits with 500K chunk increments:
    pi_engine search 79759 10M 500K
    pi_engine 79759 10M

    # Run detailed performance benchmark on 10M digits:
    pi_engine benchmark 10M
"#
    );
}

fn configure_thread_pool(user_workers: Option<usize>) -> (usize, usize) {
    let cpu_total = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let num_workers = match user_workers {
        Some(w) if w > 0 => w,
        // With prime-factor cancellation and the 90 Mbit / 1-slot large-mul
        // gate, using all cores keeps the post-sqrt split, division, and radix
        // stages saturated while staying at ~half the baseline peak RSS.
        _ => std::cmp::max(1, cpu_total),
    };

    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .build_global();

    (num_workers, cpu_total)
}

fn extract_workers_flag(args: &mut Vec<String>) -> Option<usize> {
    if let Some(pos) = args.iter().position(|r| r == "--workers") {
        let workers = if pos + 1 < args.len() {
            args[pos + 1].parse::<usize>().ok()
        } else {
            None
        };
        // Remove the flag and value
        if pos + 1 < args.len() {
            args.remove(pos + 1);
        }
        args.remove(pos);
        workers
    } else {
        None
    }
}

/// Default streamed-output path for very large runs when `PI_OUTPUT` is
/// unset. Returns `Some` only if the file can be created in the working
/// directory (checked up front, before the expensive computation, so the
/// fallback decision is made before any digits are computed).
fn default_stream_path(digits: usize) -> Option<String> {
    if digits < 200_000_000 {
        return None;
    }
    let path = format!("pi_{}_digits.txt", digits);
    match std::fs::File::options().create(true).append(true).open(&path) {
        Ok(f) => {
            drop(f);
            Some(path)
        }
        Err(_) => None,
    }
}

fn run_compute_mode(digits: usize, num_workers: usize, cpu_total: usize) {
    arithmetic::relax_large_slots_for_small(digits);
    let terms = ((digits as f64) / 14.181647462725477).ceil() as u64 + 1;

    println!("=======================================================");
    println!("  π Computation Engine (Rust / High-Performance)");
    println!("=======================================================");
    println!("Digits to Calc: {}", format_suffix(digits as u64));
    println!("Chudnovsky Sum: {} terms", format_suffix(terms));
    println!(
        "CPU Config    : {} worker threads on {} cores{}",
        num_workers,
        cpu_total,
        if digits >= 200_000_000 {
            " (sqrt sequential at this size: keeps split peak to the tree alone)"
        } else {
            " (sqrt overlaps the split)"
        }
    );
    println!("Engine        : Malachite arbitrary precision (system allocator)");
    println!("=======================================================\n");

    let t0 = Instant::now();
    // The sqrt only depends on the precision, so normally compute it on
    // the otherwise idle core while the binary split tree is built. At
    // >=200M digits the overlap itself becomes the problem: the sqrt
    // thread's workspace (plus its 400+ MB result, retained in the join
    // handle) stays resident through the split peak. There the sqrt is
    // a few percent of total runtime, so run it sequentially afterwards
    // and keep the split peak to the tree alone.
    let precision = digits + 10;
    let sequential_sqrt = digits >= 200_000_000;
    let sqrt_handle = if sequential_sqrt {
        None
    } else {
        Some(std::thread::spawn(move || {
            let t = Instant::now();
            let value = sqrt_chudnovsky(precision);
            (value, t.elapsed().as_secs_f64())
        }))
    };
    let sqrt_note = if sequential_sqrt { "" } else { ", overlapped with split" };

    // 1. Binary split
    print!("[1/4] Calculating {} Chudnovsky terms... ", format_suffix(terms));
    let _ = io::stdout().flush();
    let t_split = Instant::now();
    let (tree, q_pow2) = binary_split_range_no_p_pow2(0, terms);
    let split_sec = t_split.elapsed().as_secs_f64();
    println!("Done ({:.2}s)", split_sec);
    eprintln!("    [mem] after split: {:.1} MB", get_current_rss_mb());
    crate::search::trim_allocator();

    // 2, 3, 4: Sqrt, Division, Radix Conversion
    print!("[2/4] Integer square root ({} precision)... ", format_suffix(digits as u64));
    let _ = io::stdout().flush();
    let (sqrt_val, sqrt_sec) = match sqrt_handle {
        Some(handle) => handle.join().expect("sqrt worker thread panicked"),
        None => {
            let t = Instant::now();
            let value = sqrt_chudnovsky(precision);
            (value, t.elapsed().as_secs_f64())
        }
    };

    // Output sink: explicit PI_OUTPUT streams to that file. At >=200M
    // digits with no PI_OUTPUT, materialising the full digit string
    // (1 GB at 1B digits, plus converter workspace) is an avoidable
    // second peak after division, so stream to a default file instead
    // (falling back to the in-memory string if it is not writable).
    let stream_path = env::var("PI_OUTPUT").ok().or_else(|| {
        default_stream_path(digits).inspect(|p| {
            eprintln!(
                "    [output] >=200M digits: streaming to {} instead of holding the digit string in RAM (set PI_OUTPUT to override)",
                p
            );
        })
    });
    if digits >= 200_000_000 && stream_path.is_none() {
        eprintln!(
            "    [output] WARNING: no writable stream file; the full digit string will be held in RAM."
        );
    }
    let (digit_count, prefix, _timings, raw) = if let Some(ref path) = stream_path {
        // Stream digits straight to file instead of materialising the full
        // string in memory (essential for very large outputs).
        let (written, prefix, timings) =
            compute_pi_with_sqrt_owned_stream_pow2(tree, q_pow2, sqrt_val, sqrt_sec, Path::new(path), 64, digits + 1)
                .expect("failed to stream pi digits to file");
        println!("Done ({:.2}s{})", timings.sqrt_sec, sqrt_note);
        println!("[3/4] High-precision division... Done ({:.2}s)", timings.div_sec);
        println!("[4/4] Base-10 radix conversion (streamed to {})... Done ({:.2}s)", path, timings.convert_sec);
        (written, prefix, timings, None)
    } else {
        let (raw, timings) = compute_pi_with_sqrt_owned_pow2(tree, q_pow2, sqrt_val, sqrt_sec);
        println!("Done ({:.2}s{})", timings.sqrt_sec, sqrt_note);
        println!("[3/4] High-precision division... Done ({:.2}s)", timings.div_sec);
        println!("[4/4] Base-10 radix conversion... Done ({:.2}s)", timings.convert_sec);
        let digit_count = raw.len();
        let prefix = raw[..std::cmp::min(raw.len(), 64)].to_string();
        (digit_count, prefix, timings, Some(raw))
    };

    let raw_ref = raw.as_deref().unwrap_or("");
    let is_valid = verify_reference_digits(raw_ref);
    // When streaming, verify against the captured prefix (first digits).
    let is_valid = if stream_path.is_some() {
        let check_len = std::cmp::min(prefix.len(), KNOWN_FIRST_50_DIGITS.len());
        prefix.as_bytes()[..check_len] == KNOWN_FIRST_50_DIGITS.as_bytes()[..check_len]
    } else {
        is_valid
    };

    let total_time = t0.elapsed().as_secs_f64();
    let peak_rss = get_peak_rss_mb();

    if let Some(ref path) = stream_path {
        println!("Digits Written    : {} ({} bytes)", path, digit_count);
    }

    println!("\n-------------------------------------------------------");
    println!("Computation Summary:");
    println!("Status            : {}", if is_valid { "✅ Mathematical Verification Passed" } else { "❌ Check Failed" });
    let first50 = if stream_path.is_some() { &prefix[..std::cmp::min(prefix.len(), 50)] } else { &raw_ref[..std::cmp::min(raw_ref.len(), 50)] };
    println!("First 50 Digits   : {}", first50);
    if !stream_path.is_some() && raw_ref.len() > 60 {
        let last_10 = &raw_ref[raw_ref.len() - 10..];
        println!("Last 10 Digits    : ...{}", last_10);
    }
    println!("Total Elapsed Time: {:.2}s", total_time);
    println!("Peak RSS Memory   : {:.1} MB", peak_rss);
    println!("-------------------------------------------------------\n");
}

fn run_search_mode(
    target: &str,
    max_digits: usize,
    mut chunk_size: usize,
    num_workers: usize,
    cpu_total: usize,
) {
    arithmetic::relax_large_slots_for_small(max_digits);
    if chunk_size < 1 {
        chunk_size = max_digits;
    }
    let is_chunked = chunk_size < max_digits;
    let total_chunks = (max_digits + chunk_size - 1) / chunk_size;

    println!("=======================================================");
    println!("  π Computation & Chunked Search Engine (Rust Native)");
    println!("=======================================================");
    println!("Target Number : \"{}\"", target);
    println!("Max Digits    : {}", format_suffix(max_digits as u64));
    println!(
        "Chunk Size    : {} {}",
        format_suffix(chunk_size as u64),
        if is_chunked {
            format!("({} chunks max)", total_chunks)
        } else {
            "(Single-shot mode)".to_string()
        }
    );
    println!(
        "CPU Config    : {} worker threads on {} cores (1 core for overlapped sqrt + OS)",
        num_workers, cpu_total
    );
    println!("Engine        : Malachite arbitrary precision (system allocator)");
    println!("=======================================================\n");

    // Chance of finding the pattern at least once within the requested digit
    // limit (assuming uniformly distributed decimal digits):
    //   P = 1 - (1 - 10^-L)^N  ≈  1 - exp(-N / 10^L)
    let l = target.len() as f64;
    let denom = 10f64.powf(l);
    let chance = if denom.is_infinite() || denom == 0.0 {
        0.0
    } else {
        (1.0 - (-((max_digits as f64) / denom)).exp()) * 100.0
    };
    println!(
        "Chance of finding \"{}\" within first {} digits: {:.6}%",
        target,
        format_suffix(max_digits as u64),
        chance
    );
    print!("Continue? (y/n): ");
    let _ = io::stdout().flush();
    let mut answer = String::new();
    let cont = match io::stdin().read_line(&mut answer) {
        Ok(0) => true, // EOF (non-interactive): default to continue
        Ok(_) => {
            let a = answer.trim().to_lowercase();
            !(a == "n" || a == "no")
        }
        Err(_) => true,
    };
    if !cont {
        println!("Aborted by user.");
        return;
    }
    println!();

    let t0 = Instant::now();
    let mut accumulated_tree: Option<SplitNode> = None;
    let mut terms_completed = 0u64;
    let mut found = false;
    let mut found_pos = 0usize;
    let mut surrounding_text = String::new();
    let mut digits_searched = 0usize;

    let mut current_limit = 0usize;
    let mut chunk_idx = 0usize;

    while current_limit < max_digits && !found {
        chunk_idx += 1;
        let previous_limit = current_limit;
        current_limit = std::cmp::min(current_limit + chunk_size, max_digits);
        digits_searched = current_limit;

        let terms_needed = ((current_limit as f64) / 14.181647462725477).ceil() as u64 + 1;
        let t_chunk_start = Instant::now();

        if is_chunked {
            println!(
                "[Chunk {}/{}] Evaluating up to {}...",
                chunk_idx,
                total_chunks,
                format_suffix(current_limit as u64)
            );
        }

        // At very large sizes, spill the accumulated tree to disk while the
        // next chunk is built (same threshold as in binary splitting), then
        // merge sequentially on reload — trades a little time for a lower
        // peak. Below the threshold this is a no-op.
        let mut spilled_prev: Option<std::path::PathBuf> = None;
        if accumulated_tree.is_some() && terms_completed >= binary_split::spill_min_terms() {
            let path = binary_split::spill_path();
            match arithmetic::spill_node_owned(accumulated_tree.take().unwrap(), &path) {
                Ok(()) => spilled_prev = Some(path),
                Err(node) => accumulated_tree = Some(node),
            }
        }

        // Sqrt depends only on current_limit, so compute it on a spare core
        // while the new chunk's binary split runs.
        let sqrt_handle = std::thread::spawn(move || {
            let t = std::time::Instant::now();
            let v = sqrt_chudnovsky(current_limit + 10);
            (v, t.elapsed().as_secs_f64())
        });

        // 1. Binary split for new terms range [terms_completed, terms_needed)
        print!(
            "  ├─ [1/4] Binary Split (+{} terms)... ",
            format_suffix(terms_needed - terms_completed)
        );
        let _ = io::stdout().flush();
        let t_split_start = Instant::now();
        let new_tree = binary_split_range(terms_completed, terms_needed);
        accumulated_tree = match (accumulated_tree.take(), spilled_prev) {
            (Some(prev), _) => {
                if terms_needed > 32768 {
                    Some(combine_par(&prev, &new_tree))
                } else {
                    Some(combine_owned(prev, new_tree))
                }
            }
            (None, Some(path)) => {
                let prev =
                    arithmetic::load_node(&path).expect("spill reload failed (disk error)");
                let _ = std::fs::remove_file(&path);
                Some(combine_owned(prev, new_tree))
            }
            (None, None) => Some(new_tree),
        };
        terms_completed = terms_needed;
        let split_sec = t_split_start.elapsed().as_secs_f64();
        println!("Done ({:.2}s)", split_sec);

        let active_tree = accumulated_tree.as_ref().unwrap();

        // 2, 3, 4: Compute Pi decimal string
        print!("  ├─ [2/4] Integer Sqrt ({} precision)... ", format_suffix(current_limit as u64));
        let _ = io::stdout().flush();
        let (sqrt_val, sqrt_sec) = sqrt_handle.join().expect("sqrt worker panicked");
        let (raw, timings) = compute_pi_with_sqrt(active_tree, sqrt_val, sqrt_sec);
        println!("Done ({:.2}s, overlapped with split)", timings.sqrt_sec);

        println!("  ├─ [3/4] High-Precision Division... Done ({:.2}s)", timings.div_sec);
        println!("  ├─ [4/4] Base-10 Radix Conversion... Done ({:.2}s)", timings.convert_sec);

        // Pattern Scan
        print!("  └─ [Search] Pattern Scan for \"{}\"... ", target);
        let _ = io::stdout().flush();
        let t_search_start = Instant::now();
        let search_res = search_pattern_from(&raw, target, current_limit, previous_limit);
        let search_micros = t_search_start.elapsed().as_secs_f64() * 1000.0;
        let chunk_elapsed = t_chunk_start.elapsed().as_secs_f64();

        if let Some(pos) = search_res {
            found = true;
            found_pos = pos;
            surrounding_text = format_surrounding(&raw, pos, target);
            println!(
                "🎉 FOUND in {:.3}ms! (Chunk Total: {:.2}s)",
                search_micros, chunk_elapsed
            );
            break;
        } else {
            // Probability that a uniformly random pattern of length L has
            // appeared at least once in the first `current_limit` digits:
            //   P = 1 - (1 - 10^-L)^N  ≈  1 - exp(-N / 10^L)
            let l = target.len() as f64;
            let denom = 10f64.powf(l);
            let chance = if denom.is_infinite() || denom == 0.0 {
                0.0
            } else {
                (1.0 - (-((current_limit as f64) / denom)).exp()) * 100.0
            };
            println!(
                "Not found ({:.3}ms) | Chunk Total: {:.2}s",
                search_micros, chunk_elapsed
            );
            println!(
                "   Chance of finding \"{}\" within first {} digits: {:.6}%",
                target,
                format_suffix(current_limit as u64),
                chance
            );
        }
    }

    let total_time = t0.elapsed().as_secs_f64();
    let peak_rss = get_peak_rss_mb();

    println!("\n-------------------------------------------------------");
    if found {
        println!("🎉 FOUND!");
        println!("Sequence          : {}", target);
        println!("Decimal Position  : {}", format_suffix(found_pos as u64));
        println!("Surrounding Digits: {}", surrounding_text);
        if is_chunked && digits_searched < max_digits {
            println!(
                "Stopped Early At  : {} (saved {} of compute!)",
                format_suffix(digits_searched as u64),
                format_suffix((max_digits - digits_searched) as u64)
            );
        }
    } else {
        println!(
            "❌ NOT FOUND in the first {}.",
            format_suffix(max_digits as u64)
        );
    }
    println!("Total Elapsed Time: {:.2}s", total_time);
    println!("Peak RSS Memory   : {:.1} MB", peak_rss);
    println!("-------------------------------------------------------\n");
}

/// Use incremental chunks only when the requested pattern is likely to appear.
/// Set the chunk size to about one expected pattern interval, so the first
/// check is useful while later checks continue from the accumulated split tree.
fn default_search_chunk_size(target: &str, max_digits: usize) -> usize {
    if target.is_empty() {
        return max_digits;
    }

    let expected_interval = 10f64.powf(target.len() as f64);
    let expected_occurrences = max_digits as f64 / expected_interval;
    let chance = 1.0 - (-expected_occurrences).exp();
    if chance < 0.8 || expected_interval.is_infinite() {
        return max_digits;
    }

    (expected_interval.ceil() as usize).clamp(1, max_digits)
}

fn main() {
    let mut raw_args: Vec<String> = env::args().skip(1).collect();

    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }

    let user_workers = extract_workers_flag(&mut raw_args);
    let gmp_mode = raw_args.first().is_some_and(|arg| arg == "gmp");
    let user_workers = if gmp_mode && user_workers.is_none() {
        std::thread::available_parallelism()
            .ok()
            .map(|workers| workers.get())
    } else {
        user_workers
    };
    let (num_workers, cpu_total) = configure_thread_pool(user_workers);

    if raw_args.is_empty() {
        // Default execution: 1M digits compute
        run_compute_mode(1_000_000, num_workers, cpu_total);
        return;
    }

    let first = &raw_args[0];

    // Command dispatch
    match first.as_str() {
        "compute" => {
            let digits_str = raw_args.get(1).map(|s| s.as_str()).unwrap_or("1M");
            let digits = parse_suffix_number(digits_str).unwrap_or(1_000_000) as usize;
            run_compute_mode(digits, num_workers, cpu_total);
        }
        "benchmark" => {
            let digits_str = raw_args.get(1).map(|s| s.as_str()).unwrap_or("1M");
            let digits = parse_suffix_number(digits_str).unwrap_or(1_000_000) as usize;
            let pattern = raw_args.get(2).map(|s| s.as_str());
            run_benchmark(digits, num_workers, pattern);
        }
        "gmp" => {
            let digits_str = raw_args.get(1).map(|s| s.as_str()).unwrap_or("1M");
            let digits = parse_suffix_number(digits_str).unwrap_or(1_000_000) as usize;
            run_gmp_mode(digits);
        }
        "search" => {
            let target = raw_args.get(1).map(|s| s.as_str()).unwrap_or("79759");
            let digits_str = raw_args.get(2).map(|s| s.as_str()).unwrap_or("1M");
            let max_digits = parse_suffix_number(digits_str).unwrap_or(1_000_000) as usize;

            let chunk_size = if let Some(c_arg) = raw_args.get(3) {
                let low = c_arg.to_lowercase();
                if low == "all" || low == "single" || low == "0" {
                    max_digits
                } else {
                    parse_suffix_number(c_arg).unwrap_or(max_digits as u64) as usize
                }
            } else {
                default_search_chunk_size(target, max_digits)
            };

            run_search_mode(target, max_digits, chunk_size, num_workers, cpu_total);
        }
        _ => {
            // Positional check:
            // If only 1 argument and it's a number/suffix -> compute mode
            if raw_args.len() == 1 {
                if let Some(digits) = parse_suffix_number(first) {
                    run_compute_mode(digits as usize, num_workers, cpu_total);
                    return;
                }
            }

            // If 2+ args: first is target pattern, second is digits
            let target = first.as_str();
            let digits_str = raw_args.get(1).map(|s| s.as_str()).unwrap_or("1M");
            let max_digits = match parse_suffix_number(digits_str) {
                Some(n) if n > 0 => n as usize,
                _ => {
                    eprintln!("Error: Invalid digit limit \"{}\".", digits_str);
                    std::process::exit(1);
                }
            };

            let chunk_size = if let Some(c_arg) = raw_args.get(2) {
                let low = c_arg.to_lowercase();
                if low == "all" || low == "single" || low == "0" {
                    max_digits
                } else {
                    parse_suffix_number(c_arg).unwrap_or(max_digits as u64) as usize
                }
            } else {
                default_search_chunk_size(target, max_digits)
            };

            run_search_mode(target, max_digits, chunk_size, num_workers, cpu_total);
        }
    }
}

fn run_gmp_mode(digits: usize) {
    let started = Instant::now();
    // Stream to file when PI_OUTPUT is set, or at >=200M digits (where
    // holding the full digit string in RAM is an avoidable second peak).
    let stream_path = env::var("PI_OUTPUT").ok().or_else(|| default_stream_path(digits));
    let (timing, passed, first50, written) = if let Some(ref path) = stream_path {
        let (written, prefix, timing) = gmp_engine::compute_stream(digits, Path::new(path), 64)
            .expect("failed to stream pi digits to file");
        let check_len = std::cmp::min(prefix.len(), KNOWN_FIRST_50_DIGITS.len());
        let passed = prefix.as_bytes()[..check_len] == KNOWN_FIRST_50_DIGITS.as_bytes()[..check_len];
        let first50 = prefix[..std::cmp::min(prefix.len(), 50)].to_string();
        eprintln!("    [output] digits streamed to {}", path);
        (timing, passed, first50, Some(written))
    } else {
        let (raw, timing) = gmp_engine::compute(digits);
        let passed = verify_reference_digits(&raw);
        let first50 = raw[..raw.len().min(50)].to_string();
        (timing, passed, first50, None)
    };
    let total = started.elapsed().as_secs_f64();

    println!("Algorithm          : Chudnovsky binary splitting + Rug/GMP");
    println!("Requested digits   : {}", format_suffix(digits as u64));
    println!("Worker threads     : {}", rayon::current_num_threads());
    println!("Series terms       : {}", format_suffix(timing.iterations));
    println!("Binary splitting  : {:.3}s", timing.split);
    println!("Integer square root: {:.3}s", timing.sqrt);
    println!("High-precision div : {:.3}s", timing.divide);
    println!("Decimal conversion: {:.3}s", timing.convert);
    if let (Some(path), Some(written)) = (&stream_path, written) {
        println!("Digits written     : {} ({} bytes)", path, written);
    }
    println!("Total elapsed      : {:.3}s", total);
    println!("Peak RSS           : {:.1} MB", get_peak_rss_mb());
    println!("Reference check    : {}", if passed { "PASSED" } else { "FAILED" });
    println!("First 50 digits    : {}", first50);
}
