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
use pi::{compute_pi_with_sqrt, compute_pi_natural_pow2, compute_pi_with_sqrt_owned_stream_pow2, verify_reference_digits, KNOWN_FIRST_50_DIGITS};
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
    --in-memory     Keep everything in RAM (no output streaming, no disk spill,
                    and full decimal conversion in memory)
    -h, --help      Display this help message

ENVIRONMENT:
    PI_OUTPUT=<path>  Stream computed digits to a file instead of holding
                      them in RAM (automatic at >=1B digits; default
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

fn extract_in_memory_flag(args: &mut Vec<String>) -> bool {
    let before = args.len();
    args.retain(|a| a != "--in-memory");
    args.len() != before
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
    if digits < 1_000_000_000 {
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

fn run_compute_mode(digits: usize, _num_workers: usize, _cpu_total: usize, in_memory: bool) {
    arithmetic::relax_large_slots_for_small(digits);
    let terms = ((digits as f64) / 14.181647462725477).ceil() as u64 + 1;

    let t0 = Instant::now();
    let precision = digits + 10;
    let sequential_sqrt = digits >= 1_000_000_000;
    let use_gmp_gcd = env::var_os("PI_NO_GCD").is_none()
        && env::var("PI_ENGINE").as_deref() != Ok("mal")
        && terms >= 4_096
        && terms < binary_split::spill_min_terms()
        && precision <= (u32::MAX as usize) / 2;

    let stream_path = if in_memory {
        None
    } else {
        env::var("PI_OUTPUT").ok().or_else(|| {
            default_stream_path(digits).inspect(|p| {
                eprintln!(
                    "    [output] >=1B digits: streaming to {} instead of holding the digit string in RAM (set PI_OUTPUT to override)",
                    p
                );
            })
        })
    };
    if digits >= 1_000_000_000 && stream_path.is_none() && !in_memory {
        eprintln!(
            "    [output] WARNING: no writable stream file; the full digit string will be held in RAM."
        );
    }

    let (digit_count, prefix) = if use_gmp_gcd {
        // Binary fixed-point precision covering `precision` decimal digits + 64 guard bits.
        // Avoids computing `5^(2P)` entirely (~25-32% faster sqrt, far lower peak RAM).
        let bin_bits_u64 = ((precision as f64) * std::f64::consts::LOG2_10).ceil() as u64 + 64;
        let use_dec_sqrt = env::var_os("PI_DEC_SQRT").is_some() || bin_bits_u64 > (u32::MAX as u64) / 2;
        let bin_bits = bin_bits_u64 as u32;
        let mut sqrt_handle: Option<std::thread::JoinHandle<rug::Integer>> = None;
        let defer_sqrt = env::var_os("PI_DEFER_SQRT").is_some();
        if !defer_sqrt {
            sqrt_handle = Some(std::thread::spawn(move || {
                if use_dec_sqrt {
                    sqrt::sqrt_chudnovsky_gmp_raw(precision)
                } else {
                    sqrt::sqrt_10005_bin_gmp(bin_bits)
                }
            }));
        }
        let (tree, q_pow2) = binary_split_gcd::binary_split_range_no_p_pow2_gmp_with_hook(
            0,
            terms,
            || {
                if defer_sqrt {
                    sqrt_handle = Some(std::thread::spawn(move || {
                        if use_dec_sqrt {
                            sqrt::sqrt_chudnovsky_gmp_raw(precision)
                        } else {
                            sqrt::sqrt_10005_bin_gmp(bin_bits)
                        }
                    }));
                }
            },
        );
        if crate::search::mem_trace() {
            eprintln!(
                "    [gmp mem] after split: {:.1} MB (peak {:.1} MB)",
                get_current_rss_mb(),
                get_peak_rss_mb()
            );
        }
        crate::search::trim_allocator();
        let sqrt_val = sqrt_handle
            .expect("sqrt handle missing")
            .join()
            .expect("sqrt worker thread panicked");
        let (pi_rug, _div_sec) = pi::compute_pi_gmp_pow2(tree, q_pow2, sqrt_val);
        crate::search::trim_allocator();

        if let Some(ref path) = stream_path {
            let pi_dec = if use_dec_sqrt {
                pi_rug
            } else {
                pi::gmp_bin_to_dec(pi_rug, bin_bits, precision)
            };
            use rug::integer::Order;
            let nat = malachite::Natural::from_owned_limbs_asc(pi_dec.to_digits::<u64>(Order::Lsf));
            drop(pi_dec);
            let p = Path::new(path);
            if let Some(parent) = p.parent().filter(|pp| !pp.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).expect("failed to create output dir");
            }
            let file = std::fs::File::create(p).expect("failed to create output file");
            let mut sink = radix::CountingSink::new(file, 64);
            let written = radix::write_decimal_to(nat, &mut sink).expect("failed to stream pi digits");
            let prefix = String::from_utf8_lossy(sink.prefix()).to_string();
            drop(sink);
            let f = std::fs::File::options().write(true).open(p).expect("failed to open output");
            f.set_len((digits + 1) as u64).expect("failed to truncate output");
            (written.min(digits + 1), prefix)
        } else if in_memory || env::var_os("PI_RADIX").is_some() {
            let pi_dec = if use_dec_sqrt {
                pi_rug
            } else {
                pi::gmp_bin_to_dec(pi_rug, bin_bits, precision)
            };
            use rug::integer::Order;
            let nat = malachite::Natural::from_owned_limbs_asc(pi_dec.to_digits::<u64>(Order::Lsf));
            drop(pi_dec);
            let raw = radix::to_decimal_string_owned(nat);
            (raw.len(), raw[..raw.len().min(50)].to_owned())
        } else if use_dec_sqrt {
            let (count, prefix, _last) = pi::gmp_decimal_summary(pi_rug, precision + 1);
            (count, prefix)
        } else {
            let prefix = pi::gmp_bin_top_50(&pi_rug, bin_bits);
            (digits + 1, prefix)
        }
    } else {
        // The sqrt only depends on the precision, so normally compute it on
        // the otherwise idle core while the binary split tree is built. At
        // >=1B digits the overlap itself becomes the problem: the sqrt
        // thread's workspace (plus its 400+ MB result, retained in the join
        // handle) stays resident through the split peak. There the sqrt is
        // a few percent of total runtime, so run it sequentially afterwards
        // and keep the split peak to the tree alone.
        let sqrt_handle = if sequential_sqrt {
            None
        } else {
            Some(std::thread::spawn(move || {
                sqrt_chudnovsky(precision)
            }))
        };

        // 1. Binary split
        let (tree, q_pow2) = binary_split_range_no_p_pow2(0, terms);
        if crate::search::mem_trace() {
            eprintln!(
                "    [mem] after split: {:.1} MB (peak {:.1} MB)",
                get_current_rss_mb(),
                get_peak_rss_mb()
            );
        }
        crate::search::trim_allocator();

        // 2, 3, 4: Sqrt, Division, Radix Conversion
        let sqrt_val = match sqrt_handle {
            Some(handle) => handle.join().expect("sqrt worker thread panicked"),
            None => sqrt_chudnovsky(precision),
        };

        if let Some(ref path) = stream_path {
            // Stream digits straight to file instead of materialising the full
            // string in memory (essential for very large outputs).
            let (written, prefix, _timings) =
                compute_pi_with_sqrt_owned_stream_pow2(tree, q_pow2, sqrt_val, 0.0, Path::new(path), 64, digits + 1)
                    .expect("failed to stream pi digits to file");
            (written, prefix)
        } else {
            let (value, _timings) = compute_pi_natural_pow2(tree, q_pow2, sqrt_val, 0.0);
            crate::search::trim_allocator();
            // An explicit backend selection still exercises the full converter.
            if in_memory || env::var_os("PI_RADIX").is_some() {
                let raw = radix::to_decimal_string_owned(value);
                (raw.len(), raw[..raw.len().min(50)].to_owned())
            } else {
                // Only the leading digits are extracted (needed for the
                // reference check); the full expansion is never materialised.
                let (count, prefix, _last) = radix::decimal_summary(value, precision + 1);
                (count, prefix)
            }
        }
    };

    let is_valid = verify_reference_digits(&prefix);

    let total_time = t0.elapsed().as_secs_f64();
    let peak_rss = get_peak_rss_mb();

    println!(
        "π digits       : {} {}",
        format_suffix(digits as u64),
        if is_valid { "(verified)" } else { "(CHECK FAILED)" }
    );
    if let Some(ref path) = stream_path {
        println!("Digits written : {} ({} bytes)", path, digit_count);
    }
    println!("Total time     : {:.2}s", total_time);
    println!("Peak RSS       : {:.1} MB", peak_rss);
}

fn run_search_mode(
    target: &str,
    max_digits: usize,
    mut chunk_size: usize,
    _num_workers: usize,
    _cpu_total: usize,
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
            sqrt_chudnovsky(current_limit + 10)
        });

        // 1. Binary split for new terms range [terms_completed, terms_needed)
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

        let active_tree = accumulated_tree.as_ref().unwrap();

        // 2, 3, 4: Sqrt, division, radix conversion
        let sqrt_val = sqrt_handle.join().expect("sqrt worker panicked");
        let (raw, _timings) = compute_pi_with_sqrt(active_tree, sqrt_val, 0.0);

        // Pattern Scan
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
    search::configure_allocator();
    let mut raw_args: Vec<String> = env::args().skip(1).collect();

    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }

    let in_memory = extract_in_memory_flag(&mut raw_args);
    binary_split::set_in_memory_only(in_memory);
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
        run_compute_mode(1_000_000, num_workers, cpu_total, in_memory);
        return;
    }

    let first = &raw_args[0];

    // Command dispatch
    match first.as_str() {
        "compute" => {
            let digits_str = raw_args.get(1).map(|s| s.as_str()).unwrap_or("1M");
            let digits = parse_suffix_number(digits_str).unwrap_or(1_000_000) as usize;
            run_compute_mode(digits, num_workers, cpu_total, in_memory);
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
            run_gmp_mode(digits, in_memory);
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
                    run_compute_mode(digits as usize, num_workers, cpu_total, in_memory);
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

fn run_gmp_mode(digits: usize, in_memory: bool) {
    let started = Instant::now();
    // Stream to file when PI_OUTPUT is set, or at >=1B digits (where
    // holding the full digit string in RAM is an avoidable second peak).
    let stream_path = if in_memory {
        None
    } else {
        env::var("PI_OUTPUT").ok().or_else(|| default_stream_path(digits))
    };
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
