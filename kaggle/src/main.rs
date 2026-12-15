mod arithmetic;
mod benchmark;
mod binary_split;
mod pi;
mod radix;
mod search;
mod sqrt;

#[cfg(feature = "mimalloc")]
use mimalloc::MiMalloc;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static ALLOC: MiMalloc = MiMalloc;

use arithmetic::{combine_owned, combine_par, SplitNode};
use benchmark::run_benchmark;
use binary_split::{binary_split_range, binary_split_range_no_p};
use pi::{compute_pi_with_sqrt, compute_pi_with_sqrt_owned, compute_pi_with_sqrt_owned_stream, verify_reference_digits, KNOWN_FIRST_50_DIGITS};
use search::{format_suffix, format_surrounding, get_current_rss_mb, get_peak_rss_mb, parse_suffix_number, search_pattern};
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
    pi_engine <pattern> <digits> [chunk]        Positional shorthand for pattern search

OPTIONS:
    --workers <N>   Set explicit worker threads (default: optimal for CPU core count)
    --kaggle        Tune for a Kaggle notebook: use every core, scale the large-
                    multiply gates to the detected RAM, and report resources.
                    Also auto-enabled when /kaggle/working exists or the
                    KAGGLE_KERNEL_RUN_TYPE environment variable is present.
    -h, --help      Display this help message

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

fn total_ram_mb() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|contents| {
            contents.lines().find_map(|line| {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    rest.split_whitespace()
                        .next()
                        .and_then(|kb| kb.parse::<u64>().ok())
                } else {
                    None
                }
            })
        })
        .map(|kb| kb / 1024)
        .unwrap_or(0)
}

/// Container memory limit, if the kernel exposes one. Kaggle runs inside a
/// cgroup, and `/proc/meminfo` may report the host's total rather than the
/// session's limit. Taking the minimum keeps the multiply gate honest.
fn cgroup_memory_limit_mb() -> Option<u64> {
    for path in [
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ] {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        let text = text.trim();
        if text == "max" {
            continue;
        }
        let Ok(bytes) = text.parse::<u64>() else {
            continue;
        };
        // Ignore "unlimited" sentinels (e.g. cgroup v1 uses ~2^63).
        if bytes > 0 && bytes < (1u64 << 60) {
            return Some(bytes / (1024 * 1024));
        }
    }
    None
}

fn effective_ram_mb() -> u64 {
    let total = total_ram_mb();
    match cgroup_memory_limit_mb() {
        Some(limit) if limit > 0 && limit < total => limit,
        _ => total,
    }
}

fn kaggle_detected() -> bool {
    std::env::var_os("KAGGLE_KERNEL_RUN_TYPE").is_some()
        || std::path::Path::new("/kaggle/working").is_dir()
        || std::env::var_os("PI_KAGGLE").is_some()
}

fn extract_switch(args: &mut Vec<String>, name: &str) -> bool {
    if let Some(pos) = args.iter().position(|r| r == name) {
        args.remove(pos);
        true
    } else {
        false
    }
}

fn set_env_default(name: &str, value: &str) {
    if std::env::var_os(name).is_none() {
        std::env::set_var(name, value);
    }
}

/// Pick multiply-gate slot counts from the RAM the session actually has.
///
/// The huge tier is the one that matters: at billion-digit scale a single
/// root-sized FFT multiply wants roughly 10-12 GB of scratch. Kaggle's CPU
/// notebook has 30 GB, so huge products must stay serial there. The TPU VM
/// has 330 GB, so several can safely overlap.
fn kaggle_gate_slots(ram_mb: u64, workers: usize) -> (usize, usize) {
    let (huge, large) = if ram_mb >= 200_000 {
        (4, 16) // 330 GB TPU VM
    } else if ram_mb >= 60_000 {
        (2, 8)
    } else if ram_mb >= 12_000 {
        (1, 4) // 30 GB CPU notebook
    } else {
        (1, 2)
    };
    let workers = workers.max(1);
    (huge.min(workers), large.min(workers))
}

fn configure_thread_pool(user_workers: Option<usize>, kaggle: bool) -> (usize, usize) {
    let cpu_total = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let num_workers = match user_workers {
        Some(w) if w > 0 => w,
        // Leave one core free: the integer square root runs on a dedicated
        // thread concurrently with the binary split, and the OS needs
        // headroom. On a 4-core i5-6500T this selects 3 workers, which
        // benchmarked fastest overall (and used less RAM than 4).
        //
        // On Kaggle we deliberately use every core: the sqrt is a small
        // fraction of the run at billion-digit scale, and after it finishes
        // there is no reason to leave a core idle.
        _ if kaggle => cpu_total,
        _ => std::cmp::max(1, cpu_total.saturating_sub(1)),
    };

    if kaggle {
        // Must be set before the first multiply initialises the gate.
        let ram = effective_ram_mb();
        set_env_default("PI_MUL_CONCURRENCY", &num_workers.to_string());
        let (huge_slots, large_slots) = kaggle_gate_slots(ram, num_workers);
        set_env_default("PI_MUL_HUGE_SLOTS", &huge_slots.to_string());
        set_env_default("PI_MUL_LARGE_SLOTS", &large_slots.to_string());
    }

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

fn run_compute_mode(digits: usize, num_workers: usize, cpu_total: usize) {
    let terms = ((digits as f64) / 14.181647462725477).ceil() as u64 + 1;

    println!("=======================================================");
    println!("  π Computation Engine (Rust / High-Performance)");
    println!("=======================================================");
    println!("Digits to Calc: {}", format_suffix(digits as u64));
    println!("Chudnovsky Sum: {} terms", format_suffix(terms));
    println!(
        "CPU Config    : {} worker threads on {} cores",
        num_workers, cpu_total
    );
    println!("Engine        : Malachite arbitrary precision (system allocator)");
    println!("=======================================================\n");

    let t0 = Instant::now();
    let sampler_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sampler_stop2 = sampler_stop.clone();
    let t0c = t0;
    std::thread::spawn(move || {
        let mut max=(0.0f64,0.0f64);
        while !sampler_stop2.load(std::sync::atomic::Ordering::Relaxed) {
            if let Ok(c)=std::fs::read_to_string("/proc/self/status") {
                for line in c.lines() {
                    if line.starts_with("VmRSS:") {
                        let kb: f64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
                        let mb=kb/1024.0;
                        let el=t0c.elapsed().as_secs_f64();
                        if mb>max.0 { max=(mb,el); }
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        eprintln!("    [sampler] max RSS {:.1} MB at t={:.2}s", max.0, max.1);
    });
    // The sqrt only depends on the precision, so compute it on the otherwise
    // idle core while the binary split tree is built.
    let precision = digits + 10;
    let sqrt_handle = std::thread::spawn(move || {
        let t = Instant::now();
        let value = sqrt_chudnovsky(precision);
        (value, t.elapsed().as_secs_f64())
    });

    // 1. Binary split
    print!("[1/4] Calculating {} Chudnovsky terms... ", format_suffix(terms));
    let _ = io::stdout().flush();
    let t_split = Instant::now();
    let tree = binary_split_range_no_p(0, terms);
    let split_sec = t_split.elapsed().as_secs_f64();
    println!("Done ({:.2}s)", split_sec);
    eprintln!("    [mem] after split: {:.1} MB", get_current_rss_mb());

    // 2, 3, 4: Sqrt, Division, Radix Conversion
    print!("[2/4] Integer square root ({} precision)... ", format_suffix(digits as u64));
    let _ = io::stdout().flush();
    let (sqrt_val, sqrt_sec) = sqrt_handle.join().expect("sqrt worker thread panicked");

    let stream_path = env::var("PI_OUTPUT").ok();
    let (digit_count, prefix, _timings, raw) = if let Some(ref path) = stream_path {
        // Stream digits straight to file instead of materialising the full
        // string in memory (essential for very large outputs).
        let (written, prefix, timings) =
            compute_pi_with_sqrt_owned_stream(tree, sqrt_val, sqrt_sec, Path::new(path), 64, digits + 1)
                .expect("failed to stream pi digits to file");
        println!("Done ({:.2}s, overlapped with split)", timings.sqrt_sec);
        println!("[3/4] High-precision division... Done ({:.2}s)", timings.div_sec);
        println!("[4/4] Base-10 radix conversion (streamed to {})... Done ({:.2}s)", path, timings.convert_sec);
        (written, prefix, timings, None)
    } else {
        let (raw, timings) = compute_pi_with_sqrt_owned(tree, sqrt_val, sqrt_sec);
        println!("Done ({:.2}s, overlapped with split)", timings.sqrt_sec);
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

    sampler_stop.store(true,std::sync::atomic::Ordering::Relaxed);
    std::thread::sleep(std::time::Duration::from_millis(150));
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
        "CPU Config    : {} worker threads on {} cores",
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
        accumulated_tree = match accumulated_tree {
            Some(prev) => {
                let len = terms_needed;
                if len > 32768 {
                    Some(combine_par(&prev, &new_tree))
                } else {
                    Some(combine_owned(prev, new_tree))
                }
            }
            None => Some(new_tree),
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
        let search_res = search_pattern(&raw, target, current_limit);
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

fn main() {
    let mut raw_args: Vec<String> = env::args().skip(1).collect();

    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }

    let kaggle_flag = extract_switch(&mut raw_args, "--kaggle");
    let user_workers = extract_workers_flag(&mut raw_args);
    let kaggle = kaggle_flag || kaggle_detected();
    let ram_mb = effective_ram_mb();
    let (num_workers, cpu_total) = configure_thread_pool(user_workers, kaggle);
    if kaggle {
        eprintln!(
            "[kaggle] {} cores | {} MB RAM | {} split workers | huge/large slots {}/{}",
            cpu_total,
            ram_mb,
            num_workers,
            std::env::var("PI_MUL_HUGE_SLOTS").unwrap_or_else(|_| "?".to_string()),
            std::env::var("PI_MUL_LARGE_SLOTS").unwrap_or_else(|_| "?".to_string()),
        );
    }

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
                if max_digits >= 20_000_000 {
                    5_000_000
                } else if max_digits >= 10_000_000 {
                    2_000_000
                } else {
                    max_digits
                }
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
                if max_digits >= 20_000_000 {
                    5_000_000
                } else if max_digits >= 10_000_000 {
                    2_000_000
                } else {
                    max_digits
                }
            };

            run_search_mode(target, max_digits, chunk_size, num_workers, cpu_total);
        }
    }
}
