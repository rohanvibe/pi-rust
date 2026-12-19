use crate::binary_split::binary_split_range_no_p_pow2;
use crate::pi::{compute_pi_with_sqrt_owned_pow2, verify_reference_digits};
use crate::search::{format_suffix, get_peak_rss_mb, search_pattern};
use crate::sqrt::sqrt_chudnovsky;
use std::time::Instant;

pub fn run_benchmark(digits: usize, num_workers: usize, pattern: Option<&str>) {
    crate::arithmetic::relax_large_slots_for_small(digits);
    let cpu_total = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let terms = ((digits as f64) / 14.181647462725477).ceil() as u64 + 1;
    let total_stages = if pattern.is_some() { 5 } else { 4 };

    println!("=======================================================");
    println!("  π Calculation & Architecture Benchmark (Rust Native)");
    println!("=======================================================");
    println!("Requested Digits : {}", format_suffix(digits as u64));
    println!("Chudnovsky Terms : {}", format_suffix(terms));
    println!(
        "Thread Config    : {} worker threads (on {} detected cores)",
        num_workers, cpu_total
    );
    if let Some(pat) = pattern {
        println!("Search Pattern   : \"{}\"", pat);
    }
    println!("Engine           : Pure Rust (Malachite)");
    println!("=======================================================\n");

    let total_start = Instant::now();

    // The square root only depends on the requested precision, not on the
    // binary split tree. With N-1 rayon workers on N cores, one core is idle
    // during the split, so compute the sqrt there concurrently.
    let precision = digits + 10;
    let sqrt_handle = std::thread::spawn(move || {
        let t = Instant::now();
        let value = sqrt_chudnovsky(precision);
        (value, t.elapsed().as_secs_f64())
    });

    // Stage 1: Binary Splitting
    print!("[Stage 1/{}] Running Chudnovsky Parallel Binary Split... ", total_stages);
    let t_split = Instant::now();
    let (tree, q_pow2) = binary_split_range_no_p_pow2(0, terms);
    let split_sec = t_split.elapsed().as_secs_f64();
    let terms_per_sec = (terms as f64) / split_sec;
    println!("Done ({:.3}s | {:.0} terms/sec)", split_sec, terms_per_sec);

    // Stage 2, 3, 4: Sqrt, Division, ToString
    print!("[Stage 2/{}] Computing Integer Sqrt... ", total_stages);
    let (sqrt_val, sqrt_sec) = sqrt_handle.join().expect("sqrt worker thread panicked");
    let (raw, timings) = compute_pi_with_sqrt_owned_pow2(tree, q_pow2, sqrt_val, sqrt_sec);
    println!("Done ({:.3}s, overlapped with split)", timings.sqrt_sec);

    println!("[Stage 3/{}] Performing High-Precision Division... Done ({:.3}s)", total_stages, timings.div_sec);
    println!("[Stage 4/{}] Base-10 Radix Conversion ({} digits)... Done ({:.3}s)", total_stages, format_suffix(digits as u64), timings.convert_sec);

    // Stage 5: Optional Pattern Search (only if requested by user)
    let mut search_time_us = 0.0;
    let mut search_res = None;

    if let Some(target) = pattern {
        print!("[Stage 5/{}] Pattern Scan for \"{}\"... ", total_stages, target);
        let t_search = Instant::now();
        search_res = search_pattern(&raw, target, digits);
        search_time_us = t_search.elapsed().as_secs_f64() * 1_000_000.0;
        println!("Done ({:.2} µs)", search_time_us);
    }

    let total_sec = total_start.elapsed().as_secs_f64();
    let peak_rss = get_peak_rss_mb();
    let is_correct = verify_reference_digits(&raw);

    println!("\n-------------------------------------------------------");
    println!("  STAGE-BY-STAGE PERFORMANCE BREAKDOWN");
    println!("-------------------------------------------------------");
    println!("Stage                      Time (s)     Percentage");
    println!("-------------------------------------------------------");
    println!(
        "1. Binary Splitting       {:8.3}s     {:6.1}%",
        split_sec,
        (split_sec / total_sec) * 100.0
    );
    println!(
        "2. Integer Square Root    {:8.3}s     (overlapped with split)",
        timings.sqrt_sec,
    );
    println!(
        "3. High-Precision Div     {:8.3}s     {:6.1}%",
        timings.div_sec,
        (timings.div_sec / total_sec) * 100.0
    );
    println!(
        "4. Radix Conversion       {:8.3}s     {:6.1}%",
        timings.convert_sec,
        (timings.convert_sec / total_sec) * 100.0
    );
    if pattern.is_some() {
        println!(
            "5. Pattern Scanning       {:8.6}s     {:6.3}%",
            search_time_us / 1e6,
            ((search_time_us / 1e6) / total_sec) * 100.0
        );
    }
    println!("-------------------------------------------------------");
    println!("Total Wall-Clock Time     {:8.3}s     100.0%", total_sec);
    println!("Peak Resident Memory (RSS): {:.1} MB", peak_rss);
    println!("Mathematical Accuracy Check: {}", if is_correct { "✅ PASSED (Matches Reference)" } else { "❌ FAILED" });
    if let Some(target) = pattern {
        if let Some(pos) = search_res {
            println!("Pattern Position          : \"{}\" found at decimal digit {}", target, format_suffix(pos as u64));
        } else {
            println!("Pattern Position          : \"{}\" NOT FOUND in calculated digits", target);
        }
    }
    println!("-------------------------------------------------------\n");
}
