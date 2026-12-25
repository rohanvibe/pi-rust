use crate::arithmetic::{SplitNode, D};
use crate::radix;
use crate::radix::CountingSink;
use crate::sqrt::sqrt_chudnovsky;
use malachite::Natural;
use std::fs::File;
use std::io;
use std::path::Path;
use std::time::Instant;
use crate::search::get_current_rss_mb;

pub const KNOWN_FIRST_50_DIGITS: &str =
    "31415926535897932384626433832795028841971693993751";

#[derive(Clone, Debug, Default)]
pub struct PiStageTimings {
    pub sqrt_sec: f64,
    pub div_sec: f64,
    pub convert_sec: f64,
}

/// Computes Pi to `digits` precision using the accumulated Chudnovsky binary split tree.
/// Returns the decimal string representation (e.g. "314159...") and per-stage timings.
#[allow(dead_code)]
pub fn compute_pi(tree: &SplitNode, digits: usize) -> (String, PiStageTimings) {
    // 10 guard digits to guarantee mathematical precision
    let precision = digits + 10;

    // 1. Sqrt stage
    let t_sqrt = Instant::now();
    let sqrt_val = sqrt_chudnovsky(precision);
    let sqrt_sec = t_sqrt.elapsed().as_secs_f64();

    compute_pi_with_sqrt(tree, sqrt_val, sqrt_sec)
}

/// Same as [`compute_pi`], but takes an already-computed `sqrt(10005 * 10^2P)`.
///
/// This lets callers compute the square root on a spare core while the binary
/// split tree is being built, since the root does not depend on the tree.
pub fn compute_pi_with_sqrt(
    tree: &SplitNode,
    sqrt_val: Natural,
    sqrt_sec: f64,
) -> (String, PiStageTimings) {
    // 2. Division stage
    let t_div = Instant::now();
    let t_num_start = Instant::now();
    let mut scaled_sqrt = sqrt_val;
    scaled_sqrt *= Natural::from(D);
    let numerator = crate::arithmetic::mul_nat(&scaled_sqrt, &tree.q);
    drop(scaled_sqrt);
    let num_sec = t_num_start.elapsed().as_secs_f64();

    let t_divide_start = Instant::now();
    // Integer division truncates toward zero, matching the fixed-point
    // Chudnovsky evaluation. The numerator is consumed so the division
    // runs in place on its limb buffer.
    let pi_int = crate::arithmetic::div_dispatch(numerator, &tree.t);
    let divide_sec = t_divide_start.elapsed().as_secs_f64();
    let div_sec = t_div.elapsed().as_secs_f64();
    if crate::search::mem_trace() {
        eprintln!(
            "    [div profile] numerator (sqrt * Q): {:.3}s | divide (num / T): {:.3}s",
            num_sec, divide_sec
        );
    }

    let pi_nat = Natural::try_from(pi_int)
        .expect("Chudnovsky evaluation produced a negative Pi value (unexpected T sign)");

    // 3. Decimal Radix Conversion
    let t_conv = Instant::now();
    let raw = radix::to_decimal_string_owned(pi_nat);
    let convert_sec = t_conv.elapsed().as_secs_f64();
    if crate::search::mem_trace() {
        eprintln!("    [mem] after convert: {:.1} MB", get_current_rss_mb());
    }

    (
        raw,
        PiStageTimings {
            sqrt_sec,
            div_sec,
            convert_sec,
        },
    )
}

/// Performs the fixed-point division stage: `pi = floor(D * sqrt * Q / T)`.
///
/// Consumes the tree so the huge `Q` numerator factor is released as soon as
/// the numerator is formed, lowering peak RSS during the division without
/// changing the result. Returns the integer part of Pi as a `Natural` plus the
/// division timings.
#[allow(dead_code)]
pub fn compute_pi_natural(
    tree: SplitNode,
    sqrt_val: Natural,
    sqrt_sec: f64,
) -> (Natural, PiStageTimings) {
    compute_pi_natural_pow2(tree, 0, sqrt_val, sqrt_sec)
}

pub fn compute_pi_natural_pow2(
    tree: SplitNode,
    q_pow2: u64,
    sqrt_val: Natural,
    sqrt_sec: f64,
) -> (Natural, PiStageTimings) {
    let SplitNode { q, t, .. } = tree;

    // 2. Division stage
    let t_div = Instant::now();
    let t_num_start = Instant::now();
    let mut scaled_sqrt = sqrt_val;
    scaled_sqrt *= Natural::from(D);
    let num_sec = t_num_start.elapsed().as_secs_f64();

    let t_divide_start = Instant::now();
    if crate::search::mem_trace() {
        use malachite::base::num::logic::traits::SignificantBits;
        eprintln!(
            "    [sizes] rss={:.1} MB peak={:.1} MB scaled_sqrt={} Mbit q={} Mbit t={} Mbit q_pow2={}",
            get_current_rss_mb(),
            crate::search::get_peak_rss_mb(),
            scaled_sqrt.significant_bits() / 1_000_000,
            q.significant_bits() / 1_000_000,
            t.significant_bits() / 1_000_000,
            q_pow2
        );
    }
    let pi_int = if crate::arithmetic::mul_wants_gmp(&scaled_sqrt, &q) {
        // Huge sizes: consume the operands into Rug/GMP one at a time
        // (see `mul_div_gmp_owned`).
        let q_full = if q_pow2 > 0 { q << q_pow2 } else { q };
        let pi_int = crate::arithmetic::mul_div_gmp_owned(scaled_sqrt, q_full, t);
        if crate::search::mem_trace() {
            eprintln!("    [mem] after numerator+divide (GMP): {:.1} MB", get_current_rss_mb());
        }
        pi_int
    } else {
        // Multiply without trailing zero bits from `q_pow2`, then shift left.
        let mut numerator = crate::arithmetic::mul_nat(&scaled_sqrt, &q);
        let mul_sec = t_divide_start.elapsed().as_secs_f64();
        if crate::search::mem_trace() {
            eprintln!(
                "    [mem] after numerator mul: {:.1} MB (peak so far {:.1} MB) at {:.3}s",
                get_current_rss_mb(),
                crate::search::get_peak_rss_mb(),
                mul_sec
            );
        }
        drop(scaled_sqrt);
        drop(q);
        if q_pow2 > 0 {
            numerator <<= q_pow2;
        }
        if crate::search::mem_trace() {
            eprintln!(
                "    [mem] after numerator: {:.1} MB (peak so far {:.1} MB)",
                get_current_rss_mb(),
                crate::search::get_peak_rss_mb()
            );
        }
        let t_div_only = Instant::now();
        let pi_int = crate::arithmetic::div_dispatch(numerator, &t);
        if crate::search::mem_trace() {
            eprintln!(
                "    [mem] division alone: {:.3}s (peak so far {:.1} MB)",
                t_div_only.elapsed().as_secs_f64(),
                crate::search::get_peak_rss_mb()
            );
        }
        pi_int
    };
    let divide_sec = t_divide_start.elapsed().as_secs_f64();
    if crate::search::mem_trace() {
        eprintln!("    [mem] after divide: {:.1} MB", get_current_rss_mb());
    }
    let div_sec = t_div.elapsed().as_secs_f64();
    if crate::search::mem_trace() {
        eprintln!(
            "    [div profile] scaled_sqrt: {:.3}s | numerator+divide: {:.3}s",
            num_sec, divide_sec
        );
    }

    let pi_nat = Natural::try_from(pi_int)
        .expect("Chudnovsky evaluation produced a negative Pi value (unexpected T sign)");

    (
        pi_nat,
        PiStageTimings {
            sqrt_sec,
            div_sec,
            convert_sec: 0.0,
        },
    )
}

/// Same as [`compute_pi_with_sqrt`], but consumes the tree so the huge `Q`
/// numerator factor can be freed as soon as the numerator is formed. This
/// lowers peak RSS during the division stage without changing the result.
#[allow(dead_code)]
pub fn compute_pi_with_sqrt_owned(
    tree: SplitNode,
    sqrt_val: Natural,
    sqrt_sec: f64,
) -> (String, PiStageTimings) {
    compute_pi_with_sqrt_owned_pow2(tree, 0, sqrt_val, sqrt_sec)
}

pub fn compute_pi_with_sqrt_owned_pow2(
    tree: SplitNode,
    q_pow2: u64,
    sqrt_val: Natural,
    sqrt_sec: f64,
) -> (String, PiStageTimings) {
    let (pi_nat, mut timings) = compute_pi_natural_pow2(tree, q_pow2, sqrt_val, sqrt_sec);
    crate::search::trim_allocator();

    // 3. Decimal Radix Conversion
    let t_conv = Instant::now();
    let raw = radix::to_decimal_string_owned(pi_nat);
    let convert_sec = t_conv.elapsed().as_secs_f64();
    timings.convert_sec = convert_sec;
    if crate::search::mem_trace() {
        eprintln!("    [mem] after convert: {:.1} MB", get_current_rss_mb());
    }

    (
        raw,
        timings,
    )
}

/// Like [`compute_pi_with_sqrt_owned`], but streams the decimal digits directly
/// to `path` instead of materialising the full digit string in memory. This is
/// the memory-friendly path for very large outputs (e.g. billion-digit runs,
/// where the output string alone is ~1 GiB).
///
/// `limit` is the maximum number of bytes to keep in the file (normally
/// `digits + 1`); the integer part of Pi contains 10 extra guard digits which
/// are truncated away.
///
/// Returns `(digits_written, prefix, timings)` where `prefix` holds the first
/// `prefix_cap` digits (suitable for reference verification).
#[allow(dead_code)]
pub fn compute_pi_with_sqrt_owned_stream(
    tree: SplitNode,
    sqrt_val: Natural,
    sqrt_sec: f64,
    path: &Path,
    prefix_cap: usize,
    limit: usize,
) -> io::Result<(usize, String, PiStageTimings)> {
    compute_pi_with_sqrt_owned_stream_pow2(tree, 0, sqrt_val, sqrt_sec, path, prefix_cap, limit)
}

pub fn compute_pi_with_sqrt_owned_stream_pow2(
    tree: SplitNode,
    q_pow2: u64,
    sqrt_val: Natural,
    sqrt_sec: f64,
    path: &Path,
    prefix_cap: usize,
    limit: usize,
) -> io::Result<(usize, String, PiStageTimings)> {
    let (pi_nat, mut timings) = compute_pi_natural_pow2(tree, q_pow2, sqrt_val, sqrt_sec);
    crate::search::trim_allocator();

    // 3. Decimal Radix Conversion — streamed to file. `pi_nat` is moved
    // into the writer (no 415 MB clone at 1B digits kept alive alongside).
    let t_conv = Instant::now();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut sink = CountingSink::new(file, prefix_cap);
    let written = radix::write_decimal_to(pi_nat, &mut sink)?;
    let prefix = String::from_utf8_lossy(sink.prefix()).to_string();
    drop(sink); // close the file handle held by CountingSink
    let convert_sec = t_conv.elapsed().as_secs_f64();
    timings.convert_sec = convert_sec;
    if crate::search::mem_trace() {
        eprintln!("    [mem] after convert (streamed): {:.1} MB", get_current_rss_mb());
    }

    // Truncate to the requested limit, dropping the 10 guard digits.
    let f = File::options().write(true).open(path)?;
    f.set_len(limit as u64)?;
    drop(f);

    Ok((written.min(limit), prefix, timings))
}

/// Verifies whether the computed decimal string matches the trusted reference digits of Pi.
pub fn verify_reference_digits(raw: &str) -> bool {
    let check_len = std::cmp::min(raw.len(), KNOWN_FIRST_50_DIGITS.len());
    &raw[..check_len] == &KNOWN_FIRST_50_DIGITS[..check_len]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_split::{binary_split_range, binary_split_range_no_p};

    #[test]
    fn test_pi_reference_accuracy() {
        let terms = 100u64;
        let tree = binary_split_range(0, terms);
        let (raw, _) = compute_pi(&tree, 50);
        assert!(verify_reference_digits(&raw));
        assert_eq!(&raw[..50], KNOWN_FIRST_50_DIGITS);
    }

    #[test]
    fn test_no_p_tree_matches_full_tree() {
        let terms = 500u64;
        let full = binary_split_range(0, terms);
        let no_p = binary_split_range_no_p(0, terms);
        let (a, _) = compute_pi(&full, 100);
        let (b, _) = compute_pi(&no_p, 100);
        assert_eq!(a, b);
        assert!(verify_reference_digits(&a));
    }

    /// Independent reference generated with Python's `decimal` module using
    /// Machin's formula, `pi/4 = 4*atan(1/5) - atan(1/239)`.
    const KNOWN_FIRST_300_DIGITS: &str = concat!(
        "31415926535897932384626433832795028841971693993751",
        "05820974944592307816406286208998628034825342117067",
        "98214808651328230664709384460955058223172535940812",
        "84811174502841027019385211055596446229489549303819",
        "64428810975665933446128475648233786783165271201909",
        "14564856692346034861045432664821339360726024914127",
    );

    #[test]
    fn test_pi_first_300_digits() {
        let terms = 50u64;
        let tree = binary_split_range_no_p(0, terms);
        let (raw, _) = compute_pi(&tree, 300);
        assert_eq!(&raw[..300], KNOWN_FIRST_300_DIGITS);
    }
}
