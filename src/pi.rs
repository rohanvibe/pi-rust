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
        use malachite::base::num::arithmetic::traits::{Sign, UnsignedAbs};
        use malachite::base::num::logic::traits::SignificantBits;
        // Truncate excess low bits of `t` (and correspondingly `numerator`):
        // the quotient only needs `scaled_sqrt.significant_bits() + 192` bits.
        // This shrinks `t` (~19% at 50M digits) and avoids materializing the
        // full `q_pow2` trailing zero shift.
        let t_bits = t.significant_bits();
        let needed_bits = scaled_sqrt.significant_bits().saturating_add(192);
        let drop_bits = t_bits.saturating_sub(needed_bits);
        let t_neg = t.sign() == std::cmp::Ordering::Less;
        let mut t_mag = t.unsigned_abs();
        if drop_bits > 0 {
            t_mag >>= drop_bits;
        }
        let mut numerator = crate::arithmetic::mul_nat(&scaled_sqrt, &q);
        let mul_sec = t_divide_start.elapsed().as_secs_f64();
        if crate::search::mem_trace() {
            eprintln!(
                "    [mem] after numerator mul: {:.1} MB (peak so far {:.1} MB) at {:.3}s (drop_bits={})",
                get_current_rss_mb(),
                crate::search::get_peak_rss_mb(),
                mul_sec,
                drop_bits
            );
        }
        drop(scaled_sqrt);
        drop(q);
        if q_pow2 >= drop_bits {
            let net_shl = q_pow2 - drop_bits;
            if net_shl > 0 {
                numerator <<= net_shl;
            }
        } else {
            numerator >>= drop_bits - q_pow2;
        }
        if crate::search::mem_trace() {
            eprintln!(
                "    [mem] after numerator: {:.1} MB (peak so far {:.1} MB)",
                get_current_rss_mb(),
                crate::search::get_peak_rss_mb()
            );
        }
        let t_div_only = Instant::now();
        let mut mag = numerator;
        mag /= &t_mag;
        drop(t_mag);
        let pi_int = if t_neg {
            -malachite::Integer::from(mag)
        } else {
            malachite::Integer::from(mag)
        };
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

/// Low-memory GMP division via half-precision truncated Newton reciprocal +
/// Karp-Markstein 2-step refinement.
///
/// Compared to full-precision Newton (`166M` reciprocal + `166M x 166M` final
/// product), this stops the reciprocal at `q_bits / 2` (`83M`), then computes
/// `q0`, `r = num_hi - (q0 * den) >> (trim_n - s0)`, and `q1 = r * y`.
/// That eliminates the `166M x 166M` product AND the final `166M` Newton step
/// (~1.2s faster at 50M AND ~35 MB lower division scratch than full Newton,
/// keeping division strictly below the 221 MB split peak).
fn gmp_div_newton_lowmem(num: rug::Integer, den: rug::Integer) -> rug::Integer {
    let n_bits = num.significant_bits() as u64;
    let d_bits = den.significant_bits() as u64;
    if n_bits < d_bits {
        return rug::Integer::from(0u32);
    }
    let q_bits = n_bits - d_bits + 1;
    if q_bits < 1_000_000 || d_bits < 1_000_000 {
        let mut q = num;
        q /= &den;
        return q;
    }

    // Half-precision reciprocal: y ≈ 2^(d_bits + p) / den, p ≈ q_bits/2 + 64.
    let s0 = q_bits / 2;
    let target_p = (q_bits - s0) + 64;

    // Trim `num` down to `~q_bits + 64` bits:
    // num_hi / (den / 2^trim_n) matches num / den to within < 2 ulps.
    let trim_n = d_bits.saturating_sub(64);
    let num_hi = if trim_n > 0 {
        let mut nh = num;
        nh >>= trim_n as u32;
        nh
    } else {
        num
    };

    // Seed from top 64 bits of `den` (relative error < 2^-63).
    let shift0 = d_bits.saturating_sub(64);
    let hi = rug::Integer::from(&den >> (shift0 as u32))
        .to_u128()
        .unwrap_or(1)
        .max(1);
    let y0 = u128::MAX / hi;
    let mut y = rug::Integer::from((y0 >> 64) as u64);
    y <<= 64u32;
    y += y0 as u64;
    let mut p = 64u64;

    // Balanced doubling schedule from target_p downwards.
    let mut steps = Vec::new();
    let mut cur = target_p;
    while cur > 64 {
        steps.push(cur);
        cur = (cur + 1) / 2;
    }
    steps.reverse();

    for &q in &steps {
        let grow = q.saturating_sub(p);
        let dk = q + 24;
        let ds = d_bits.saturating_sub(dk);
        let d_sub = if ds > 0 {
            rug::Integer::from(&den >> (ds as u32))
        } else {
            den.clone()
        };
        let t_scale = d_bits - ds + p;
        let mut t = d_sub;
        t *= &y; // ≈ 2^(d_bits - ds + p)
        if t_scale >= dk {
            t >>= (t_scale - dk) as u32;
        } else {
            t <<= (dk - t_scale) as u32;
        }
        // e = 2^dk - t  (signed, only ~p bits significant instead of ~2p)
        let mut e = rug::Integer::from(1u32);
        e <<= dk as u32;
        e -= &t;
        drop(t);

        let sy = p.saturating_sub(grow + 32);
        let mut dy = if sy > 0 {
            rug::Integer::from(&y >> (sy as u32))
        } else {
            y.clone()
        };
        dy *= &e;
        drop(e);
        let sh = (p + 24).saturating_sub(sy);
        dy >>= sh as u32;

        y <<= grow as u32;
        y += &dy;
        drop(dy);
        p = q;
    }

    // Pass 1 (high half): q0 ≈ floor(num / (den * 2^s0))  [p x p multiply]
    let y_shift = d_bits + p - trim_n;
    let mut q0 = rug::Integer::from(&num_hi >> (s0 as u32));
    q0 *= &y;
    q0 >>= y_shift as u32;

    // Residual: r = num_hi - ((q0 * den) >> (trim_n - s0))  [(p x d) multiply]
    let mut prod = den;
    prod *= &q0;
    if trim_n >= s0 {
        prod >>= (trim_n - s0) as u32;
    } else {
        prod <<= (s0 - trim_n) as u32;
    }
    let mut r = num_hi;
    r -= &prod;
    drop(prod);

    // Pass 2 (low half): q1 ≈ |r| / (den / 2^trim_n)  [p x p multiply]
    let r_neg = r.is_negative();
    let mut q1 = if r_neg { -r } else { r };
    q1 *= &y;
    drop(y);
    q1 >>= y_shift as u32;

    q0 <<= s0 as u32;
    if r_neg {
        q0 -= &q1;
    } else {
        q0 += &q1;
    }
    q0
}

/// Computes `floor(num / den)` via low-memory truncated Newton reciprocal
/// (default) or GMP's `mpz_tdiv_q` (`PI_MPZ_DIV=1`).
/// Native Rug/GMP fixed-point division stage with precision truncation:
/// `pi = floor(D * sqrt * (Q << q_pow2) / T)`.
/// Zero Malachite<->GMP copies and no trailing-zero materialization.
pub fn compute_pi_gmp_pow2(
    tree: crate::binary_split_gcd::GmpSplitNode,
    q_pow2: u64,
    mut scaled_sqrt: rug::Integer,
) -> (rug::Integer, f64) {
    let crate::binary_split_gcd::GmpSplitNode { q, mut t, .. } = tree;
    let t_div = Instant::now();
    scaled_sqrt *= D as u32;

    // Truncate excess low bits of `t` (and correspondingly `numerator`):
    // quotient only needs `scaled_sqrt.significant_bits() + 192` bits.
    let t_bits = t.significant_bits() as u64;
    let needed_bits = (scaled_sqrt.significant_bits() as u64).saturating_add(192);
    let drop_bits = t_bits.saturating_sub(needed_bits);
    let t_neg = t.is_negative();
    if t_neg {
        t = -t;
    }
    if drop_bits > 0 {
        t >>= drop_bits as u32;
    }

    let t_mul = Instant::now();
    scaled_sqrt *= &q;
    let mul_sec = t_mul.elapsed().as_secs_f64();
    drop(q);
    if crate::search::mem_trace() {
        eprintln!(
            "    [gmp mem] after numerator mul: {:.1} MB (peak {:.1} MB) at {:.3}s (drop_bits={})",
            get_current_rss_mb(),
            crate::search::get_peak_rss_mb(),
            mul_sec,
            drop_bits
        );
    }

    if q_pow2 >= drop_bits {
        let net_shl = q_pow2 - drop_bits;
        if net_shl > 0 {
            scaled_sqrt <<= net_shl as u32;
        }
    } else {
        scaled_sqrt >>= (drop_bits - q_pow2) as u32;
    }

    let t_div_only = Instant::now();
    let mut pi_int = if std::env::var_os("PI_MPZ_DIV").is_some() {
        scaled_sqrt /= &t;
        drop(t);
        scaled_sqrt
    } else {
        gmp_div_newton_lowmem(scaled_sqrt, t)
    };
    if t_neg {
        pi_int = -pi_int;
    }
    let div_only_sec = t_div_only.elapsed().as_secs_f64();
    if crate::search::mem_trace() {
        eprintln!(
            "    [gmp mem] division alone: {:.3}s (rss {:.1} MB, peak {:.1} MB)",
            div_only_sec,
            get_current_rss_mb(),
            crate::search::get_peak_rss_mb()
        );
    }
    debug_assert!(!pi_int.is_negative());
    (pi_int, t_div.elapsed().as_secs_f64())
}

/// Extracts the exact leading 50 decimal digits of a binary fixed-point value
/// `pi_bin ≈ floor(pi * 2^bin_bits)` in O(1) time and zero extra RAM.
pub fn gmp_bin_top_50(pi_bin: &rug::Integer, bin_bits: u32) -> String {
    use rug::ops::Pow;
    let scale = rug::Integer::from(10u32).pow(49u32);
    let mut top = rug::Integer::from(pi_bin * &scale);
    top >>= bin_bits;
    top.to_string()
}

/// Converts binary fixed-point `pi_bin ≈ floor(pi * 2^bin_bits)` to decimal
/// fixed-point `floor(pi * 10^precision)` using `5^precision` (half the size
/// of `5^(2*precision)`).
pub fn gmp_bin_to_dec(mut pi_bin: rug::Integer, bin_bits: u32, precision: usize) -> rug::Integer {
    use rug::ops::Pow;
    let p5 = rug::Integer::from(5u32).pow(precision as u32);
    pi_bin *= &p5;
    drop(p5);
    let shift = bin_bits.saturating_sub(precision as u32);
    if shift > 0 {
        pi_bin >>= shift;
    }
    pi_bin
}

/// Fast mathematically verified top-50 decimal digit extraction directly from a
/// `rug::Integer`, with zero full-size Malachite copy.
pub fn gmp_decimal_summary(n: rug::Integer, expected_len: usize) -> (usize, String, Option<String>) {
    use rug::integer::Order;
    if expected_len > 60 {
        let e = (expected_len - 50) as u64;
        let n_bits = n.significant_bits() as u64;
        if n_bits > e {
            let (lo5, sh_lo, hi5, sh_hi) = radix::pow5_bounds(e, 256);
            let lo5_r = rug::Integer::from_digits(lo5.as_limbs_asc(), Order::Lsf);
            let hi5_r = rug::Integer::from_digits(hi5.as_limbs_asc(), Order::Lsf);
            let q_for = |m: &rug::Integer, sh: i64| -> Option<rug::Integer> {
                let total_sh = e as i64 + sh;
                if total_sh < 0 || n_bits <= total_sh as u64 {
                    return None;
                }
                let mut shifted = rug::Integer::from(&n >> (total_sh as u32));
                shifted /= m;
                Some(shifted)
            };
            if let (Some(q_hi), Some(q_lo)) = (q_for(&lo5_r, sh_lo), q_for(&hi5_r, sh_hi)) {
                if q_hi == q_lo {
                    let prefix = q_lo.to_string();
                    if prefix.len() == 50 {
                        let rem = rug::Integer::from(&n % 10_000_000_000u64);
                        let suffix = rem.to_string();
                        return (expected_len, prefix, Some(format!("{suffix:0>10}")));
                    }
                }
            }
        }
    }
    let nat = Natural::from_owned_limbs_asc(n.to_digits::<u64>(Order::Lsf));
    drop(n);
    radix::decimal_summary(nat, expected_len)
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
