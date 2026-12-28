use malachite::base::num::arithmetic::traits::{FloorSqrt, Pow};
use malachite::natural::Natural;

/// Computes floor(sqrt(10005 * 10^(2 * precision))).
///
/// This is the integer square root used by the Chudnovsky formula:
/// `pi = (Q * 426880 * sqrt(10005)) / T`.
/// Precision (in decimal digits) at or above which the square root is
/// computed with Rug/GMP instead of Malachite. Malachite's binary
/// exponentiation for `10^(2P)` keeps several full-size intermediates
/// plus its FFT scratch live at once — which can OOM the sqrt thread at
/// billion-digit scale. GMP's pow/isqrt workspace is ~2x the result.
/// The default engages only at ≈1B+ digits; below that (including 800M)
/// the faster normal Malachite path is used. Override with
/// `PI_SQRT_GMP_DIGITS`.
fn gmp_sqrt_min_digits() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PI_SQRT_GMP_DIGITS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or(1_000_000_000)
    })
}

/// Computes `floor(sqrt(10005 * 2^(2 * bits)))` using Newton's method for
/// `1 / sqrt(10005)`: `r' = r + r * (1 - 10005 * r^2) / 2`.
///
/// Compared to `mpz_sqrt(10005 << 2*bits)`:
/// - Uses squaring (`r^2`, ~1.5x faster than general mul) instead of `isqrt`.
/// - Uses `r * e` where `e` only has `~p` significant bits (half-size mul).
/// - Never allocates the full `2*bits` shifted radicand (`41.5 MB` at 50M),
///   cutting sqrt peak RSS roughly in half and finishing ~2x earlier.
pub fn sqrt_10005_bin_gmp(bits: u32) -> rug::Integer {
    if std::env::var_os("PI_MPZ_SQRT").is_some() || bits < 4096 {
        return sqrt_10005_bin_mpz(bits);
    }
    use rug::Integer as RugInteger;
    let t0 = std::time::Instant::now();
    let target_p = (bits as u64) + 32;

    // Balanced doubling schedule from target_p downwards.
    let mut steps = Vec::new();
    let mut cur = target_p;
    while cur > 48 {
        steps.push(cur);
        cur = (cur / 2) + 8;
        if cur >= *steps.last().unwrap() {
            break;
        }
    }
    steps.reverse();

    // Seed r ≈ 2^48 / sqrt(10005) (f64 gives ~48 accurate bits; refine once in u128).
    let mut p = 48u64;
    let r0 = ((1u128 << p) as f64 / 10_005f64.sqrt()).round() as u128;
    let mut r = RugInteger::from((r0 >> 64) as u64);
    r <<= 64u32;
    r += r0 as u64;

    for &q in &steps {
        // sq = 10005 * r^2  (exact squaring of p-bit r -> 2p+14 bits)
        let mut sq = r.clone();
        sq.square_mut();
        sq *= 10_005u32;

        // e = 2^(2p) - 10005 * r^2  (signed, only ~p+8 significant bits)
        let mut e = RugInteger::from(1u32);
        e <<= (2 * p) as u32;
        e -= &sq;
        drop(sq);

        // r_new = (r << (q - p)) + (r * e) >> (3*p - q + 1)
        // Trim r to `q - p + 32` bits when possible to keep the mul near `p x p`.
        let grow = q.saturating_sub(p);
        let sr = p.saturating_sub(grow + 32);
        let mut dr = if sr > 0 {
            RugInteger::from(&r >> (sr as u32))
        } else {
            r.clone()
        };
        dr *= &e;
        drop(e);
        let sh = (3 * p + 1).saturating_sub(q + sr);
        dr >>= sh as u32;

        r <<= grow as u32;
        r += &dr;
        drop(dr);
        p = q;
    }

    // sqrt(10005) * 2^bits = (10005 * r) >> (p - bits)
    r *= 10_005u32;
    r >>= (p - bits as u64) as u32;
    if crate::search::mem_trace() {
        eprintln!(
            "    [sqrt profile] newton inv_sqrt(10005): {:.3}s (target={} Mbit)",
            t0.elapsed().as_secs_f64(),
            bits / 1_000_000
        );
    }
    r
}

fn sqrt_10005_bin_mpz(bits: u32) -> rug::Integer {
    use rug::Integer as RugInteger;
    let t0 = std::time::Instant::now();
    let mut target = RugInteger::from(10_005u32);
    target <<= 2 * bits;
    let shl_sec = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    target.sqrt_mut();
    if crate::search::mem_trace() {
        eprintln!(
            "    [sqrt profile] bin shl: {:.3}s | isqrt (GMP): {:.3}s",
            shl_sec,
            t1.elapsed().as_secs_f64()
        );
    }
    target
}

pub fn sqrt_chudnovsky_gmp_raw(precision: usize) -> rug::Integer {
    use rug::{ops::Pow, Integer as RugInteger};
    let shift = (2 * precision) as u32;
    let t0 = std::time::Instant::now();
    // 10005 * 10^(2P) = (10005 * 5^(2P)) << (2P).
    let mut target = RugInteger::from(5).pow(shift);
    let pow_sec = t0.elapsed().as_secs_f64();
    target *= 10_005u32;
    target <<= shift;
    let t1 = std::time::Instant::now();
    target.sqrt_mut();
    if crate::search::mem_trace() {
        eprintln!(
            "    [sqrt profile] 5^2P pow (GMP): {:.3}s | isqrt (GMP): {:.3}s",
            pow_sec,
            t1.elapsed().as_secs_f64()
        );
    }
    target
}

fn sqrt_chudnovsky_gmp(precision: usize) -> Natural {
    use rug::integer::Order;
    let s = sqrt_chudnovsky_gmp_raw(precision);
    Natural::from_owned_limbs_asc(s.to_digits::<u64>(Order::Lsf))
}

#[inline]
pub fn sqrt_chudnovsky(precision: usize) -> Natural {
    if precision >= gmp_sqrt_min_digits()
        && precision <= (u32::MAX as usize) / 2
    {
        return sqrt_chudnovsky_gmp(precision);
    }
    let shift = 2 * precision as u64;
    let t0 = std::time::Instant::now();
    let mut target = Natural::from(5u32).pow(shift);
    let pow_sec = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    // 10005 * 10^(2P) = (10005 * 5^(2P)) << (2P), avoiding 2P zero bits in pow/mul.
    // (isqrt(4^P * m) != 2^P * isqrt(m) in general, so the shift must stay
    // before the square root.)
    target *= Natural::from(10005u32);
    let target = target << shift;
    let mul_sec = t1.elapsed().as_secs_f64();

    let t2 = std::time::Instant::now();
    let s = target.floor_sqrt();
    let sqrt_algo_sec = t2.elapsed().as_secs_f64();

    if crate::search::mem_trace() {
        eprintln!(
            "    [sqrt profile] 5^2P pow: {:.3}s | mul+shl: {:.3}s | isqrt: {:.3}s",
            pow_sec, mul_sec, sqrt_algo_sec
        );
    }
    s
}

/// Validates the integer square root invariant: s^2 <= n < (s + 1)^2
#[cfg(test)]
pub fn verify_sqrt_invariant(n: &Natural, s: &Natural) -> bool {
    let s_sq = s * s;
    if &s_sq > n {
        return false;
    }
    let s_plus_1 = s + Natural::from(1u32);
    let next_sq = &s_plus_1 * &s_plus_1;
    n < &next_sq
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sqrt_invariant() {
        for p in [1usize, 5, 10, 50] {
            let target = Natural::from(10005u32) * Natural::from(10u32).pow(2 * p as u64);
            let s = target.clone().floor_sqrt();
            assert!(verify_sqrt_invariant(&target, &s));
        }
    }
}
