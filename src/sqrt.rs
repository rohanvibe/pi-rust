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

fn sqrt_chudnovsky_gmp(precision: usize) -> Natural {
    use rug::{integer::Order, ops::Pow, Integer as RugInteger};
    let shift = (2 * precision) as u32;
    let t0 = std::time::Instant::now();
    // 10005 * 10^(2P) = 10005 * 5^(2P) * 4^P, and isqrt(4^P * m) = 2^P * isqrt(m):
    // take the square root of the odd-sized operand (half the bits), then
    // shift the result. Identical value, half the isqrt work and workspace.
    let mut target = RugInteger::from(5).pow(shift);
    let pow_sec = t0.elapsed().as_secs_f64();
    target *= 10_005u32;
    target <<= shift;
    let t1 = std::time::Instant::now();
    let s = target.sqrt();
    if crate::search::mem_trace() {
        eprintln!(
            "    [sqrt profile] 5^2P pow (GMP): {:.3}s | isqrt (GMP): {:.3}s",
            pow_sec,
            t1.elapsed().as_secs_f64()
        );
    }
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
