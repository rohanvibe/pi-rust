use malachite::base::num::arithmetic::traits::{FloorSqrt, Pow};
use malachite::natural::Natural;

/// Computes floor(sqrt(10005 * 10^(2 * precision))).
///
/// This is the integer square root used by the Chudnovsky formula:
/// `pi = (Q * 426880 * sqrt(10005)) / T`.
#[inline]
pub fn sqrt_chudnovsky(precision: usize) -> Natural {
    let t0 = std::time::Instant::now();
    let p = Natural::from(10u32).pow(2 * precision as u64);
    let pow_sec = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let target = Natural::from(10005u32) * p;
    let mul_sec = t1.elapsed().as_secs_f64();

    let t2 = std::time::Instant::now();
    let s = target.floor_sqrt();
    let sqrt_algo_sec = t2.elapsed().as_secs_f64();

    eprintln!(
        "    [sqrt profile] 10^2P pow: {:.3}s | mul 10005: {:.3}s | isqrt: {:.3}s",
        pow_sec, mul_sec, sqrt_algo_sec
    );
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
