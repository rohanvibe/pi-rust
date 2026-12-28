//! Chudnovsky binary splitting with prime-factor cancellation and odd-Q
//! exponent tracking.
//!
//! At each merge, `gcd(P_left, Q_right)` is found by intersecting sorted
//! prime-exponent lists, built via a balanced product tree, and divided out
//! of both operands before combining. Factors of 2 are also stripped out of
//! `Q` and tracked in `q_pow2`, eliminating ~18 trailing zero bits per term
//! from every `Q * Q`, `T * Q`, and `sqrt * Q` multiplication.

use crate::arithmetic::{
    div_exact_nat_assign, leaf_block, mul_int_nat, mul_int_owned_nat, mul_nat, mul_nat_int,
    mul_nat_owned_int, SplitNode,
};
use malachite::base::num::arithmetic::traits::Pow;
use malachite::Natural;
use rayon::prelude::*;

const LEAF_BLOCK: u64 = 128;
const PARALLEL_COMBINE_TERMS: u64 = 8_192;
// P(n) = (6n-5)(2n-1)(6n-1) is always odd, so factor 2 in C = 640320^3/24
// never cancels with P; it is handled separately via `q_pow2`.
const C_FACTORS: [(u32, u32); 4] = [(3, 2), (5, 3), (23, 3), (29, 3)];

type Factors = Vec<(u32, u32)>;

/// Odd-only smallest-prime-factor sieve over `[3, limit]`.
struct Sieve {
    smallest: SmallestFactors,
    factor_bound: u32,
}

enum SmallestFactors {
    /// Zero denotes a prime or a number with no tracked factor. A composite's
    /// smallest factor is at most sqrt(limit), so 16 bits suffice here.
    Compact(Vec<u16>),
    Wide(Vec<u32>),
}

impl Sieve {
    fn new(limit: usize, factor_bound: u32) -> Self {
        let half = if limit < 3 { 0 } else { (limit - 1) / 2 };
        if (limit as u64) <= u64::from(u16::MAX).pow(2) {
            let mut smallest = vec![0u16; half + 1];
            let mut primes = Vec::<u16>::new();
            for i in 1..=half {
                let n = 2 * i + 1;
                let spf = smallest[i] as usize;
                if spf == 0 && n <= limit / n && n <= factor_bound as usize {
                    primes.push(n as u16);
                }
                for &prime in &primes {
                    let p = prime as usize;
                    if (spf != 0 && p > spf) || p > limit / n {
                        break;
                    }
                    smallest[(n * p) >> 1] = prime;
                }
            }
            return Self {
                smallest: SmallestFactors::Compact(smallest),
                factor_bound,
            };
        }
        let mut smallest = vec![0u32; half + 1];
        let mut primes = Vec::new();
        for i in 1..=half {
            let n = 2 * i + 1;
            if smallest[i] == 0 {
                smallest[i] = n as u32;
                if (n as u64) <= (factor_bound as u64) {
                    primes.push(n as u32);
                }
            }
            let spf = smallest[i];
            for &p in &primes {
                let composite = n.saturating_mul(p as usize);
                if p > spf || composite > limit {
                    break;
                }
                smallest[composite >> 1] = p;
            }
        }
        Self {
            smallest: SmallestFactors::Wide(smallest),
            factor_bound,
        }
    }

    #[inline]
    fn append_odd_factors(&self, mut n: u64, out: &mut Vec<u32>) {
        while n > 1 {
            let p = match &self.smallest {
                SmallestFactors::Compact(table) => {
                    let factor = table[(n >> 1) as usize];
                    if factor == 0 { n } else { u64::from(factor) }
                }
                SmallestFactors::Wide(table) => u64::from(table[(n >> 1) as usize]),
            };
            if p > u64::from(self.factor_bound) {
                break;
            }
            out.push(p as u32);
            n /= p;
        }
    }

    #[inline]
    fn append_factors(&self, n: u64, out: &mut Vec<u32>) {
        self.append_odd_factors(n >> n.trailing_zeros(), out);
    }
}

struct FactoredNode {
    value: SplitNode,
    /// Exponent of 2 factored out of `value.q` (so true `Q = value.q << q_pow2`).
    q_pow2: u64,
    p_factors: Factors,
    q_factors: Factors,
}

fn compress(mut factors: Vec<u32>) -> Factors {
    if factors.is_empty() {
        return Vec::new();
    }
    factors.sort_unstable();
    let mut out = Vec::with_capacity(factors.len().min(4096));
    let mut i = 0;
    while i < factors.len() {
        let prime = factors[i];
        let mut end = i + 1;
        while end < factors.len() && factors[end] == prime {
            end += 1;
        }
        out.push((prime, (end - i) as u32));
        i = end;
    }
    out
}

fn leaf(a: u64, b: u64, sieve: &Sieve) -> FactoredNode {
    let mut value = leaf_block(a, b);
    // Strip trailing zero bits from Q; P is always odd so they never cancel.
    let q_pow2 = value.q.trailing_zeros().unwrap_or(0);
    if q_pow2 > 0 {
        value.q >>= q_pow2;
    }

    let len = (b - a) as usize;
    let mut p_raw = Vec::with_capacity(len * 4);
    let mut q_raw = Vec::with_capacity(len * 2);
    let mut q_terms = 0u32;
    for n in a..b {
        if n == 0 {
            continue;
        }
        sieve.append_odd_factors(6 * n - 5, &mut p_raw);
        sieve.append_odd_factors(2 * n - 1, &mut p_raw);
        sieve.append_odd_factors(6 * n - 1, &mut p_raw);

        sieve.append_factors(n, &mut q_raw);
        q_terms += 1;
    }
    let mut q_factors = compress(q_raw);
    for (_, exponent) in &mut q_factors {
        *exponent *= 3;
    }
    let factor_bound = sieve.factor_bound;
    let c_factors: Factors = C_FACTORS
        .iter()
        .filter(|&&(prime, _)| prime <= factor_bound)
        .map(|&(prime, exponent)| (prime, exponent * q_terms))
        .collect();
    let q_factors = add_factors(&q_factors, &c_factors);
    FactoredNode {
        value,
        q_pow2,
        p_factors: compress(p_raw),
        q_factors,
    }
}

fn intersect_and_subtract(left: Factors, right: Factors) -> (Factors, Factors, Factors) {
    let mut left_reduced = Vec::with_capacity(left.len());
    let mut right_reduced = Vec::with_capacity(right.len());
    let mut common = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match left[i].0.cmp(&right[j].0) {
            std::cmp::Ordering::Less => {
                left_reduced.push(left[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                right_reduced.push(right[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                let (prime, left_exp) = left[i];
                let right_exp = right[j].1;
                let shared = left_exp.min(right_exp);
                if left_exp > shared {
                    left_reduced.push((prime, left_exp - shared));
                }
                if right_exp > shared {
                    right_reduced.push((prime, right_exp - shared));
                }
                if shared > 0 {
                    common.push((prime, shared));
                }
                i += 1;
                j += 1;
            }
        }
    }
    left_reduced.extend_from_slice(&left[i..]);
    right_reduced.extend_from_slice(&right[j..]);
    (left_reduced, right_reduced, common)
}

fn add_factors(left: &Factors, right: &Factors) -> Factors {
    let mut out = Vec::with_capacity(left.len() + right.len());
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match left[i].0.cmp(&right[j].0) {
            std::cmp::Ordering::Less => {
                out.push(left[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(right[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push((left[i].0, left[i].1 + right[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&left[i..]);
    out.extend_from_slice(&right[j..]);
    out
}

fn balanced_product(mut factors: Vec<Natural>) -> Natural {
    if factors.is_empty() {
        return Natural::from(1u32);
    }
    while factors.len() > 1 {
        if factors.len() <= 128 {
            let mut next = Vec::with_capacity((factors.len() + 1) / 2);
            let mut iter = factors.into_iter();
            while let Some(a) = iter.next() {
                if let Some(b) = iter.next() {
                    next.push(a * b);
                } else {
                    next.push(a);
                }
            }
            factors = next;
        } else {
            factors = factors
                .par_chunks(2)
                .map(|pair| {
                    if pair.len() == 2 {
                        mul_nat(&pair[0], &pair[1])
                    } else {
                        pair[0].clone()
                    }
                })
                .collect();
        }
    }
    factors.pop().unwrap()
}

fn common_product(common: Factors) -> Natural {
    if common.is_empty() {
        return Natural::from(1u32);
    }
    let mut factors = Vec::with_capacity(common.len().min(4096));
    let mut acc: u64 = 1;
    for (prime, exponent) in common {
        let p = prime as u64;
        if exponent == 1 {
            if let Some(next) = acc.checked_mul(p) {
                acc = next;
                continue;
            }
            factors.push(Natural::from(acc));
            acc = p;
        } else if let Some(pow) = p.checked_pow(exponent) {
            if let Some(next) = acc.checked_mul(pow) {
                acc = next;
                continue;
            }
            factors.push(Natural::from(acc));
            acc = pow;
        } else {
            if acc > 1 {
                factors.push(Natural::from(acc));
                acc = 1;
            }
            factors.push(Natural::from(prime).pow(exponent as u64));
        }
    }
    if acc > 1 {
        factors.push(Natural::from(acc));
    }
    balanced_product(factors)
}

fn gcd_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("PI_GCD_TRACE").is_some())
}

fn combine(
    left: FactoredNode,
    right: FactoredNode,
    need_p: bool,
    need_q_factors: bool,
    parallel: bool,
) -> FactoredNode {
    let FactoredNode {
        value: left_value,
        q_pow2: left_q_pow2,
        p_factors: left_p_factors,
        q_factors: left_q_factors,
    } = left;
    let FactoredNode {
        value: right_value,
        q_pow2: right_q_pow2,
        p_factors: right_p_factors,
        q_factors: right_q_factors,
    } = right;

    let (p_factors, q_factors, common) = intersect_and_subtract(left_p_factors, right_q_factors);

    let mut left_p = left_value.p;
    let mut right_q = right_value.q;
    if !common.is_empty() {
        let common = common_product(common);
        if parallel {
            rayon::join(
                || div_exact_nat_assign(&mut left_p, &common),
                || div_exact_nat_assign(&mut right_q, &common),
            );
        } else {
            div_exact_nat_assign(&mut left_p, &common);
            div_exact_nat_assign(&mut right_q, &common);
        }
        drop(common);
    }

    let out_p_factors = if need_p {
        add_factors(&p_factors, &right_p_factors)
    } else {
        drop(p_factors);
        drop(right_p_factors);
        Vec::new()
    };
    let out_q_factors = if need_q_factors {
        add_factors(&left_q_factors, &q_factors)
    } else {
        drop(left_q_factors);
        drop(q_factors);
        Vec::new()
    };
    let left_q = left_value.q;
    let left_t = left_value.t;
    let right_p = right_value.p;
    let right_t = right_value.t;
    let q_pow2 = left_q_pow2 + right_q_pow2;

    // Group products by shared operand and drop each operand right after its
    // last use, matching `combine_par_owned`.
    let (p, q, mut tq, pt) = if parallel {
        if need_p {
            let ((p, pt), (q, tq)) = rayon::join(
                || {
                    let lp_ref = &left_p;
                    let (p, pt) = rayon::join(
                        || {
                            let v = mul_nat(lp_ref, &right_p);
                            drop(right_p);
                            v
                        },
                        || {
                            let v = mul_nat_int(lp_ref, &right_t);
                            drop(right_t);
                            v
                        },
                    );
                    drop(left_p);
                    (p, pt)
                },
                || {
                    let rq_ref = &right_q;
                    let (q, tq) = rayon::join(
                        || {
                            let v = mul_nat(&left_q, rq_ref);
                            drop(left_q);
                            v
                        },
                        || {
                            let v = mul_int_nat(&left_t, rq_ref);
                            drop(left_t);
                            v
                        },
                    );
                    drop(right_q);
                    (q, tq)
                },
            );
            (p, q, tq, pt)
        } else {
            drop(right_p);
            let ((q, tq), pt) = rayon::join(
                || {
                    let rq_ref = &right_q;
                    let (q, tq) = rayon::join(
                        || {
                            let v = mul_nat(&left_q, rq_ref);
                            drop(left_q);
                            v
                        },
                        || {
                            let v = mul_int_nat(&left_t, rq_ref);
                            drop(left_t);
                            v
                        },
                    );
                    drop(right_q);
                    (q, tq)
                },
                || mul_nat_owned_int(left_p, &right_t),
            );
            (Natural::from(1u32), q, tq, pt)
        }
    } else {
        let p = if need_p {
            let v = mul_nat(&left_p, &right_p);
            drop(right_p);
            v
        } else {
            drop(right_p);
            Natural::from(1u32)
        };
        let q = mul_nat(&left_q, &right_q);
        drop(left_q);
        let tq = mul_int_owned_nat(left_t, &right_q);
        drop(right_q);
        let pt = mul_nat_owned_int(left_p, &right_t);
        (p, q, tq, pt)
    };
    if right_q_pow2 > 0 {
        tq <<= right_q_pow2;
    }
    tq += pt;

    FactoredNode {
        value: SplitNode { p, q, t: tq },
        q_pow2,
        p_factors: out_p_factors,
        q_factors: out_q_factors,
    }
}

fn split(a: u64, b: u64, need_p: bool, sieve: &Sieve) -> FactoredNode {
    if b - a <= LEAF_BLOCK {
        return leaf(a, b, sieve);
    }
    let mid = a + (b - a) / 2;
    let (left, right) = if b - a <= 2048 {
        (split(a, mid, true, sieve), split(mid, b, need_p, sieve))
    } else {
        rayon::join(
            || split(a, mid, true, sieve),
            || split(mid, b, need_p, sieve),
        )
    };
    combine(left, right, need_p, true, b - a > PARALLEL_COMBINE_TERMS)
}

fn merge_subtrees(
    mut nodes: Vec<(FactoredNode, bool, u64)>,
    need_p_root: bool,
    is_root: bool,
) -> FactoredNode {
    if nodes.len() == 1 {
        return nodes.pop().unwrap().0;
    }
    let mid = nodes.len() / 2;
    let right_nodes = nodes.split_off(mid);
    let left_terms: u64 = nodes.iter().map(|&(_, _, len)| len).sum();
    let right_terms: u64 = right_nodes.iter().map(|&(_, _, len)| len).sum();
    let (left, right) = rayon::join(
        || merge_subtrees(nodes, true, false),
        || merge_subtrees(right_nodes, need_p_root, false),
    );
    let total_terms = left_terms + right_terms;
    if total_terms > 400_000 {
        crate::search::trim_allocator();
    }
    let t_combine = std::time::Instant::now();
    let out = combine(
        left,
        right,
        need_p_root,
        !is_root,
        total_terms > PARALLEL_COMBINE_TERMS,
    );
    if gcd_trace() && total_terms > 500_000 {
        eprintln!(
            "[gcd merge] terms={} combine={:.2}s total={:.2}s",
            total_terms,
            t_combine.elapsed().as_secs_f64(),
            std::time::Instant::now().duration_since(t_combine).as_secs_f64()
        );
    }
    out
}

/// Builds a Chudnovsky tree while cancelling cross factors using prime lists
/// and keeping powers of 2 factored out of `Q`.
///
/// Returns `(node, q_pow2)` where the true `Q` equals `node.q << q_pow2`.
pub fn binary_split_range_no_p_pow2(a: u64, b: u64) -> (SplitNode, u64) {
    let max_value = b.saturating_sub(1).saturating_mul(6) as usize;
    // Primes >= b can never divide Q(n) = n^3 * C for n < b (except 29 in C).
    let max_useful_prime = b.saturating_sub(1).max(29).min(u32::MAX as u64) as u32;
    let factor_bound = std::env::var("PI_SPLIT_GCD_BOUND")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&bound| bound >= 2)
        .unwrap_or(max_useful_prime);
    let t_sieve = std::time::Instant::now();
    let sieve = Sieve::new(max_value, factor_bound);
    if gcd_trace() {
        eprintln!(
            "[gcd] sieve={:.2}s max={} bound={}",
            t_sieve.elapsed().as_secs_f64(),
            max_value,
            factor_bound
        );
    }

    let len = b.saturating_sub(a);
    if len <= 32_768 {
        let node = split(a, b, false, &sieve);
        return (node.value, node.q_pow2);
    }

    // Build 16 independent subtrees so `sieve` can be freed completely before
    // the memory-intensive top-level merges begin.
    let num_chunks = 16u64;
    let mut ranges = Vec::with_capacity(num_chunks as usize);
    for i in 0..num_chunks {
        let start = a + (len * i) / num_chunks;
        let end = a + (len * (i + 1)) / num_chunks;
        if start < end {
            ranges.push((start, end, i + 1 < num_chunks));
        }
    }
    let t_sub = std::time::Instant::now();
    let subtrees: Vec<(FactoredNode, bool, u64)> = ranges
        .into_par_iter()
        .map(|(start, end, need_p)| (split(start, end, need_p, &sieve), need_p, end - start))
        .collect();
    if gcd_trace() {
        eprintln!(
            "[gcd] subtrees={:.2}s rss={:.1}MB peak={:.1}MB",
            t_sub.elapsed().as_secs_f64(),
            crate::search::get_current_rss_mb(),
            crate::search::get_peak_rss_mb()
        );
    }
    drop(sieve);
    crate::search::trim_allocator();

    let t_merge = std::time::Instant::now();
    let res = merge_subtrees(subtrees, false, true);
    if gcd_trace() {
        eprintln!(
            "[gcd] merge={:.2}s rss={:.1}MB peak={:.1}MB",
            t_merge.elapsed().as_secs_f64(),
            crate::search::get_current_rss_mb(),
            crate::search::get_peak_rss_mb()
        );
    }
    crate::search::trim_allocator();
    (res.value, res.q_pow2)
}

// ---------------------------------------------------------------------------
// Native Rug/GMP GCD Binary Split + Division Pipeline
// ---------------------------------------------------------------------------
// Eliminates Malachite's 5x FFT scratch overhead and removes all
// Malachite<->GMP round-trip copies in div_exact/mul/div.

use rug::{Complete, Integer as RugInteger};

pub struct GmpSplitNode {
    pub p: RugInteger,
    pub q: RugInteger,
    pub t: RugInteger,
}

struct GmpFactoredNode {
    value: GmpSplitNode,
    q_pow2: u64,
    p_factors: Factors,
    q_factors: Factors,
}

#[inline]
fn rug_from_u128(v: u128) -> RugInteger {
    let lo = v as u64;
    let hi = (v >> 64) as u64;
    if hi == 0 {
        RugInteger::from(lo)
    } else {
        let mut r = RugInteger::from(hi);
        r <<= 64u32;
        r += lo;
        r
    }
}

fn gmp_leaf_single(a: u64) -> GmpSplitNode {
    use crate::arithmetic::{A, B, C};
    use rug::ops::Pow as _;
    if a == 0 {
        return GmpSplitNode {
            p: RugInteger::from(1u32),
            q: RugInteger::from(1u32),
            t: RugInteger::from(A),
        };
    }
    let au = a as u128;
    let p_num = (6 * au - 5) * (2 * au - 1) * (6 * au - 1);
    let q = au
        .checked_mul(au)
        .and_then(|v| v.checked_mul(au))
        .and_then(|v| v.checked_mul(C as u128))
        .map(rug_from_u128)
        .unwrap_or_else(|| RugInteger::from(a).pow(3u32) * C);
    let p = rug_from_u128(p_num);
    let lin = (A as u128) + (B as u128) * au;
    let mut t = match p_num.checked_mul(lin) {
        Some(t_num) => rug_from_u128(t_num),
        None => &p * rug_from_u128(lin),
    };
    if a % 2 == 1 {
        t = -t;
    }
    GmpSplitNode { p, q, t }
}

/// Fixed-capacity stack big integer for allocation-free leaf folding.
const GMP_SMALL_LIMBS: usize = 24;

#[derive(Clone, Copy)]
struct GmpSmallUInt {
    limbs: [u64; GMP_SMALL_LIMBS],
    len: usize,
}

impl GmpSmallUInt {
    #[inline]
    fn zero() -> Self {
        Self { limbs: [0; GMP_SMALL_LIMBS], len: 0 }
    }
    #[inline]
    fn from_u128(v: u128) -> Self {
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        let mut limbs = [0u64; GMP_SMALL_LIMBS];
        limbs[0] = lo;
        limbs[1] = hi;
        let len = if hi != 0 { 2 } else if lo != 0 { 1 } else { 0 };
        Self { limbs, len }
    }
    #[inline]
    fn add(&self, other: &Self) -> Option<Self> {
        let n = self.len.max(other.len);
        if n >= GMP_SMALL_LIMBS { return None; }
        let mut out = Self::zero();
        let mut carry = 0u128;
        for i in 0..n {
            let a = if i < self.len { self.limbs[i] } else { 0 };
            let b = if i < other.len { other.limbs[i] } else { 0 };
            let s = a as u128 + b as u128 + carry;
            out.limbs[i] = s as u64;
            carry = s >> 64;
        }
        out.len = n;
        if carry != 0 {
            if out.len >= GMP_SMALL_LIMBS { return None; }
            out.limbs[out.len] = carry as u64;
            out.len += 1;
        }
        Some(out)
    }
    #[inline]
    fn sub(&self, other: &Self) -> Option<Self> {
        let mut out = Self::zero();
        let mut borrow = 0u128;
        for i in 0..self.len {
            let a = self.limbs[i] as u128;
            let b = if i < other.len { other.limbs[i] as u128 } else { 0 };
            let rhs = b + borrow;
            if a >= rhs {
                out.limbs[i] = (a - rhs) as u64;
                borrow = 0;
            } else {
                out.limbs[i] = ((1u128 << 64) + a - rhs) as u64;
                borrow = 1;
            }
        }
        if borrow != 0 { return None; }
        let mut len = self.len;
        while len > 0 && out.limbs[len - 1] == 0 { len -= 1; }
        out.len = len;
        Some(out)
    }
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if self.len != other.len { return self.len.cmp(&other.len); }
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            if self.limbs[i] != other.limbs[i] { return self.limbs[i].cmp(&other.limbs[i]); }
        }
        std::cmp::Ordering::Equal
    }
    #[inline]
    fn mul(&self, other: &Self) -> Option<Self> {
        if self.len == 0 || other.len == 0 { return Some(Self::zero()); }
        let need = self.len + other.len;
        if need > GMP_SMALL_LIMBS { return None; }
        let mut out = Self::zero();
        for i in 0..self.len {
            let ai = self.limbs[i] as u128;
            let mut carry = 0u128;
            for j in 0..other.len {
                let s = ai * other.limbs[j] as u128 + out.limbs[i + j] as u128 + carry;
                out.limbs[i + j] = s as u64;
                carry = s >> 64;
            }
            let mut k = i + other.len;
            while carry != 0 {
                if k >= GMP_SMALL_LIMBS { return None; }
                let s = out.limbs[k] as u128 + carry;
                out.limbs[k] = s as u64;
                carry = s >> 64;
                k += 1;
            }
        }
        let mut len = need;
        while len > 0 && out.limbs[len - 1] == 0 { len -= 1; }
        out.len = len;
        Some(out)
    }
    #[inline]
    fn signed_add(&self, self_neg: bool, other: &Self, other_neg: bool) -> Option<(bool, Self)> {
        if self.len == 0 { return Some((other_neg && other.len != 0, *other)); }
        if other.len == 0 { return Some((self_neg, *self)); }
        if self_neg == other_neg {
            let sum = self.add(other)?;
            return Some((self_neg && sum.len != 0, sum));
        }
        match self.cmp(other) {
            std::cmp::Ordering::Greater => Some((self_neg, self.sub(other)?)),
            std::cmp::Ordering::Less => Some((other_neg, other.sub(self)?)),
            std::cmp::Ordering::Equal => Some((false, Self::zero())),
        }
    }
    #[inline]
    fn to_rug(&self) -> RugInteger {
        use rug::integer::Order;
        match self.len {
            0 => RugInteger::from(0u32),
            1 => RugInteger::from(self.limbs[0]),
            n => RugInteger::from_digits(&self.limbs[..n], Order::Lsf),
        }
    }
}

#[inline]
fn gmp_leaf_small_values(a: u64) -> Option<(u128, u128, u128, bool)> {
    use crate::arithmetic::{A, B, C};
    if a == 0 { return Some((1, 1, A as u128, false)); }
    let au = a as u128;
    let p = (6 * au - 5).checked_mul(2 * au - 1)?.checked_mul(6 * au - 1)?;
    let q = au.checked_mul(au)?.checked_mul(au)?.checked_mul(C as u128)?;
    let lin = (A as u128) + (B as u128) * au;
    let t = p.checked_mul(lin)?;
    Some((p, q, t, a % 2 == 1))
}

#[inline]
fn gmp_leaf_small_block(a: u64, b: u64) -> Option<GmpSplitNode> {
    let (p0, q0, t0, neg0) = gmp_leaf_small_values(a)?;
    let mut p = GmpSmallUInt::from_u128(p0);
    let mut q = GmpSmallUInt::from_u128(q0);
    let mut t = GmpSmallUInt::from_u128(t0);
    let mut t_neg = neg0;
    for i in (a + 1)..b {
        let (pi, qi, ti, negi) = gmp_leaf_small_values(i)?;
        let pi = GmpSmallUInt::from_u128(pi);
        let qi = GmpSmallUInt::from_u128(qi);
        let ti = GmpSmallUInt::from_u128(ti);
        let tq = t.mul(&qi)?;
        let pt = p.mul(&ti)?;
        let (ns, nt) = tq.signed_add(t_neg, &pt, negi)?;
        t = nt;
        t_neg = ns && t.len != 0;
        p = p.mul(&pi)?;
        q = q.mul(&qi)?;
    }
    let mut t_rug = t.to_rug();
    if t_neg && t.len != 0 {
        t_rug = -t_rug;
    }
    Some(GmpSplitNode {
        p: p.to_rug(),
        q: q.to_rug(),
        t: t_rug,
    })
}

fn gmp_leaf_block_balanced(a: u64, b: u64) -> GmpSplitNode {
    let len = b - a;
    if len == 0 {
        return GmpSplitNode {
            p: RugInteger::from(1u32),
            q: RugInteger::from(1u32),
            t: RugInteger::from(0u32),
        };
    }
    if len <= 8 {
        if let Some(node) = gmp_leaf_small_block(a, b) {
            return node;
        }
        let mut acc = gmp_leaf_single(a);
        for i in (a + 1)..b {
            let term = gmp_leaf_single(i);
            let mut tq = acc.t;
            tq *= &term.q;
            let mut pt = term.t;
            pt *= &acc.p;
            tq += pt;
            acc.t = tq;
            acc.p *= term.p;
            acc.q *= term.q;
        }
        return acc;
    }
    let mid = a + len / 2;
    let left = gmp_leaf_block_balanced(a, mid);
    let right = gmp_leaf_block_balanced(mid, b);
    let GmpSplitNode { p: lp, q: lq, t: lt } = left;
    let GmpSplitNode { p: rp, q: rq, t: rt } = right;
    let mut tq = lt;
    tq *= &rq;
    let mut q = lq;
    q *= &rq;
    drop(rq);
    let mut p = lp.clone();
    p *= &rp;
    drop(rp);
    let mut pt = lp;
    pt *= &rt;
    drop(rt);
    tq += pt;
    GmpSplitNode { p, q, t: tq }
}

fn gmp_leaf(a: u64, b: u64, need_p: bool, sieve: &Sieve) -> GmpFactoredNode {
    let mut value = gmp_leaf_block_balanced(a, b);
    let q_pow2 = value.q.find_one(0).unwrap_or(0) as u64;
    if q_pow2 > 0 {
        value.q >>= q_pow2 as u32;
    }

    let len = (b - a) as usize;
    let mut p_raw = if need_p { Vec::with_capacity(len * 4) } else { Vec::new() };
    let mut q_raw = Vec::with_capacity(len * 2);
    let mut q_terms = 0u32;
    for n in a..b {
        if n == 0 {
            continue;
        }
        if need_p {
            sieve.append_odd_factors(6 * n - 5, &mut p_raw);
            sieve.append_odd_factors(2 * n - 1, &mut p_raw);
            sieve.append_odd_factors(6 * n - 1, &mut p_raw);
        }
        sieve.append_factors(n, &mut q_raw);
        q_terms += 1;
    }
    let mut q_factors = compress(q_raw);
    for (_, exponent) in &mut q_factors {
        *exponent *= 3;
    }
    let factor_bound = sieve.factor_bound;
    let mut c_buf = [(0u32, 0u32); C_FACTORS.len()];
    let mut c_len = 0usize;
    for &(prime, exponent) in &C_FACTORS {
        if prime <= factor_bound {
            c_buf[c_len] = (prime, exponent * q_terms);
            c_len += 1;
        }
    }
    let q_factors = if c_len > 0 {
        add_factors_slice(&q_factors, &c_buf[..c_len])
    } else {
        q_factors
    };
    GmpFactoredNode {
        value,
        q_pow2,
        p_factors: if need_p { compress(p_raw) } else { Vec::new() },
        q_factors,
    }
}

fn add_factors_slice(left: &[(u32, u32)], right: &[(u32, u32)]) -> Factors {
    let mut out = Vec::with_capacity(left.len() + right.len());
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match left[i].0.cmp(&right[j].0) {
            std::cmp::Ordering::Less => {
                out.push(left[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(right[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push((left[i].0, left[i].1 + right[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&left[i..]);
    out.extend_from_slice(&right[j..]);
    out
}

fn gmp_balanced_product(mut factors: Vec<RugInteger>) -> RugInteger {
    if factors.is_empty() {
        return RugInteger::from(1u32);
    }
    while factors.len() > 1 {
        if factors.len() <= 128 {
            let mut next = Vec::with_capacity((factors.len() + 1) / 2);
            let mut iter = factors.into_iter();
            while let Some(mut a) = iter.next() {
                if let Some(b) = iter.next() {
                    a *= b;
                    next.push(a);
                } else {
                    next.push(a);
                }
            }
            factors = next;
        } else {
            factors = factors
                .par_chunks(2)
                .map(|pair| {
                    if pair.len() == 2 {
                        (&pair[0] * &pair[1]).complete()
                    } else {
                        pair[0].clone()
                    }
                })
                .collect();
        }
    }
    factors.pop().unwrap()
}

fn gmp_common_product(common: Factors) -> RugInteger {
    use rug::ops::Pow as _;
    if common.is_empty() {
        return RugInteger::from(1u32);
    }
    let mut factors = Vec::with_capacity(common.len().min(4096));
    let mut acc: u64 = 1;
    for (prime, exponent) in common {
        let p = prime as u64;
        if exponent == 1 {
            if let Some(next) = acc.checked_mul(p) {
                acc = next;
                continue;
            }
            factors.push(RugInteger::from(acc));
            acc = p;
        } else if let Some(pow) = p.checked_pow(exponent) {
            if let Some(next) = acc.checked_mul(pow) {
                acc = next;
                continue;
            }
            factors.push(RugInteger::from(acc));
            acc = pow;
        } else {
            if acc > 1 {
                factors.push(RugInteger::from(acc));
                acc = 1;
            }
            factors.push(RugInteger::from(prime).pow(exponent));
        }
    }
    if acc > 1 {
        factors.push(RugInteger::from(acc));
    }
    gmp_balanced_product(factors)
}

fn gmp_combine(
    left: GmpFactoredNode,
    right: GmpFactoredNode,
    need_p: bool,
    need_q_factors: bool,
    parallel: bool,
) -> GmpFactoredNode {
    let GmpFactoredNode {
        value: left_value,
        q_pow2: left_q_pow2,
        p_factors: left_p_factors,
        q_factors: left_q_factors,
    } = left;
    let GmpFactoredNode {
        value: right_value,
        q_pow2: right_q_pow2,
        p_factors: right_p_factors,
        q_factors: right_q_factors,
    } = right;

    let t_isect = std::time::Instant::now();
    let (p_factors, q_factors, common) = intersect_and_subtract(left_p_factors, right_q_factors);
    let isect_us = t_isect.elapsed().as_micros();

    let mut left_p = left_value.p;
    let mut right_q = right_value.q;
    let mut cprod_us = 0u128;
    let mut divx_us = 0u128;
    if !common.is_empty() {
        let t_cp = std::time::Instant::now();
        let common = gmp_common_product(common);
        cprod_us = t_cp.elapsed().as_micros();
        let t_dx = std::time::Instant::now();
        if parallel {
            rayon::join(
                || left_p.div_exact_mut(&common),
                || right_q.div_exact_mut(&common),
            );
        } else {
            left_p.div_exact_mut(&common);
            right_q.div_exact_mut(&common);
        }
        divx_us = t_dx.elapsed().as_micros();
        drop(common);
    }
    let t_add = std::time::Instant::now();
    let out_p_factors = if need_p {
        add_factors(&p_factors, &right_p_factors)
    } else {
        drop(p_factors);
        drop(right_p_factors);
        Vec::new()
    };
    let out_q_factors = if need_q_factors {
        add_factors(&left_q_factors, &q_factors)
    } else {
        drop(left_q_factors);
        drop(q_factors);
        Vec::new()
    };
    let add_us = t_add.elapsed().as_micros();
    let left_q = left_value.q;
    let left_t = left_value.t;
    let right_p = right_value.p;
    let right_t = right_value.t;
    let q_pow2 = left_q_pow2 + right_q_pow2;
    let t_mul = std::time::Instant::now();

    // Because GMP's FFT scratch is ~2.5x smaller than Malachite's, we can run
    // the independent products in parallel across cores without spiking peak RSS!
    let (p, q, mut tq, pt) = if parallel {
        if need_p {
            let ((p, pt), (q, tq)) = rayon::join(
                || {
                    let lp_ref = &left_p;
                    let (p, pt) = rayon::join(
                        || {
                            let v = (lp_ref * &right_p).complete();
                            drop(right_p);
                            v
                        },
                        || {
                            let v = (lp_ref * &right_t).complete();
                            drop(right_t);
                            v
                        },
                    );
                    drop(left_p);
                    (p, pt)
                },
                || {
                    let rq_ref = &right_q;
                    let (q, tq) = rayon::join(
                        || {
                            let v = (&left_q * rq_ref).complete();
                            drop(left_q);
                            v
                        },
                        || {
                            let v = (&left_t * rq_ref).complete();
                            drop(left_t);
                            v
                        },
                    );
                    drop(right_q);
                    (q, tq)
                },
            );
            (p, q, tq, pt)
        } else if !need_q_factors {
            // Root merge: cap concurrent large GMP multiplies at 2 so root
            // FFT scratches stay below the subtrees peak.
            drop(right_p);
            let rq_ref = &right_q;
            let (q, tq) = rayon::join(
                || {
                    let v = (&left_q * rq_ref).complete();
                    drop(left_q);
                    v
                },
                || {
                    let v = (&left_t * rq_ref).complete();
                    drop(left_t);
                    v
                },
            );
            drop(right_q);
            let mut pt = left_p;
            pt *= &right_t;
            drop(right_t);
            (RugInteger::from(1u32), q, tq, pt)
        } else {
            drop(right_p);
            let ((q, tq), pt) = rayon::join(
                || {
                    let rq_ref = &right_q;
                    let (q, tq) = rayon::join(
                        || {
                            let v = (&left_q * rq_ref).complete();
                            drop(left_q);
                            v
                        },
                        || {
                            let v = (&left_t * rq_ref).complete();
                            drop(left_t);
                            v
                        },
                    );
                    drop(right_q);
                    (q, tq)
                },
                || {
                    let mut v = left_p;
                    v *= &right_t;
                    drop(right_t);
                    v
                },
            );
            (RugInteger::from(1u32), q, tq, pt)
        }
    } else {
        let p = if need_p {
            let v = (&left_p * &right_p).complete();
            drop(right_p);
            v
        } else {
            drop(right_p);
            RugInteger::from(1u32)
        };
        let q = (&left_q * &right_q).complete();
        drop(left_q);
        let mut tq = left_t;
        tq *= &right_q;
        drop(right_q);
        let mut pt = left_p;
        pt *= &right_t;
        drop(right_t);
        (p, q, tq, pt)
    };
    let mul_us = t_mul.elapsed().as_micros();
    if gcd_trace() && !need_q_factors {
        eprintln!(
            "[root breakdown] isect={:.3}s cprod={:.3}s div_exact={:.3}s add={:.3}s mul={:.3}s",
            isect_us as f64 / 1e6,
            cprod_us as f64 / 1e6,
            divx_us as f64 / 1e6,
            add_us as f64 / 1e6,
            mul_us as f64 / 1e6,
        );
    }
    if right_q_pow2 > 0 {
        tq <<= right_q_pow2 as u32;
    }
    tq += pt;

    GmpFactoredNode {
        value: GmpSplitNode { p, q, t: tq },
        q_pow2,
        p_factors: out_p_factors,
        q_factors: out_q_factors,
    }
}

fn gmp_split(a: u64, b: u64, need_p: bool, sieve: &Sieve) -> GmpFactoredNode {
    if b - a <= LEAF_BLOCK {
        return gmp_leaf(a, b, need_p, sieve);
    }
    let mid = a + (b - a) / 2;
    let (left, right) = if b - a <= 2048 {
        (gmp_split(a, mid, true, sieve), gmp_split(mid, b, need_p, sieve))
    } else {
        rayon::join(
            || gmp_split(a, mid, true, sieve),
            || gmp_split(mid, b, need_p, sieve),
        )
    };
    gmp_combine(left, right, need_p, true, b - a > PARALLEL_COMBINE_TERMS)
}

fn gmp_merge_subtrees(
    mut nodes: Vec<(GmpFactoredNode, bool, u64)>,
    need_p_root: bool,
    is_root: bool,
) -> GmpFactoredNode {
    if nodes.len() == 1 {
        return nodes.pop().unwrap().0;
    }
    let mid = nodes.len() / 2;
    let right_nodes = nodes.split_off(mid);
    let left_terms: u64 = nodes.iter().map(|&(_, _, len)| len).sum();
    let right_terms: u64 = right_nodes.iter().map(|&(_, _, len)| len).sum();
    let (left, right) = rayon::join(
        || gmp_merge_subtrees(nodes, true, false),
        || gmp_merge_subtrees(right_nodes, need_p_root, false),
    );
    let total_terms = left_terms + right_terms;
    let t_combine = std::time::Instant::now();
    let out = gmp_combine(
        left,
        right,
        need_p_root,
        !is_root,
        total_terms > PARALLEL_COMBINE_TERMS,
    );
    if gcd_trace() && total_terms > 500_000 {
        eprintln!(
            "[gmp gcd merge] terms={} combine={:.2}s rss={:.1}MB peak={:.1}MB",
            total_terms,
            t_combine.elapsed().as_secs_f64(),
            crate::search::get_current_rss_mb(),
            crate::search::get_peak_rss_mb()
        );
    }
    out
}

/// Native Rug/GMP Chudnovsky binary split with prime-factor cancellation and
/// odd-Q `q_pow2` tracking. Returns `(node, q_pow2)` where true `Q = node.q << q_pow2`.
#[allow(dead_code)]
pub fn binary_split_range_no_p_pow2_gmp(a: u64, b: u64) -> (GmpSplitNode, u64) {
    binary_split_range_no_p_pow2_gmp_with_hook(a, b, || {})
}

/// Converts an owned Malachite `Natural` to a `rug::Integer` without retaining
/// the Malachite limb buffer.
#[inline]
fn mal_nat_to_rug(n: Natural) -> RugInteger {
    use rug::integer::Order;
    let limbs = n.into_limbs_asc();
    RugInteger::from_digits(&limbs, Order::Lsf)
}

#[inline]
fn mal_int_to_rug(v: malachite::Integer) -> RugInteger {
    use malachite::base::num::arithmetic::traits::{Sign, UnsignedAbs};
    use rug::ops::NegAssign;
    let neg = v.sign() == std::cmp::Ordering::Less;
    let mut r = mal_nat_to_rug(v.unsigned_abs());
    if neg {
        r.neg_assign();
    }
    r
}

fn factored_to_gmp(node: FactoredNode) -> GmpFactoredNode {
    let FactoredNode { value, q_pow2, p_factors, q_factors } = node;
    let SplitNode { p, q, t } = value;
    GmpFactoredNode {
        value: GmpSplitNode {
            p: mal_nat_to_rug(p),
            q: mal_nat_to_rug(q),
            t: mal_int_to_rug(t),
        },
        q_pow2,
        p_factors,
        q_factors,
    }
}

/// Native Rug/GMP Chudnovsky binary split with prime-factor cancellation and
/// odd-Q `q_pow2` tracking. Uses Malachite's faster AVX2 NTT for the small
/// parallel subtrees (low scratch) and switches to GMP's 2.1x-scratch engine
/// for the large merges.
pub fn binary_split_range_no_p_pow2_gmp_with_hook<F: FnOnce()>(
    a: u64,
    b: u64,
    after_subtrees: F,
) -> (GmpSplitNode, u64) {
    let max_value = b.saturating_sub(1).saturating_mul(6) as usize;
    let max_useful_prime = b.saturating_sub(1).max(29).min(u32::MAX as u64) as u32;
    let factor_bound = std::env::var("PI_SPLIT_GCD_BOUND")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&bound| bound >= 2)
        .unwrap_or(max_useful_prime);
    let t_sieve = std::time::Instant::now();
    let sieve = Sieve::new(max_value, factor_bound);
    if gcd_trace() {
        eprintln!(
            "[hybrid gcd] sieve={:.2}s max={} bound={}",
            t_sieve.elapsed().as_secs_f64(),
            max_value,
            factor_bound
        );
    }

    let len = b.saturating_sub(a);
    if len <= 32_768 {
        let node = split(a, b, false, &sieve);
        drop(sieve);
        after_subtrees();
        let g = factored_to_gmp(node);
        return (g.value, g.q_pow2);
    }

    let num_chunks = std::env::var("PI_GCD_CHUNKS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v >= 2)
        .unwrap_or(16);
    let mut ranges = Vec::with_capacity(num_chunks as usize);
    for i in 0..num_chunks {
        let start = a + (len * i) / num_chunks;
        let end = a + (len * (i + 1)) / num_chunks;
        if start < end {
            ranges.push((start, end, i + 1 < num_chunks));
        }
    }
    // Default to native GMP subtrees (zero representation conversion, 2.1x scratch).
    let use_mal_subtrees = std::env::var_os("PI_MAL_SUBTREES").is_some();
    let t_sub = std::time::Instant::now();
    let subtrees: Vec<(GmpFactoredNode, bool, u64)> = if !use_mal_subtrees {
        ranges
            .into_par_iter()
            .map(|(start, end, need_p)| (gmp_split(start, end, need_p, &sieve), need_p, end - start))
            .collect()
    } else {
        ranges
            .into_par_iter()
            .map(|(start, end, need_p)| {
                let n = split(start, end, need_p, &sieve);
                (factored_to_gmp(n), need_p, end - start)
            })
            .collect()
    };
    if gcd_trace() {
        eprintln!(
            "[hybrid gcd] subtrees={:.2}s rss={:.1}MB peak={:.1}MB",
            t_sub.elapsed().as_secs_f64(),
            crate::search::get_current_rss_mb(),
            crate::search::get_peak_rss_mb()
        );
    }
    drop(sieve);
    crate::search::trim_allocator();
    after_subtrees();

    let t_merge = std::time::Instant::now();
    let res = gmp_merge_subtrees(subtrees, false, true);
    if gcd_trace() {
        eprintln!(
            "[hybrid gcd] merge={:.2}s rss={:.1}MB peak={:.1}MB",
            t_merge.elapsed().as_secs_f64(),
            crate::search::get_current_rss_mb(),
            crate::search::get_peak_rss_mb()
        );
    }
    crate::search::trim_allocator();
    (res.value, res.q_pow2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_sieve_matches_trial_division() {
        for bound in [2, 3, 5, 29, 100, 10_000] {
            let sieve = Sieve::new(10_000, bound);
            for n in (1u64..=10_000).step_by(2) {
                let mut expected = Vec::new();
                let mut remaining = n;
                let mut p = 3u64;
                while p <= remaining / p && p <= u64::from(bound) {
                    while remaining % p == 0 {
                        expected.push(p as u32);
                        remaining /= p;
                    }
                    p += 2;
                }
                if remaining > 1 && remaining <= u64::from(bound) {
                    expected.push(remaining as u32);
                }
                let mut actual = Vec::new();
                sieve.append_odd_factors(n, &mut actual);
                assert_eq!(actual, expected, "n={n}, bound={bound}");
            }
        }
    }
}
