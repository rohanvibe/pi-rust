use malachite::integer::Integer;
use malachite::natural::Natural;
use malachite::base::num::arithmetic::traits::Pow;
use malachite::base::num::basic::traits::Zero;
use malachite::base::num::logic::traits::SignificantBits;
use malachite::base::num::arithmetic::traits::{Sign, UnsignedAbs};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, OnceLock};

pub const A: i64 = 13591409;
pub const B: i64 = 545140134;
pub const C: u64 = 10939058860032000;
pub const D: u64 = 426880;

/// Peak memory is dominated by the scratch buffer inside malachite's FFT
/// multiplication, and that buffer grows with the size of the product. Large
/// multiplies are therefore throttled by a small global gate:
///
/// * *huge* multiplies (the root `Q` and `T * Qr` products) run alone;
/// * *large* multiplies run one at a time by default to reduce peak RAM;
/// * everything else keeps the full worker parallelism.
///
/// Small multiplies are never gated.
struct MulGateState {
    huge_active: bool,
    huge_waiting: bool,
    large_in_use: usize,
    small_in_use: usize,
}

struct MulGate {
    state: Mutex<MulGateState>,
    cv: Condvar,
    small_limit: usize,
}

static MUL_GATE: OnceLock<MulGate> = OnceLock::new();

fn mul_gate() -> &'static MulGate {
    MUL_GATE.get_or_init(|| {
        let small_limit = std::env::var("PI_MUL_CONCURRENCY")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(3);
        MulGate {
            state: Mutex::new(MulGateState {
                huge_active: false,
                huge_waiting: false,
                large_in_use: 0,
                small_in_use: 0,
            }),
            cv: Condvar::new(),
            small_limit,
        }
    })
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(default)
}

/// Multiplies whose combined operand width is below this are never gated;
/// their FFT scratch is small and parallelism is more valuable than memory.
fn mul_gate_min_bits() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("PI_MUL_LIMIT_BITS", 64_000_000)) // ~19M decimal digits
}

/// A multiply whose operands sum to at least this many bits gets an exclusive
/// slot. The default keeps runs below 1B digits on the normal path; at 1B+
/// digits the root `Q` and `T * Qr` products are several Gbit wide, and the
/// next-largest products are about half that.
fn mul_gate_huge_bits() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("PI_MUL_HUGE_BITS", 7_500_000_000))
}

fn mul_gate_large_slots() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PI_MUL_LARGE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1)
    })
}

/// Multiplies at or above this width are limited to `PI_MUL_LARGE_SLOTS`
/// concurrent slots (default 1) so their FFT scratch buffers do not stack up.
fn mul_gate_large_bits() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("PI_MUL_LARGE_BITS", 90_000_000))
}

enum MulPermit {
    Huge,
    Large,
    Small,
}

impl Drop for MulPermit {
    fn drop(&mut self) {
        let gate = mul_gate();
        let mut state = gate.state.lock().unwrap();
        match self {
            MulPermit::Huge => {
                state.huge_active = false;
            }
            MulPermit::Large => state.large_in_use -= 1,
            MulPermit::Small => state.small_in_use -= 1,
        }
        gate.cv.notify_all();
    }
}

#[inline]
fn maybe_limit(bits_a: u64, bits_b: u64) -> Option<MulPermit> {
    let total = bits_a.saturating_add(bits_b);
    if total < mul_gate_min_bits() {
        return None;
    }
    let gate = mul_gate();
    let mut state = gate.state.lock().unwrap();

    if total >= mul_gate_huge_bits() {
        state.huge_waiting = true;
        while state.huge_active || state.large_in_use > 0 || state.small_in_use > 0 {
            state = gate.cv.wait(state).unwrap();
        }
        state.huge_waiting = false;
        state.huge_active = true;
        if std::env::var_os("PI_MEM_TRACE").is_some() {
            eprintln!(
                "[mem] exclusive multiply: {:.3}G bits total ({:.3}G x {:.3}G)",
                total as f64 / 1e9,
                bits_a as f64 / 1e9,
                bits_b as f64 / 1e9
            );
        }
        Some(MulPermit::Huge)
    } else if total >= mul_gate_large_bits() {
        // Large multiplies have sizeable FFT scratch buffers. One slot lowers
        // peak RSS; set PI_MUL_LARGE_SLOTS=2 to favor runtime instead.
        let large_slots = mul_gate_large_slots();
        while state.huge_active || state.huge_waiting || state.large_in_use >= large_slots {
            state = gate.cv.wait(state).unwrap();
        }
        state.large_in_use += 1;
        Some(MulPermit::Large)
    } else {
        while state.huge_active
            || state.huge_waiting
            || state.large_in_use + state.small_in_use >= gate.small_limit
        {
            state = gate.cv.wait(state).unwrap();
        }
        state.small_in_use += 1;
        Some(MulPermit::Small)
    }
}

/// Compatibility hook kept for existing callers. With prime-factor
/// cancellation enabled and the full worker count, one large-multiply slot
/// with the 90 Mbit threshold is both faster and much lower peak RSS than
/// allowing two concurrent large multiplies.
pub(crate) fn relax_large_slots_for_small(_digits: usize) {}

/// Combined operand width at or above which multiplications are routed to
/// Rug/GMP instead of Malachite. GMP's FFT multiplication uses a much
/// smaller scratch workspace than Malachite's (whole-run peak at 10M
/// digits: ~150MB vs ~360MB), at the cost of slower multiplication
/// (~1.5x measured at 33M-133Mbit operands). The default threshold
/// (7.5Gbit) engages only for the root multiplications of ≈1B+ digit
/// runs, where Malachite's scratch becomes the peak-RAM driver; smaller
/// runs (including 800M) keep the faster Malachite path untouched.
/// Override with `PI_GMP_HUGE_BITS`.
///
/// Below 1B digits, memory is plentiful on target machines, so neither
/// multiplication nor division trades runtime for RAM; at 1B+ the
/// bounded-workspace paths (see `binary_split`) and spill control take
/// over.
fn gmp_huge_bits() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("PI_GMP_HUGE_BITS", 7_500_000_000))
}

fn use_gmp(bits_a: u64, bits_b: u64) -> bool {
    bits_a.saturating_add(bits_b) >= gmp_huge_bits() && bits_a.min(bits_b) >= 4096
}

fn mul_nat_gmp(a: &Natural, b: &Natural) -> Natural {
    use rug::{integer::Order, Complete, Integer as RugInteger};
    let ga = RugInteger::from_digits(&a.to_limbs_asc(), Order::Lsf);
    let gb = RugInteger::from_digits(&b.to_limbs_asc(), Order::Lsf);
    let r = (&ga * &gb).complete();
    Natural::from_owned_limbs_asc(r.to_digits::<u64>(Order::Lsf))
}

fn apply_sign(mag: Natural, negative: bool) -> Integer {
    let r = Integer::from(mag);
    if negative {
        -r
    } else {
        r
    }
}

fn mul_int_nat_gmp(a: &Integer, b: &Natural) -> Integer {
    let mag = mul_nat_gmp(a.unsigned_abs_ref(), b);
    apply_sign(mag, a.sign() == std::cmp::Ordering::Less)
}

fn mul_nat_int_gmp(a: &Natural, b: &Integer) -> Integer {
    let mag = mul_nat_gmp(a, b.unsigned_abs_ref());
    apply_sign(mag, b.sign() == std::cmp::Ordering::Less)
}

/// Whether a multiplication of these operands would be routed to Rug/GMP
/// (see [`use_gmp`]). Used by the owned division pipeline in `pi.rs`.
pub(crate) fn mul_wants_gmp(a: &Natural, b: &Natural) -> bool {
    use_gmp(a.significant_bits(), b.significant_bits())
}

/// Transfers an owned `Natural`'s limbs into a Rug integer. The limb vector
/// is moved (no copy) and dropped right after GMP copies it, so the only
/// duplication is the unavoidable Malachite->GMP representation change,
/// live only for the duration of the copy.
fn nat_to_rug(n: Natural) -> rug::Integer {
    use rug::{integer::Order, Integer as RugInteger};
    let limbs = n.into_limbs_asc();
    RugInteger::from_digits(&limbs, Order::Lsf)
}

/// Transfers an owned signed `Integer` into a Rug integer (sign applied in
/// place, no magnitude copy).
fn int_to_rug(v: Integer) -> rug::Integer {
    use rug::ops::NegAssign;
    let negative = v.sign() == std::cmp::Ordering::Less;
    let mut r = nat_to_rug(v.unsigned_abs());
    if negative {
        r.neg_assign();
    }
    r
}

/// Copies a Rug integer's magnitude limbs into an owned `Natural` (the
/// intermediate limb vector is moved into the `Natural`, not copied again).
fn rug_mag_to_natural(r: &rug::Integer) -> Natural {
    use rug::integer::Order;
    Natural::from_owned_limbs_asc(r.to_digits::<u64>(Order::Lsf))
}

fn rug_to_int(r: &rug::Integer) -> Integer {
    apply_sign(rug_mag_to_natural(r), r.is_negative())
}

/// Owned huge combine evaluated entirely in Rug/GMP.
///
/// Huge-size operands: comparable to the 1B-digit root products, where
/// the reference-based products in
/// [`mul_nat_gmp`] are a memory problem: both operands are copied into Rug
/// integers while the Malachite originals stay live, the product is copied
/// back into a limb vector while the Rug copies are still live — roughly
/// 2x operand+product duplication on top of the operands and the other
/// products a combine keeps live. This path instead *consumes* each
/// operand into Rug exactly once (dropping the Malachite limb vector as
/// soon as its copy is made), keeps each product in Rug until the final
/// `T` sum, and frees every operand right after its last product. Peak is
/// therefore ~inputs-not-yet-consumed + products-formed + one GMP FFT
/// scratch, with no representation copies stacked on top.
///
/// Products run sequentially (one FFT scratch at a time), matching the
/// disk-spilled merge path in `binary_split`, which is the only caller
/// class that reaches the GMP size threshold.
fn combine_rug_owned(left: SplitNode, right: SplitNode, need_p: bool) -> SplitNode {
    use rug::Complete;
    let SplitNode { p: lp, q: lq, t: lt } = left;
    let SplitNode { p: rp, q: rq, t: rt } = right;

    // tq = lt * rq (rq_r kept: reused by q)
    let lt_r = int_to_rug(lt);
    let rq_r = nat_to_rug(rq);
    let mut t_r = (&lt_r * &rq_r).complete();
    drop(lt_r);

    // q = lq * rq
    let lq_r = nat_to_rug(lq);
    let q_r = (&lq_r * &rq_r).complete();
    drop(lq_r);
    drop(rq_r);

    // p = lp * rp (only when needed); pt = lp * rt (lp_r kept across both)
    let p_r = if need_p {
        let lp_r = nat_to_rug(lp);
        let rp_r = nat_to_rug(rp);
        let p = (&lp_r * &rp_r).complete();
        drop(rp_r);
        let rt_r = int_to_rug(rt);
        let pt = (&lp_r * &rt_r).complete();
        drop(lp_r);
        drop(rt_r);
        t_r += &pt;
        Some(p)
    } else {
        let lp_r = nat_to_rug(lp);
        let rt_r = int_to_rug(rt);
        let pt = (&lp_r * &rt_r).complete();
        drop(lp_r);
        drop(rt_r);
        t_r += &pt;
        None
    };

    let q = rug_mag_to_natural(&q_r);
    drop(q_r);
    let t = rug_to_int(&t_r);
    drop(t_r);
    let p = match p_r {
        Some(pr) => {
            let p = rug_mag_to_natural(&pr);
            drop(pr);
            p
        }
        None => Natural::from(1u32),
    };
    SplitNode { p, q, t }
}

/// Limbs-native variant of [`combine_rug_owned`] for operands above
/// [`combine_limbs_min_limbs`]: operands are *moved* out of their
/// Malachite limb vectors (zero copies), products are formed by blocked
/// multiplication directly into limb-vector accumulators (zero copies),
/// and `T` is summed magnitude-wise. The only large transients are the
/// product accumulators themselves plus one block product at a time —
/// no operand/product representation copies and no full-size FFT scratch.
fn combine_limbs_owned(left: SplitNode, right: SplitNode, need_p: bool) -> SplitNode {
    let max_bits = [
        left.p.significant_bits(),
        left.q.significant_bits(),
        left.t.significant_bits(),
        right.p.significant_bits(),
        right.q.significant_bits(),
        right.t.significant_bits(),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let block = mul_block_limbs((max_bits / 64) as usize);

    let SplitNode { p: lp, q: lq, t: lt } = left;
    let SplitNode { p: rp, q: rq, t: rt } = right;

    let lt_neg = lt.sign() == std::cmp::Ordering::Less;
    let lt_limbs = lt.unsigned_abs().into_limbs_asc();
    let rq_limbs = rq.into_limbs_asc();
    let tq_mag = mul_limbs_blocked(&lt_limbs, &rq_limbs, block);
    drop(lt_limbs);

    let lq_limbs = lq.into_limbs_asc();
    let q_limbs = mul_limbs_blocked(&lq_limbs, &rq_limbs, block);
    drop(lq_limbs);
    drop(rq_limbs);

    let lp_limbs = lp.into_limbs_asc();
    let p_limbs = if need_p {
        let rp_limbs = rp.into_limbs_asc();
        let p = mul_limbs_blocked(&lp_limbs, &rp_limbs, block);
        drop(rp_limbs);
        p
    } else {
        Vec::new()
    };
    let rt_neg = rt.sign() == std::cmp::Ordering::Less;
    let rt_limbs = rt.unsigned_abs().into_limbs_asc();
    let pt_mag = mul_limbs_blocked(&lp_limbs, &rt_limbs, block);
    drop(lp_limbs);
    drop(rt_limbs);

    let (t_neg, t_mag) = signed_add((lt_neg, tq_mag), (rt_neg, pt_mag));
    let t = apply_sign(Natural::from_owned_limbs_asc(t_mag), t_neg);
    let p = if need_p {
        Natural::from_owned_limbs_asc(p_limbs)
    } else {
        Natural::from(1u32)
    };
    SplitNode {
        p,
        q: Natural::from_owned_limbs_asc(q_limbs),
        t,
    }
}

/// Whether the larger operand exceeds the limbs-native combine threshold.
fn combine_wants_limbs(left: &SplitNode, right: &SplitNode) -> bool {
    let max_bits = [
        left.p.significant_bits(),
        left.q.significant_bits(),
        left.t.significant_bits(),
        right.p.significant_bits(),
        right.q.significant_bits(),
        right.t.significant_bits(),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    (max_bits / 64) as usize > combine_limbs_min_limbs()
}

fn combine_wants_rug(left: &SplitNode, right: &SplitNode, need_p: bool) -> bool {
    use_gmp(left.t.significant_bits(), right.q.significant_bits())
        || use_gmp(left.q.significant_bits(), right.q.significant_bits())
        || use_gmp(left.p.significant_bits(), right.t.significant_bits())
        || (need_p && use_gmp(left.p.significant_bits(), right.p.significant_bits()))
}

/// Environment-tunable thresholds for the bounded-workspace paths below.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

/// Above this many limbs of operand, `combine_owned` uses the limbs-native
/// blocked combine instead of the Rug combine. Default 64M limbs = 512 MB
/// operands — below 1B digits the normal paths stay under this; at 1B+
/// digits the root operands are ~70M limbs / 560 MB, where GMP's FFT
/// scratch (~2x the product) must be capped.
fn combine_limbs_min_limbs() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| env_usize("PI_COMBINE_LIMBS_MIN_LIMBS", 64_000_000))
}

/// Above this many limbs of denominator, division uses the reciprocal
/// Newton algorithm (products via blocked multiplication) instead of
/// GMP's `mpz_div`, whose workspace grows to ~3x the denominator size
/// (~3.5 GB at 1B digits on top of live operands). Default 128M limbs =
/// 1 GB denominator; below 1B digits the normal path stays under it.
fn div_recip_min_limbs() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| env_usize("PI_DIV_RECIP_MIN_LIMBS", 128_000_000))
}

/// Block size (in limbs) for blocked multiplication, adapted to the
/// operand size: about a quarter of the larger operand, clamped to
/// [1M, 16M] limbs ([8 MB, 128 MB] per block operand). Override with
/// `PI_MUL_BLOCK_LIMBS`.
fn mul_block_limbs(max_len: usize) -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    let fixed = *V.get_or_init(|| {
        std::env::var("PI_MUL_BLOCK_LIMBS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or(0)
    });
    if fixed > 0 {
        fixed
    } else {
        (max_len / 4).clamp(1 << 20, 1 << 24)
    }
}

fn trim_limbs(mut v: Vec<u64>) -> Vec<u64> {
    while v.last() == Some(&0) {
        v.pop();
    }
    v
}

fn cmp_mag(a: &[u64], b: &[u64]) -> std::cmp::Ordering {
    let (a, b) = (trim_len(a), trim_len(b));
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    std::cmp::Ordering::Equal
}

fn trim_len(v: &[u64]) -> &[u64] {
    let mut n = v.len();
    while n > 0 && v[n - 1] == 0 {
        n -= 1;
    }
    &v[..n]
}

/// `a + b` on magnitudes (ascending limbs, may be untrimmed).
fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry: u128 = 0;
    for i in 0..n {
        let s = (*a.get(i).unwrap_or(&0)) as u128
            + (*b.get(i).unwrap_or(&0)) as u128
            + carry;
        out.push(s as u64);
        carry = s >> 64;
    }
    if carry > 0 {
        out.push(carry as u64);
    }
    trim_limbs(out)
}

/// `a - b` on magnitudes; requires `a >= b`.
fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    debug_assert!(cmp_mag(a, b) != std::cmp::Ordering::Less);
    let mut out = Vec::with_capacity(a.len());
    let mut borrow: i128 = 0;
    for i in 0..a.len() {
        let d = a[i] as i128 - (*b.get(i).unwrap_or(&0)) as i128 - borrow;
        if d < 0 {
            out.push((d + (1i128 << 64)) as u64);
            borrow = 1;
        } else {
            out.push(d as u64);
            borrow = 0;
        }
    }
    trim_limbs(out)
}

/// Signed `(negative, magnitude)` addition.
fn signed_add(
    (s1, m1): (bool, Vec<u64>),
    (s2, m2): (bool, Vec<u64>),
) -> (bool, Vec<u64>) {
    if s1 == s2 {
        let m = add_mag(&m1, &m2);
        let neg = s1 && !m.is_empty();
        (neg, m)
    } else {
        match cmp_mag(&m1, &m2) {
            std::cmp::Ordering::Greater => (s1, sub_mag(&m1, &m2)),
            std::cmp::Ordering::Less => (s2, sub_mag(&m2, &m1)),
            std::cmp::Ordering::Equal => (false, Vec::new()),
        }
    }
}

/// `a - b` as a signed magnitude pair.
fn signed_sub_mag(a: &[u64], b: &[u64]) -> (bool, Vec<u64>) {
    match cmp_mag(a, b) {
        std::cmp::Ordering::Less => (true, sub_mag(b, a)),
        _ => (false, sub_mag(a, b)),
    }
}

#[cfg(test)]
fn shr_limbs(a: &[u64], shift: usize) -> Vec<u64> {
    if a.is_empty() {
        return Vec::new();
    }
    let word_shift = shift / 64;
    let bit_shift = shift % 64;
    if word_shift >= a.len() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(a.len() - word_shift);
    for i in word_shift..a.len() {
        let mut v = a[i] >> bit_shift;
        if bit_shift > 0 && i + 1 < a.len() {
            v |= a[i + 1] << (64 - bit_shift);
        }
        out.push(v);
    }
    trim_limbs(out)
}

/// Owned variant of [`shr_limbs`]: shifts a limb vector in place without
/// allocating a second full-size buffer.
fn shr_limbs_owned(mut a: Vec<u64>, shift: usize) -> Vec<u64> {
    if a.is_empty() {
        return a;
    }
    let word_shift = shift / 64;
    let bit_shift = shift % 64;
    if word_shift >= a.len() {
        return Vec::new();
    }
    let len = a.len();
    if word_shift > 0 {
        a.drain(..word_shift);
    }
    if bit_shift > 0 {
        let n = a.len();
        for i in 0..n {
            let next = if i + 1 < n { a[i + 1] } else { 0 };
            a[i] = (a[i] >> bit_shift) | (next << (64 - bit_shift));
        }
    }
    let _ = len;
    trim_limbs(a)
}

/// Multiplies two limb blocks with GMP and adds the product directly into
/// `acc` at offset `off` (relative to absolute limb `lo`). The product limb
/// vector from GMP is read in place, avoiding a block-sized copy.
fn rug_mul_add_window(
    acc: &mut [u64],
    lo: usize,
    off: usize,
    a: &[u64],
    b: &[u64],
) {
    use rug::{integer::Order, Complete, Integer as RugInteger};
    if trim_len(a).is_empty() || trim_len(b).is_empty() {
        return;
    }
    let ga = RugInteger::from_digits(a, Order::Lsf);
    let gb = RugInteger::from_digits(b, Order::Lsf);
    let p = (&ga * &gb).complete();
    add_into_window(acc, lo, off, p.as_limbs());
}

/// Adds `add` into `acc` at limb offset `off` (acc holds limbs starting at
/// absolute limb `lo`); carries out of the window are dropped.
fn add_into_window(acc: &mut [u64], lo: usize, off: usize, add: &[u64]) {
    let mut carry: u128 = 0;
    for (i, &limb) in add.iter().enumerate() {
        let pos = off + i;
        if pos < lo {
            // Carry into the window from below-lo limbs is bounded and
            // absorbed by callers' guard bits; drop it here.
            continue;
        }
        if pos - lo >= acc.len() {
            break;
        }
        let s = acc[pos - lo] as u128 + limb as u128 + carry;
        acc[pos - lo] = s as u64;
        carry = s >> 64;
    }
    // Propagate a dangling carry (and any chain) inside the window.
    let mut pos = off + add.len();
    while carry > 0 && pos >= lo && pos - lo < acc.len() {
        let s = acc[pos - lo] as u128 + carry;
        acc[pos - lo] = s as u64;
        carry = s >> 64;
        pos += 1;
    }
}

/// Limbs `[lo, hi)` of the exact product `a * b`, computed block-wise so
/// at most one block-pair product (and its GMP FFT scratch, bounded by
/// the block size) is live at a time. Bits below `lo` are discarded:
/// their total contribution is < 2^(64*lo) * (number of discarded block
/// pairs), i.e. an error of a few ulps at limb `lo` — callers keep guard
/// limbs below the bits they consume and absorb the rest in correction
/// steps. For `lo == 0` the result is exact.
fn mul_limbs_window(a: &[u64], b: &[u64], lo: usize, hi: usize, block: usize) -> Vec<u64> {
    if lo >= hi || trim_len(a).is_empty() || trim_len(b).is_empty() {
        return Vec::new();
    }
    let a = trim_len(a);
    let b = trim_len(b);
    let mut acc = vec![0u64; hi - lo];
    for (ia, ab) in a.chunks(block).enumerate() {
        for (ib, bb) in b.chunks(block).enumerate() {
            let off = (ia + ib) * block;
            let prod_len = trim_len(ab).len() + trim_len(bb).len();
            if off + prod_len <= lo || off >= hi {
                continue;
            }
            rug_mul_add_window(&mut acc, lo, off, ab, bb);
        }
    }
    trim_limbs(acc)
}

/// Full product `a * b` via blocked multiplication (see
/// [`mul_limbs_window`]), returned as trimmed ascending limbs.
fn mul_limbs_blocked(a: &[u64], b: &[u64], block: usize) -> Vec<u64> {
    let hi = trim_len(a).len() + trim_len(b).len() + 1;
    mul_limbs_window(a, b, 0, hi, block)
}

fn trailing_zero_bits(v: &[u64]) -> usize {
    for (i, &limb) in v.iter().enumerate() {
        if limb != 0 {
            return i * 64 + limb.trailing_zeros() as usize;
        }
    }
    0
}

fn bit_len(v: &[u64]) -> usize {
    match trim_len(v).last() {
        None => 0,
        Some(&top) => (trim_len(v).len() - 1) * 64 + (64 - top.leading_zeros() as usize),
    }
}

fn shl_limbs(a: &[u64], shift: usize) -> Vec<u64> {
    if a.is_empty() {
        return Vec::new();
    }
    let word_shift = shift / 64;
    let bit_shift = shift % 64;
    let mut out = vec![0u64; word_shift];
    let mut carry: u64 = 0;
    for &limb in a {
        out.push((limb << bit_shift) | carry);
        carry = if bit_shift > 0 { limb >> (64 - bit_shift) } else { 0 };
    }
    if carry > 0 {
        out.push(carry);
    }
    trim_limbs(out)
}

/// Scaled reciprocal of an odd denominator by fixed-point Newton
/// iteration: returns `(Y, P, m, s)` where `Y ≈ (2^m / d1) * 2^P`,
/// `d1 = odd << s` is `odd` normalized to `m = 64*len(odd)` bits (top
/// bit set), and `P >= k_bits` is the final precision in bits. (This is
/// deliberately *not* the modular inverse `odd^{-1} mod 2^K`: that
/// differs from the scaled reciprocal `⌊2^K/odd⌋` by a factor < odd.)
/// All products are windowed to the current precision.
fn reciprocal_limbs(odd: &[u64], k_bits: usize, block: usize) -> (Vec<u64>, usize, usize, usize) {
    let odd = trim_len(odd);
    let len = odd.len().max(1);
    let m = len * 64;
    let s = m - bit_len(odd);
    let d1 = if s == 0 {
        odd.to_vec()
    } else {
        shl_limbs(odd, s)
    };
    // Seed at P=64 bits from the top limb: y0 = floor(2^128 / top) / 2^64
    // approximates 1/dhat with relative error < 2^-63 (the ignored lower
    // limbs of d1 contribute < 2^-63 relative). A constant seed (e.g.
    // 1.5) would only carry ~2 accurate bits and Newton accuracy would
    // lag the representation precision by a factor ~40 at every doubling.
    let top = *d1.last().unwrap_or(&1) as u128;
    let y0 = u128::MAX / top;
    let mut y: Vec<u64> = vec![y0 as u64, (y0 >> 64) as u64];
    let mut p_bits = 64usize;
    while p_bits < k_bits {
        // Double precision P -> Q=2P. A must be evaluated at Q-bit
        // precision (A_Q = floor(d1*Y / 2^(m-P)) ~ 2^Q): evaluating the
        // Newton correction only at P bits would cap the result at P
        // bits of accuracy instead of doubling it.
        let q_bits = p_bits * 2;
        let a = if p_bits <= m {
            let shift = m - p_bits;
            let lo_a = (shift / 64).saturating_sub(1);
            let hi_a = lo_a + q_bits / 64 + 3;
            let win = mul_limbs_window(&d1, &y, lo_a, hi_a, block);
            shr_limbs_owned(win, shift - lo_a * 64)
        } else {
            let prod = mul_limbs_blocked(&d1, &y, block);
            shl_limbs(&prod, p_bits - m)
        };
        // term = (2 - dhat*Y) scaled by 2^Q = 2^(Q+1) - A_Q
        let mut ext = vec![0u64; q_bits / 64 + 2];
        ext[q_bits / 64] = 2; // bit Q+1
        let term = sub_mag(&ext, &a);
        // Y_Q = floor(Y * term / 2^P), via a window with a guard limb.
        let lo_y = (p_bits / 64).saturating_sub(1);
        let hi_y = lo_y + q_bits / 64 + 3;
        let win_y = mul_limbs_window(&y, &term, lo_y, hi_y, block);
        y = shr_limbs_owned(win_y, p_bits - lo_y * 64);
        p_bits = q_bits;
    }
    (y, p_bits, m, s)
}

/// Exact `floor(num / den)` on magnitudes via reciprocal Newton division
/// with blocked multiplications. Workspace is bounded by the block size
/// plus a constant number of operand/product-sized limb vectors — unlike
/// GMP's `mpz_div`, whose FFT-division workspace reaches ~3x the
/// denominator at these sizes. Correctness does not depend on the
/// approximation quality: correction rounds drive the remainder into
/// `[0, den)` and the final adjustment loop makes that invariant exact
/// before returning (the loop count is asserted small; with the guard
/// bits used here it is a handful of iterations).
fn div_mag_reciprocal(num: Vec<u64>, den: Vec<u64>) -> Vec<u64> {
    let block = mul_block_limbs(num.len().max(den.len()));
    div_mag_reciprocal_blocked(num, den, block)
}

pub(crate) fn div_mag_reciprocal_blocked(num: Vec<u64>, den: Vec<u64>, block: usize) -> Vec<u64> {
    let num = trim_limbs(num);
    let den = trim_limbs(den);
    assert!(!den.is_empty(), "division by zero");
    if cmp_mag(&num, &den) == std::cmp::Ordering::Less {
        return Vec::new();
    }
    // den = odd * 2^v; n = floor(num / 2^v); quotient = floor(n / odd).
    let v = trailing_zero_bits(&den);
    let odd = if v == 0 { den } else { shr_limbs_owned(den, v) };
    let n = if v == 0 { num } else { shr_limbs_owned(num, v) };
    if cmp_mag(&n, &odd) == std::cmp::Ordering::Less {
        return Vec::new();
    }
    if odd.len() == 1 && odd[0] == 1 {
        return n;
    }
    let q_bits = bit_len(&n) - bit_len(&odd) + 1;
    // Round the reciprocal precision up to whole limbs: `inv` is the
    // inverse mod 2^(64*k_limbs), and the shifts below must use exactly
    // that many bits (using unrounded k_bits would scale q0 by 2^(M-k)).
    let k_bits = (q_bits + 4096).div_ceil(64) * 64;
    let (inv, p_bits, m_bits, s_bits) = reciprocal_limbs(&odd, k_bits, block);
    let total_shift = m_bits + p_bits - s_bits;

    // q0 = floor(n / odd) ~= floor(n * Y / 2^total_shift) via a window
    // starting 8 limbs below the shift point (discarded carry-in error
    // is a few ulps at limb `lo`, far below 1 q0 ulp after the shift).
    let lo = (total_shift / 64).saturating_sub(8);
    let shift = total_shift - lo * 64;
    let hi = lo + (n.len() - odd.len()) + 16;
    let q_window = mul_limbs_window(&n, &inv, lo, hi, block);
    let (mut q_neg, mut q) = (false, shr_limbs_owned(q_window, shift));

    // r = n - q*odd (signed)
    let prod = mul_limbs_blocked(&q, &odd, block);
    let (mut r_neg, mut r) = signed_sub_mag(&n, &prod);
    drop(prod);
    drop(n);

    // Correction rounds: dq ~= r*inv/2^k (signed, tiny), q += dq, r -= dq*odd.
    for _ in 0..4 {
        if !r_neg && cmp_mag(&r, &odd) == std::cmp::Ordering::Less {
            break;
        }
        let r_hi = lo + r.len() + 16;
        let dq_window = mul_limbs_window(&r, &inv, lo, r_hi, block);
        let dq_mag = shr_limbs_owned(dq_window, shift);
        if dq_mag.is_empty() {
            break;
        }
        let dq_neg = r_neg;
        let dq_prod = mul_limbs_blocked(&dq_mag, &odd, block);
        let (nr_neg, nr) = signed_add((r_neg, std::mem::take(&mut r)), (!dq_neg, dq_prod));
        r_neg = nr_neg;
        r = nr;
        let (nq_neg, nq) =
            signed_add((q_neg, std::mem::take(&mut q)), (dq_neg, dq_mag));
        q_neg = nq_neg;
        q = nq;
    }

    // Final exact adjustment: increment/decrement q until 0 <= r < odd.
    // With 4096 guard bits this runs a handful of iterations at most; the
    // invariant q*odd + r == n is maintained throughout, so the result is
    // exact regardless of approximation quality.
    let mut iters = 0usize;
    while r_neg || cmp_mag(&r, &odd) != std::cmp::Ordering::Less {
        if r_neg {
            let (nq_neg, nq) =
                signed_add((q_neg, std::mem::take(&mut q)), (true, vec![1]));
            q_neg = nq_neg;
            q = nq;
            r = add_mag(&r, &odd);
            r_neg = false;
        } else {
            let (nq_neg, nq) =
                signed_add((q_neg, std::mem::take(&mut q)), (false, vec![1]));
            q_neg = nq_neg;
            q = nq;
            r = sub_mag(&r, &odd);
        }
        iters += 1;
        assert!(iters < 1_000_000, "reciprocal division correction did not converge");
    }
    debug_assert!(!q_neg, "quotient of magnitudes must be nonnegative");
    q
}

/// Owned fixed-point pipeline `floor(scaled_sqrt * q / t)` evaluated in
/// Rug/GMP with each operand consumed exactly once (see
/// [`combine_rug_owned`] for why the copies matter at this size).
/// Sequencing keeps the peak at: both factors + product (during the
/// multiply), then product + divisor + quotient (during the divide) —
/// never all Malachite operands plus all Rug copies plus the product at
/// once, which is what killed billion-digit runs in the division stage.
pub(crate) fn mul_div_gmp_owned(scaled_sqrt: Natural, q: Natural, t: Integer) -> Integer {
    // Billion-digit denominators: GMP's division workspace (~3x the
    // denominator) stacked on the numerator+denominator would exceed
    // 8 GB. Use the limbs-native reciprocal division instead (bounded
    // workspace; see `div_mag_reciprocal`).
    if (t.significant_bits() / 64) as usize > div_recip_min_limbs() {
        let scaled_limbs = scaled_sqrt.into_limbs_asc();
        let q_limbs = q.into_limbs_asc();
        let block = mul_block_limbs(scaled_limbs.len().max(q_limbs.len()));
        let num_limbs = mul_limbs_blocked(&scaled_limbs, &q_limbs, block);
        drop(scaled_limbs);
        drop(q_limbs);
        let negative = t.sign() == std::cmp::Ordering::Less;
        let den_limbs = t.unsigned_abs().into_limbs_asc();
        let quot_limbs = div_mag_reciprocal(num_limbs, den_limbs);
        return apply_sign(Natural::from_owned_limbs_asc(quot_limbs), negative);
    }
    use rug::Complete;
    let scaled_r = nat_to_rug(scaled_sqrt);
    let q_r = nat_to_rug(q);
    let num_r = (&scaled_r * &q_r).complete();
    drop(scaled_r);
    drop(q_r);

    let negative = t.sign() == std::cmp::Ordering::Less;
    let t_r = nat_to_rug(t.unsigned_abs());
    let quot_r = (&num_r / &t_r).complete();
    drop(num_r);
    drop(t_r);

    let mag = rug_mag_to_natural(&quot_r);
    drop(quot_r);
    apply_sign(mag, negative)
}

/// `Natural * Natural` with the large-multiply gate applied.
#[inline]
pub(crate) fn mul_nat(a: &Natural, b: &Natural) -> Natural {
    let (ba, bb) = (a.significant_bits(), b.significant_bits());
    if use_gmp(ba, bb) {
        return mul_nat_gmp(a, b);
    }
    let _permit = maybe_limit(ba, bb);
    a * b
}

/// `Integer * Natural` with the large-multiply gate applied.
/// Multiplies magnitudes (via `unsigned_abs_ref`, no operand clone) and
/// re-applies the sign — cheaper and lower-peak than converting the
/// Natural operand into a cloned Integer first.
#[inline]
pub(crate) fn mul_int_nat(a: &Integer, b: &Natural) -> Integer {
    let (ba, bb) = (a.significant_bits(), b.significant_bits());
    if use_gmp(ba, bb) {
        return mul_int_nat_gmp(a, b);
    }
    let _permit = maybe_limit(ba, bb);
    // Direct magnitude product (not `mul_nat`, which would re-acquire the
    // gate permit this call already holds).
    let mag = a.unsigned_abs_ref() * b;
    apply_sign(mag, a.sign() == std::cmp::Ordering::Less)
}

/// `Natural * Integer` with the large-multiply gate applied.
#[inline]
pub(crate) fn mul_nat_int(a: &Natural, b: &Integer) -> Integer {
    let (ba, bb) = (a.significant_bits(), b.significant_bits());
    if use_gmp(ba, bb) {
        return mul_nat_int_gmp(a, b);
    }
    let _permit = maybe_limit(ba, bb);
    let mag = a * b.unsigned_abs_ref();
    apply_sign(mag, b.sign() == std::cmp::Ordering::Less)
}

/// Owned `Integer * &Natural` variant: consumes `a`'s magnitude buffer instead
/// of cloning it when applying the sign.
#[inline]
pub(crate) fn mul_int_owned_nat(a: Integer, b: &Natural) -> Integer {
    let (ba, bb) = (a.significant_bits(), b.significant_bits());
    if use_gmp(ba, bb) {
        return mul_int_nat_gmp(&a, b);
    }
    let _permit = maybe_limit(ba, bb);
    let neg = a.sign() == std::cmp::Ordering::Less;
    let mag = a.unsigned_abs() * b;
    apply_sign(mag, neg)
}

/// Owned `Natural * &Integer` variant.
#[inline]
pub(crate) fn mul_nat_owned_int(a: Natural, b: &Integer) -> Integer {
    let (ba, bb) = (a.significant_bits(), b.significant_bits());
    if use_gmp(ba, bb) {
        return mul_nat_int_gmp(&a, b);
    }
    let _permit = maybe_limit(ba, bb);
    let neg = b.sign() == std::cmp::Ordering::Less;
    let mag = a * b.unsigned_abs_ref();
    apply_sign(mag, neg)
}

/// Exact division `a /= d` (caller guarantees `d | a`).
///
/// For medium/large divisors (>= `PI_DIV_EXACT_GMP_BITS`, default 32 Kbit),
/// dispatches to GMP's `mpz_divexact` (subquadratic exact division), which is
/// faster and uses less scratch memory than Malachite's `div_exact_assign`.
#[inline]
pub(crate) fn div_exact_nat_assign(a: &mut Natural, d: &Natural) {
    static GMP_BITS: OnceLock<u64> = OnceLock::new();
    let threshold = *GMP_BITS.get_or_init(|| env_u64("PI_DIV_EXACT_GMP_BITS", 32_768));
    if d.significant_bits() >= threshold {
        use rug::{integer::Order, Integer as RugInteger};
        let a_limbs = std::mem::take(a).into_limbs_asc();
        let ga = RugInteger::from_digits(&a_limbs, Order::Lsf);
        drop(a_limbs);
        let gd = RugInteger::from_digits(d.as_limbs_asc(), Order::Lsf);
        let q = ga.div_exact(&gd);
        drop(gd);
        *a = Natural::from_owned_limbs_asc(q.to_digits::<u64>(Order::Lsf));
    } else {
        use malachite::base::num::arithmetic::traits::DivExactAssign;
        a.div_exact_assign(d);
    }
}

/// `numerator / denominator` (truncating, denominator nonzero), routed to
/// Rug/GMP at the same huge-size threshold as multiplication: at 1B+
/// digits the division stage's Malachite workspaces are the peak RAM
/// driver, and GMP's are smaller. Below that threshold this is plain
/// Malachite integer division.
///
/// The numerator is consumed: Malachite's by-value division divides in
/// place (the dividend's limb buffer is reused for the remainder), while
/// the by-reference path copies the dividend first — a full-size buffer
/// saved at the peak-RAM moment.
pub(crate) fn div_dispatch(num: Natural, den: &Integer) -> Integer {
    let negative = den.sign() == std::cmp::Ordering::Less;
    let den_mag = den.unsigned_abs_ref();
    if !use_gmp(num.significant_bits(), den.significant_bits()) {
        // Divide by the denominator's magnitude (no numerator clone) and
        // re-apply the sign. The numerator is nonnegative, so the result
        // is negative exactly when the denominator is.
        let mut mag = num;
        mag /= den_mag;
        return apply_sign(mag, negative);
    }
    use rug::{integer::Order, Complete, Integer as RugInteger};
    let gn = RugInteger::from_digits(&num.into_limbs_asc(), Order::Lsf);
    let gd = RugInteger::from_digits(&den_mag.to_limbs_asc(), Order::Lsf);
    let q = (&gn / &gd).complete();
    let mag = Natural::from_owned_limbs_asc(q.to_digits::<u64>(Order::Lsf));
    apply_sign(mag, negative)
}



#[derive(Clone, Debug)]
pub struct SplitNode {
    pub p: Natural,
    pub q: Natural,
    pub t: Integer,
}

/// Computes the Chudnovsky leaf term for index `a`.
///
/// P = (6a - 5)(2a - 1)(6a - 1)
/// Q = a^3 * C
/// T = (-1)^a * P * (A + B*a)
#[inline]
pub fn leaf(a: u64) -> SplitNode {
    if a == 0 {
        return SplitNode {
            p: Natural::from(1u32),
            q: Natural::from(1u32),
            t: Integer::from(A),
        };
    }

    let a_u128 = a as u128;
    // P = (6a - 5)(2a - 1)(6a - 1)
    let p_num = (6 * a_u128 - 5) * (2 * a_u128 - 1) * (6 * a_u128 - 1);

    // Q = a^3 * C. Use checked u128 math on the fast path and fall back to
    // arbitrary precision for very large term indices (hundreds of millions
    // of digits) where a^3 * C would overflow u128.
    let q = a_u128
        .checked_mul(a_u128)
        .and_then(|v| v.checked_mul(a_u128))
        .and_then(|v| v.checked_mul(C as u128))
        .map(Natural::from)
        .unwrap_or_else(|| Natural::from(a).pow(3u64) * Natural::from(C));

    let p = Natural::from(p_num);

    // T = (-1)^a * P * (A + B*a). The product fits in u128 for all terms
    // below roughly 133M output digits; construct the Integer directly and
    // fall back to arbitrary precision only when that checked multiply
    // overflows (avoiding two Integer allocations per leaf in the common case).
    let lin = (A as u128) + (B as u128) * a_u128;
    let mut t = match p_num.checked_mul(lin) {
        Some(t_num) => Integer::from(t_num),
        None => Integer::from(&p) * Integer::from(lin),
    };
    if a % 2 == 1 {
        t = -t;
    }

    SplitNode { p, q, t }
}

/// Sequential combine — consumes both nodes to avoid cloning.
///
/// t = left.t * right.q + left.p * right.t
/// p = left.p * right.p
/// q = left.q * right.q
#[inline]
#[allow(dead_code)]
pub fn combine_owned(left: SplitNode, right: SplitNode) -> SplitNode {
    if combine_wants_rug(&left, &right, true) {
        return if combine_wants_limbs(&left, &right) {
            combine_limbs_owned(left, right, true)
        } else {
            combine_rug_owned(left, right, true)
        };
    }
    let SplitNode {
        p: lp,
        q: lq,
        t: lt,
    } = left;
    let SplitNode {
        p: rp,
        q: rq,
        t: rt,
    } = right;
    // Consume operands as soon as their last use is done (order chosen so
    // every operand is dropped right after its final product): freed
    // blocks are then reusable by the next product's scratch instead of
    // staying live alongside all four products until the end.
    let tq = mul_int_nat(&lt, &rq);
    drop(lt);
    let q = mul_nat(&lq, &rq);
    drop(lq);
    drop(rq);
    let p = mul_nat(&lp, &rp);
    drop(rp);
    let pt = mul_nat_int(&lp, &rt);
    drop(lp);
    drop(rt);
    let mut t = tq;
    t += pt;

    SplitNode { p, q, t }
}

/// Sequential combine — references only.
#[inline]
#[allow(dead_code)]
pub fn combine_seq(left: &SplitNode, right: &SplitNode) -> SplitNode {
    let tq = left.t.clone() * Integer::from(&right.q);
    let pt = Integer::from(&left.p) * &right.t;
    let mut t = tq;
    t += pt;

    let p = left.p.clone() * &right.p;
    let q = left.q.clone() * &right.q;

    SplitNode { p, q, t }
}

/// Parallel combine — references only, used for large subtrees.
#[inline]
pub fn combine_par(left: &SplitNode, right: &SplitNode) -> SplitNode {
    let ((p, q), (tq, pt)) = rayon::join(
        || {
            rayon::join(
                || mul_nat(&left.p, &right.p),
                || mul_nat(&left.q, &right.q),
            )
        },
        || {
            rayon::join(
                || mul_int_nat(&left.t, &right.q),
                || mul_nat_int(&left.p, &right.t),
            )
        },
    );
    let mut t = tq;
    t += pt;
    SplitNode { p, q, t }
}

/// Parallel combine consuming both nodes: each product task owns its
/// exclusive operands and drops them as soon as the product is formed, so a
/// completed multiplication's operands can be reused by the next product's
/// scratch instead of staying live until the whole combine returns.
#[inline]
pub fn combine_par_owned(left: SplitNode, right: SplitNode) -> SplitNode {
    if combine_wants_rug(&left, &right, true) {
        return combine_owned(left, right);
    }
    let SplitNode { p: lp, q: lq, t: lt } = left;
    let SplitNode { p: rp, q: rq, t: rt } = right;
    // Group products by the shared operand they need:
    //   left group:  p = lp*rp,  pt = lp*rt   (share lp)
    //   right group: q = lq*rq,  tq = lt*rq   (share rq)
    // The outer groups own disjoint operands, so each shared operand is
    // released as soon as its group finishes.
    let ((p, pt), (q, tq)) = rayon::join(
        || {
            let lp_ref = &lp;
            let (p, pt) = rayon::join(
                || {
                    let v = mul_nat(lp_ref, &rp);
                    drop(rp);
                    v
                },
                || {
                    let v = mul_nat_int(lp_ref, &rt);
                    drop(rt);
                    v
                },
            );
            drop(lp);
            (p, pt)
        },
        || {
            let rq_ref = &rq;
            let (q, tq) = rayon::join(
                || {
                    let v = mul_nat(&lq, rq_ref);
                    drop(lq);
                    v
                },
                || {
                    let v = mul_int_nat(&lt, rq_ref);
                    drop(lt);
                    v
                },
            );
            drop(rq);
            (q, tq)
        },
    );
    let mut t = tq;
    t += pt;
    SplitNode { p, q, t }
}

/// Final combine when P is not needed (saves one large multiplication).
#[inline]
#[allow(dead_code)]
pub fn combine_final(left: &SplitNode, right: &SplitNode) -> SplitNode {
    let tq = left.t.clone() * Integer::from(&right.q);
    let pt = Integer::from(&left.p) * &right.t;
    let mut t = tq;
    t += pt;
    let q = left.q.clone() * &right.q;

    SplitNode {
        p: Natural::from(1u32), // dummy, not used
        q,
        t,
    }
}

/// Parallel final combine when P is not needed.
#[inline]
#[allow(dead_code)]
pub fn combine_final_par(left: &SplitNode, right: &SplitNode) -> SplitNode {
    let (q, (tq, pt)) = rayon::join(
        || mul_nat(&left.q, &right.q),
        || {
            rayon::join(
                || mul_int_nat(&left.t, &right.q),
                || mul_nat_int(&left.p, &right.t),
            )
        },
    );
    let mut t = tq;
    t += pt;
    SplitNode {
        p: Natural::from(1u32),
        q,
        t,
    }
}



/// Parallel final combine consuming both nodes, with the same
/// drop-as-soon-as-formed ownership as [`combine_par_owned`].
#[inline]
pub fn combine_final_par_owned(left: SplitNode, right: SplitNode) -> SplitNode {
    if combine_wants_rug(&left, &right, false) {
        return combine_final_owned(left, right);
    }
    let SplitNode { p: lp, q: lq, t: lt } = left;
    let SplitNode { p: rp, q: rq, t: rt } = right;
    drop(rp);
    let ((q, tq), pt) = rayon::join(
        || {
            let rq_ref = &rq;
            let (q, tq) = rayon::join(
                || {
                    let v = mul_nat(&lq, rq_ref);
                    drop(lq);
                    v
                },
                || {
                    let v = mul_int_nat(&lt, rq_ref);
                    drop(lt);
                    v
                },
            );
            drop(rq);
            (q, tq)
        },
        || {
            let pt = mul_nat_int(&lp, &rt);
            drop(lp);
            drop(rt);
            pt
        },
    );
    let mut t = tq;
    t += pt;
    SplitNode {
        p: Natural::from(1u32),
        q,
        t,
    }
}

/// Final combine (no P) — consumes both nodes.
#[inline]
pub fn combine_final_owned(left: SplitNode, right: SplitNode) -> SplitNode {
    if combine_wants_rug(&left, &right, false) {
        return if combine_wants_limbs(&left, &right) {
            combine_limbs_owned(left, right, false)
        } else {
            combine_rug_owned(left, right, false)
        };
    }
    let SplitNode { p: lp, q: lq, t: lt } = left;
    let SplitNode { q: rq, t: rt, .. } = right;
    // Same consume-as-you-go ordering as `combine_owned`.
    let tq = mul_int_nat(&lt, &rq);
    drop(lt);
    let q = mul_nat(&lq, &rq);
    drop(lq);
    drop(rq);
    let pt = mul_nat_int(&lp, &rt);
    drop(lp);
    drop(rt);
    let mut t = tq;
    t += pt;
    SplitNode {
        p: Natural::from(1u32),
        q,
        t,
    }
}

/// Fixed-capacity stack big integer used to fold tiny leaf ranges without
/// allocating Malachite heap objects for every term/combine step. Returning
/// `None` on capacity overflow lets callers fall back to the generic path.
const SMALL_LIMBS: usize = 24;

#[derive(Clone, Copy)]
struct SmallUInt {
    limbs: [u64; SMALL_LIMBS],
    len: usize,
}

impl SmallUInt {
    #[inline]
    fn zero() -> Self {
        Self { limbs: [0; SMALL_LIMBS], len: 0 }
    }
    #[inline]
    fn from_u128(v: u128) -> Self {
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        let mut limbs = [0u64; SMALL_LIMBS];
        limbs[0] = lo;
        limbs[1] = hi;
        let len = if hi != 0 { 2 } else if lo != 0 { 1 } else { 0 };
        Self { limbs, len }
    }
    #[inline]
    fn add(&self, other: &Self) -> Option<Self> {
        let n = self.len.max(other.len);
        if n >= SMALL_LIMBS {
            return None;
        }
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
            if out.len >= SMALL_LIMBS {
                return None;
            }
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
        if borrow != 0 {
            return None;
        }
        let mut len = self.len;
        while len > 0 && out.limbs[len - 1] == 0 {
            len -= 1;
        }
        out.len = len;
        Some(out)
    }
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if self.len != other.len {
            return self.len.cmp(&other.len);
        }
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            if self.limbs[i] != other.limbs[i] {
                return self.limbs[i].cmp(&other.limbs[i]);
            }
        }
        std::cmp::Ordering::Equal
    }
    #[inline]
    fn mul(&self, other: &Self) -> Option<Self> {
        if self.len == 0 || other.len == 0 {
            return Some(Self::zero());
        }
        let need = self.len + other.len;
        if need > SMALL_LIMBS {
            return None;
        }
        let mut out = Self::zero();
        for i in 0..self.len {
            let ai = self.limbs[i] as u128;
            let mut carry = 0u128;
            for j in 0..other.len {
                let s = ai * other.limbs[j] as u128
                    + out.limbs[i + j] as u128
                    + carry;
                out.limbs[i + j] = s as u64;
                carry = s >> 64;
            }
            let mut k = i + other.len;
            while carry != 0 {
                if k >= SMALL_LIMBS {
                    return None;
                }
                let s = out.limbs[k] as u128 + carry;
                out.limbs[k] = s as u64;
                carry = s >> 64;
                k += 1;
            }
        }
        let mut len = need;
        while len > 0 && out.limbs[len - 1] == 0 {
            len -= 1;
        }
        out.len = len;
        Some(out)
    }
    #[inline]
    fn signed_add(&self, self_neg: bool, other: &Self, other_neg: bool) -> Option<(bool, Self)> {
        if self.len == 0 {
            return Some((other_neg && other.len != 0, *other));
        }
        if other.len == 0 {
            return Some((self_neg, *self));
        }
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
    fn to_natural(&self) -> Natural {
        match self.len {
            0 => Natural::ZERO,
            1 => Natural::from(self.limbs[0]),
            n => Natural::from_owned_limbs_asc(self.limbs[..n].to_vec()),
        }
    }
}

/// Returns the u128-representable leaf terms (P, Q, |T|, negative) for small
/// indices, or `None` when any value overflows.
#[inline]
fn leaf_small_values(a: u64) -> Option<(u128, u128, u128, bool)> {
    if a == 0 {
        return Some((1, 1, A as u128, false));
    }
    let au = a as u128;
    let p = (6 * au - 5)
        .checked_mul(2 * au - 1)?
        .checked_mul(6 * au - 1)?;
    let q = au
        .checked_mul(au)?
        .checked_mul(au)?
        .checked_mul(C as u128)?;
    let lin = (A as u128) + (B as u128) * au;
    let t = p.checked_mul(lin)?;
    Some((p, q, t, a % 2 == 1))
}

/// Folds a tiny range of leaf terms in stack big integers, returning `None`
/// if any intermediate exceeds the fixed capacity.
#[inline]
fn leaf_small_block(a: u64, b: u64) -> Option<SplitNode> {
    let (p0, q0, t0, neg0) = leaf_small_values(a)?;
    let mut p = SmallUInt::from_u128(p0);
    let mut q = SmallUInt::from_u128(q0);
    let mut t = SmallUInt::from_u128(t0);
    let mut t_neg = neg0;
    for i in (a + 1)..b {
        let (pi, qi, ti, negi) = leaf_small_values(i)?;
        let pi = SmallUInt::from_u128(pi);
        let qi = SmallUInt::from_u128(qi);
        let ti = SmallUInt::from_u128(ti);
        // t = t * q_i + p * t_i; p = p * p_i; q = q * q_i
        let tq = t.mul(&qi)?;
        let pt = p.mul(&ti)?;
        let (ns, nt) = tq.signed_add(t_neg, &pt, negi)?;
        t = nt;
        t_neg = ns && t.len != 0;
        p = p.mul(&pi)?;
        q = q.mul(&qi)?;
    }
    let p_nat = p.to_natural();
    let q_nat = q.to_natural();
    let t_mag = t.to_natural();
    let t_int = if t_neg && t_mag != Natural::ZERO {
        -Integer::from(t_mag)
    } else {
        Integer::from(t_mag)
    };
    Some(SplitNode { p: p_nat, q: q_nat, t: t_int })
}

/// Folds a small range of leaf terms sequentially.
fn leaf_fold(a: u64, b: u64) -> SplitNode {
    let mut acc = leaf(a);
    for i in (a + 1)..b {
        let term = leaf(i);
        // T = T * q_i + P * t_i  (P here is the running product, before update).
        let tq = mul_int_nat(&acc.t, &term.q);
        let pt = mul_nat_int(&acc.p, &term.t);
        let mut t = tq;
        t += pt;
        acc.t = t;
        acc.p *= &term.p;
        acc.q *= &term.q;
    }
    acc
}

/// Computes the Chudnovsky block for indices `[a, b)` as a balanced tree of
/// tiny sequential folds. A running sequential fold multiplies the growing
/// accumulator by each new term (quadratic work in the block); pairwise
/// combination keeps operand sizes balanced and cuts leaf-stage time
/// substantially while producing the exact same P/Q/T values.
#[inline]
pub fn leaf_block(a: u64, b: u64) -> SplitNode {
    if a >= b {
        return SplitNode {
            p: Natural::from(1u32),
            q: Natural::from(1u32),
            t: Integer::from(0),
        };
    }
    if b - a <= 8 {
        if let Some(node) = leaf_small_block(a, b) {
            return node;
        }
        return leaf_fold(a, b);
    }
    let mid = a + (b - a) / 2;
    combine_owned(leaf_block(a, mid), leaf_block(mid, b))
}

/// Serializes a split node (P, Q, T limbs plus T's sign) to `path`
/// atomically (write to a sibling temp file, then rename), for the
/// disk-spill path in `binary_split`. Format per `Natural`: u64 LE limb
/// count followed by that many u64 LE limbs; `T` is preceded by one sign
/// byte (1 = negative).
///
/// Limbs are streamed through a fixed 8 KiB conversion buffer: at
/// billion-digit scale the previous implementation materialised both a
/// limb-vector copy *and* a byte-vector copy of every operand (2 extra
/// copies of a ~500 MB operand, on top of the node itself).
#[allow(dead_code)] // kept for tests/callers that hold a borrow; hot paths use spill_node_owned
pub fn spill_node(node: &SplitNode, path: &Path) -> io::Result<()> {
    let write = |tmp: &Path| -> io::Result<()> {
        let file = std::fs::File::create(tmp)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        write_nat(&mut w, &node.p)?;
        write_nat(&mut w, &node.q)?;
        let neg = node.t.sign() == std::cmp::Ordering::Less;
        w.write_all(&[neg as u8])?;
        write_nat(&mut w, node.t.unsigned_abs_ref())?;
        w.flush()
    };
    write_atomic(path, write)
}

fn write_atomic(path: &Path, write: impl FnOnce(&Path) -> io::Result<()>) -> io::Result<()> {
    let tmp_path: PathBuf = {
        let mut p = path.to_path_buf();
        p.set_extension("tmp");
        p
    };
    write(&tmp_path)?;
    std::fs::rename(&tmp_path, path)
}

/// Owned variant of [`spill_node`]: the node's limb vectors are *moved*
/// into the writer (zero copies) instead of cloned out of it. On a write
/// error the node is handed back intact so callers can fall back to the
/// in-memory path with the left child still resident.
pub fn spill_node_owned(node: SplitNode, path: &Path) -> Result<(), SplitNode> {
    let SplitNode { p, q, t } = node;
    let negative = t.sign() == std::cmp::Ordering::Less;
    let p_limbs = p.into_limbs_asc();
    let q_limbs = q.into_limbs_asc();
    let t_limbs = t.unsigned_abs().into_limbs_asc();
    let write = |tmp: &Path| -> io::Result<()> {
        let file = std::fs::File::create(tmp)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        write_limbs(&mut w, &p_limbs)?;
        write_limbs(&mut w, &q_limbs)?;
        w.write_all(&[negative as u8])?;
        write_limbs(&mut w, &t_limbs)?;
        w.flush()
    };
    match write_atomic(path, write) {
        Ok(()) => Ok(()),
        Err(_) => {
            let mut t = Integer::from(Natural::from_owned_limbs_asc(t_limbs));
            if negative {
                t = -t;
            }
            Err(SplitNode {
                p: Natural::from_owned_limbs_asc(p_limbs),
                q: Natural::from_owned_limbs_asc(q_limbs),
                t,
            })
        }
    }
}

#[allow(dead_code)]
fn write_nat<W: Write>(w: &mut W, n: &Natural) -> io::Result<()> {
    let limbs = n.to_limbs_asc();
    write_limbs(w, &limbs)
}

fn write_limbs<W: Write>(w: &mut W, limbs: &[u64]) -> io::Result<()> {
    w.write_all(&(limbs.len() as u64).to_le_bytes())?;
    let mut buf = [0u8; 8192];
    for chunk in limbs.chunks(1024) {
        for (i, limb) in chunk.iter().enumerate() {
            buf[i * 8..i * 8 + 8].copy_from_slice(&limb.to_le_bytes());
        }
        w.write_all(&buf[..chunk.len() * 8])?;
    }
    Ok(())
}

/// Inverse of [`spill_node`].
pub fn load_node(path: &Path) -> io::Result<SplitNode> {
    let file = std::fs::File::open(path)?;
    let mut r = BufReader::with_capacity(1 << 20, file);
    let p = read_nat(&mut r)?;
    let q = read_nat(&mut r)?;
    let mut sign = [0u8; 1];
    r.read_exact(&mut sign)?;
    let abs = read_nat(&mut r)?;
    let mut t = Integer::from(abs);
    if sign[0] != 0 {
        t = -t;
    }
    Ok(SplitNode { p, q, t })
}

fn read_nat<R: Read>(r: &mut R) -> io::Result<Natural> {
    let mut hdr = [0u8; 8];
    r.read_exact(&mut hdr)?;
    let count = u64::from_le_bytes(hdr) as usize;
    // Stream bytes through a fixed buffer into the limb vector that the
    // result will own — no intermediate full-size byte copy (previously
    // bytes + limbs duplicated every operand on reload).
    let mut limbs = Vec::with_capacity(count);
    let mut buf = [0u8; 8192];
    let mut remaining = count;
    while remaining > 0 {
        let take = remaining.min(1024);
        r.read_exact(&mut buf[..take * 8])?;
        for c in buf[..take * 8].chunks_exact(8) {
            limbs.push(u64::from_le_bytes(c.try_into().unwrap()));
        }
        remaining -= take;
    }
    Ok(Natural::from_owned_limbs_asc(limbs))
}

#[cfg(test)]
mod limbs_tests {
    use super::*;

    fn rand_limbs(n: usize, state: &mut u64) -> Vec<u64> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            v.push(*state);
        }
        trim_limbs(v)
    }

    fn to_nat(limbs: &[u64]) -> Natural {
        Natural::from_owned_limbs_asc(limbs.to_vec())
    }

    #[test]
    fn test_mul_blocked_matches() {
        let mut st = 0x12345678abcdefu64;
        for (na, nb) in [(0, 5), (1, 1), (3, 7), (37, 53), (200, 171), (64, 64)] {
            let a = rand_limbs(na, &mut st);
            let b = rand_limbs(nb, &mut st);
            let expect = &to_nat(&a) * &to_nat(&b);
            for block in [1usize, 3, 7, 64] {
                let got = mul_limbs_blocked(&a, &b, block);
                assert_eq!(to_nat(&got), expect, "mul blocked na={na} nb={nb} block={block}");
            }
        }
    }

    #[test]
    fn test_mul_window_matches() {
        let mut st = 0xdeadbeefcafeu64;
        let a = rand_limbs(120, &mut st);
        let b = rand_limbs(95, &mut st);
        let full = to_nat(&mul_limbs_blocked(&a, &b, 7));
        let full_limbs = full.to_limbs_asc();
        for (lo, hi) in [(0, 215), (0, 10), (5, 60), (100, 130), (200, 216), (50, 51)] {
            let win = mul_limbs_window(&a, &b, lo, hi, 7);
            let win_full = shr_limbs(&full_limbs, lo * 64);
            let expect: Vec<u64> = win_full
                .iter()
                .take(hi - lo)
                .copied()
                .collect();
            if lo == 0 {
                assert_eq!(trim_limbs(win), trim_limbs(expect), "window [{lo},{hi}) exact");
            } else {
                // Bits below `lo` are discarded, so the window may be off
                // by a few ulps at limb `lo` (bounded by the number of
                // discarded block pairs << guard bits used by callers).
                let (_, diff) = signed_sub_mag(&win, &expect);
                assert!(
                    cmp_mag(&diff, &[100_000]) != std::cmp::Ordering::Greater,
                    "window [{lo},{hi}) error too large: {diff:?}"
                );
            }
        }
    }

    #[test]
    fn test_div_reciprocal_matches() {
        let mut st = 0x9e3779b97f4a7c15u64;
        // (num_limbs, den_limbs, den_trailing_zero_bits, den_override)
        let mut cases: Vec<(Vec<u64>, Vec<u64>)> = Vec::new();
        for (nn, nd) in [(10, 3), (50, 50), (51, 50), (200, 137), (137, 200), (300, 299), (1, 1), (5, 1)] {
            cases.push((rand_limbs(nn, &mut st), rand_limbs(nd, &mut st)));
        }
        // even denominators with various trailing zero counts
        for tz in [1usize, 17, 63, 64, 65, 130] {
            let mut d = rand_limbs(80, &mut st);
            // force tz trailing zero bits
            let word = tz / 64;
            for i in 0..d.len().min(word) {
                d[i] = 0;
            }
            if word < d.len() {
                d[word] &= !0u64 << (tz % 64);
                if d[word] == 0 {
                    d[word] = 1u64 << (tz % 64);
                }
            }
            let d = trim_limbs(d);
            if !d.is_empty() {
                cases.push((rand_limbs(150, &mut st), d));
            }
        }
        // denominator a power of two; odd == 1 after factoring
        cases.push((rand_limbs(100, &mut st), {
            let mut d = vec![0u64; 3];
            d.push(1u64 << 5);
            d
        }));
        // exact division: num = den * k
        {
            let d = rand_limbs(60, &mut st);
            let k = rand_limbs(45, &mut st);
            let num = mul_limbs_blocked(&d, &k, 7);
            cases.push((num, d));
        }
        // numerator zero
        cases.push((Vec::new(), rand_limbs(10, &mut st)));

        for (idx, (num, den)) in cases.into_iter().enumerate() {
            if trim_limbs(den.clone()).is_empty() {
                continue;
            }
            let expect = &to_nat(&num) / &to_nat(&den);
            for block in [3usize, 16, 1024] {
                let got = div_mag_reciprocal_blocked(num.clone(), den.clone(), block);
                assert_eq!(
                    to_nat(&got),
                    expect,
                    "div case {idx} block={block} num_limbs={} den_limbs={}",
                    num.len(),
                    den.len()
                );
            }
        }
    }

    #[test]
    fn test_reciprocal_limbs() {
        let mut st = 0xabcdef1234567u64;
        for n in [20usize, 35, 80, 137] {
            let mut d = rand_limbs(n, &mut st);
            d[0] |= 1;
            let d = trim_limbs(d);
            let (y, p, m, s) = reciprocal_limbs(&d, 4096, 3);
            let d1 = shl_limbs(&d, s);
            let prod = mul_limbs_blocked(&d1, &y, 3);
            // prod ≈ 2^(m+p): the top 512 bits must be all ones (from
            // below) or exactly 2^512 (from above) — accuracy > 512 bits.
            let hi = shr_limbs(&prod, m + p - 512);
            let from_below = hi.len() == 8 && hi.iter().all(|&l| l == u64::MAX);
            let from_above = hi.len() == 9 && hi[8] == 1 && hi[..8].iter().all(|&l| l == 0);
            assert!(
                from_below || from_above,
                "reciprocal inaccurate (n={n}): hi512={hi:?}"
            );
        }
    }
}

#[cfg(test)]
mod spill_tests {
    use super::*;

    #[test]
    fn test_spill_roundtrip() {
        let node = leaf_block(0, 300);
        let path = std::env::temp_dir().join(format!(
            "pi_engine_spill_test_{}.bin",
            std::process::id()
        ));
        spill_node(&node, &path).unwrap();
        let back = load_node(&path).unwrap();
        assert_eq!(back.p, node.p);
        assert_eq!(back.q, node.q);
        assert_eq!(back.t, node.t);
        // Owned variant (zero-copy limb move) must round-trip identically.
        spill_node_owned(node.clone(), &path).unwrap_or_else(|_| panic!("owned spill failed"));
        let back = load_node(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(back.p, node.p);
        assert_eq!(back.q, node.q);
        assert_eq!(back.t, node.t);
    }
}
