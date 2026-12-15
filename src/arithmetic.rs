use malachite::integer::Integer;
use malachite::natural::Natural;
use malachite::base::num::arithmetic::traits::Pow;
use malachite::base::num::logic::traits::SignificantBits;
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
/// slot. At 133M output digits the root `Q` and `T * Qr` products are
/// ~1.11G bits; the next-largest products are ~0.55G bits.
fn mul_gate_huge_bits() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("PI_MUL_HUGE_BITS", 1_000_000_000))
}

/// Multiplies at or above this width are limited to two concurrent slots.
fn mul_gate_large_bits() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("PI_MUL_LARGE_BITS", 200_000_000))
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
        let large_slots: usize = std::env::var("PI_MUL_LARGE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1);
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

/// `Natural * Natural` with the large-multiply gate applied.
#[inline]
fn mul_nat(a: &Natural, b: &Natural) -> Natural {
    let _permit = maybe_limit(a.significant_bits(), b.significant_bits());
    a * b
}

/// `Integer * Natural` with the large-multiply gate applied.
#[inline]
fn mul_int_nat(a: &Integer, b: &Natural) -> Integer {
    let _permit = maybe_limit(a.significant_bits(), b.significant_bits());
    a * Integer::from(b)
}

/// `Natural * Integer` with the large-multiply gate applied.
#[inline]
fn mul_nat_int(a: &Natural, b: &Integer) -> Integer {
    let _permit = maybe_limit(a.significant_bits(), b.significant_bits());
    Integer::from(a) * b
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

    let lin = (A as i128) + (B as i128) * (a as i128);
    let mut t = Integer::from(&p) * Integer::from(lin);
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
    let tq = left.t * Integer::from(&right.q);
    let pt = Integer::from(&left.p) * right.t;
    let t = tq + pt;

    let p = left.p * right.p;
    let q = left.q * right.q;

    SplitNode { p, q, t }
}

/// Sequential combine — references only.
#[inline]
#[allow(dead_code)]
pub fn combine_seq(left: &SplitNode, right: &SplitNode) -> SplitNode {
    let tq = left.t.clone() * Integer::from(&right.q);
    let pt = Integer::from(&left.p) * &right.t;
    let t = tq + pt;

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
    let t = tq + pt;
    SplitNode { p, q, t }
}

/// Final combine when P is not needed (saves one large multiplication).
#[inline]
#[allow(dead_code)]
pub fn combine_final(left: &SplitNode, right: &SplitNode) -> SplitNode {
    let tq = left.t.clone() * Integer::from(&right.q);
    let pt = Integer::from(&left.p) * &right.t;
    let t = tq + pt;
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
    let t = tq + pt;
    SplitNode {
        p: Natural::from(1u32),
        q,
        t,
    }
}



/// Final combine (no P) — consumes both nodes.
#[inline]
pub fn combine_final_owned(left: SplitNode, right: SplitNode) -> SplitNode {
    let SplitNode { p: lp, q: lq, t: lt } = left;
    let SplitNode { q: rq, t: rt, .. } = right;
    let rq2 = rq.clone();
    let tq = lt * Integer::from(&rq2);
    let pt = Integer::from(&lp) * rt;
    let t = tq + pt;
    let q = lq * rq;
    SplitNode {
        p: Natural::from(1u32),
        q,
        t,
    }
}

/// Computes the Chudnovsky block for indices `[a, b)` by accumulating the
/// per-term leaves sequentially. Replaces many tiny recursive combines with a
/// single tight loop, which removes millions of small multiplications and
/// rayon scheduling overhead from the bottom of the tree.
#[inline]
pub fn leaf_block(a: u64, b: u64) -> SplitNode {
    if a >= b {
        return SplitNode {
            p: Natural::from(1u32),
            q: Natural::from(1u32),
            t: Integer::from(0),
        };
    }
    let mut acc = leaf(a);
    for i in (a + 1)..b {
        let term = leaf(i);
        // T = T * q_i + P * t_i  (P here is the running product, before update)
        let tq = acc.t.clone() * Integer::from(&term.q);
        let pt = Integer::from(&acc.p) * &term.t;
        acc.t = tq + pt;
        acc.p = acc.p * &term.p;
        acc.q = acc.q * &term.q;
    }
    acc
}
