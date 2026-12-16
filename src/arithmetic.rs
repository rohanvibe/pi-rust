use malachite::integer::Integer;
use malachite::natural::Natural;
use malachite::base::num::arithmetic::traits::Pow;
use malachite::base::num::logic::traits::SignificantBits;
use malachite::base::num::arithmetic::traits::Sign;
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
/// slot. At 133M output digits the root `Q` and `T * Qr` products are
/// ~1.11G bits; the next-largest products are ~0.55G bits.
fn mul_gate_huge_bits() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("PI_MUL_HUGE_BITS", 1_000_000_000))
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

/// Combined operand width at or above which multiplications are routed to
/// Rug/GMP instead of Malachite. GMP's FFT multiplication uses a much
/// smaller scratch workspace than Malachite's (whole-run peak at 10M
/// digits: ~150MB vs ~360MB), at the cost of slower multiplication
/// (~1.5x measured at 33M-133Mbit operands). The default threshold
/// (1.5Gbit) engages only for the root multiplications of ≈200M+ digit
/// runs, where Malachite's scratch becomes the peak-RAM driver; smaller
/// runs keep the faster Malachite path untouched. Override with
/// `PI_GMP_HUGE_BITS` (e.g. to test the path at moderate sizes).
/// Below ~200M output digits, memory is plentiful on target machines, so
/// trade RAM for speed: allow two concurrent large multiplications
/// instead of one (measured ~2.5% faster at 50M digits for ~35% higher
/// peak — worth it only where the peak is far from the ceiling). At
/// 200M+ digits the conservative one-slot default stands, and the spill
/// path (see `binary_split`) takes over memory control. No-op when the
/// user set `PI_MUL_LARGE_SLOTS` explicitly. Must be called before the
/// first gated multiplication (the gate reads the env var lazily).
pub(crate) fn relax_large_slots_for_small(digits: usize) {
    if digits < 200_000_000 && std::env::var_os("PI_MUL_LARGE_SLOTS").is_none() {
        std::env::set_var("PI_MUL_LARGE_SLOTS", "2");
    }
}

fn gmp_huge_bits() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("PI_GMP_HUGE_BITS", 1_500_000_000))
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
fn mul_int_nat(a: &Integer, b: &Natural) -> Integer {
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
fn mul_nat_int(a: &Natural, b: &Integer) -> Integer {
    let (ba, bb) = (a.significant_bits(), b.significant_bits());
    if use_gmp(ba, bb) {
        return mul_nat_int_gmp(a, b);
    }
    let _permit = maybe_limit(ba, bb);
    let mag = a * b.unsigned_abs_ref();
    apply_sign(mag, b.sign() == std::cmp::Ordering::Less)
}

/// `numerator / denominator` (truncating, denominator nonzero), routed to
/// Rug/GMP at the same huge-size threshold as multiplication: at
/// 200M+ digits the division stage's Malachite workspaces are the peak
/// RAM driver, and GMP's are smaller. Below the threshold this is plain
/// Malachite integer division.
pub(crate) fn div_dispatch(num: &Natural, den: &Integer) -> Integer {
    let (ba, bb) = (num.significant_bits(), den.significant_bits());
    if !use_gmp(ba, bb) {
        // Divide by the denominator's magnitude (no numerator clone) and
        // re-apply the sign. The numerator is nonnegative, so the result
        // is negative exactly when the denominator is.
        let mag = num / den.unsigned_abs_ref();
        return apply_sign(mag, den.sign() == std::cmp::Ordering::Less);
    }
    use rug::{integer::Order, Complete, Integer as RugInteger};
    let gn = RugInteger::from_digits(&num.to_limbs_asc(), Order::Lsf);
    let gd = RugInteger::from_digits(&den.unsigned_abs_ref().to_limbs_asc(), Order::Lsf);
    let q = (&gn / &gd).complete();
    let mag = Natural::from_owned_limbs_asc(q.to_digits::<u64>(Order::Lsf));
    apply_sign(mag, den.sign() == std::cmp::Ordering::Less)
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
    let t = tq + pt;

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
    // Same consume-as-you-go ordering as `combine_owned`.
    let tq = mul_int_nat(&lt, &rq);
    drop(lt);
    let q = mul_nat(&lq, &rq);
    drop(lq);
    drop(rq);
    let pt = mul_nat_int(&lp, &rt);
    drop(lp);
    drop(rt);
    let t = tq + pt;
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
        // T = T * q_i + P * t_i  (P here is the running product, before update).
        // Reference products only — no clones of the growing accumulator.
        let tq = mul_int_nat(&acc.t, &term.q);
        let pt = mul_nat_int(&acc.p, &term.t);
        acc.t = tq + pt;
        acc.p *= &term.p;
        acc.q *= &term.q;
    }
    acc
}

/// Serializes a split node (P, Q, T limbs plus T's sign) to `path`
/// atomically (write to a sibling temp file, then rename), for the
/// disk-spill path in `binary_split`. Format per `Natural`: u64 LE limb
/// count followed by that many u64 LE limbs; `T` is preceded by one sign
/// byte (1 = negative).
pub fn spill_node(node: &SplitNode, path: &Path) -> io::Result<()> {
    let tmp_path: PathBuf = {
        let mut p = path.to_path_buf();
        p.set_extension("tmp");
        p
    };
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
    write(&tmp_path)?;
    std::fs::rename(&tmp_path, path)
}

fn write_nat<W: Write>(w: &mut W, n: &Natural) -> io::Result<()> {
    let limbs = n.to_limbs_asc();
    w.write_all(&(limbs.len() as u64).to_le_bytes())?;
    let mut bytes = Vec::with_capacity(limbs.len() * 8);
    for limb in &limbs {
        bytes.extend_from_slice(&limb.to_le_bytes());
    }
    w.write_all(&bytes)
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
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    let count = u64::from_le_bytes(buf) as usize;
    let mut bytes = vec![0u8; count * 8];
    r.read_exact(&mut bytes)?;
    let limbs: Vec<u64> = bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ok(Natural::from_owned_limbs_asc(limbs))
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
        let _ = std::fs::remove_file(&path);
        assert_eq!(back.p, node.p);
        assert_eq!(back.q, node.q);
        assert_eq!(back.t, node.t);
    }
}
