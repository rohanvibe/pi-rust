//! Decimal (base-10) radix conversion.
//!
//! Four interchangeable backends are provided and selected with `PI_RADIX`:
//!
//! * `std` (default) — malachite's built-in `Display` converter.
//! * `pdc` — parallel divide-and-conquer: splits the number into base-10^19
//!           chunks with precomputed division data, converts large chunks in
//!           parallel with rayon, and uses malachite's converter at the leaves.
//! * `limbs` — base-10^19 limb extraction via malachite's internal
//!             divide-and-conquer routine, then chunk formatting.
//! * `dc` — the same divide-and-conquer split as `pdc`, but sequential and all
//!          the way down to single 19-digit limbs.
//! * `pdc2` — like `pdc`, but splits use plain division (no precomputed
//!          inverses) and the top two split levels run sequentially so at
//!          most one full-size division workspace is live at a time
//!          (measured ~5% faster conversion at 50M digits; opt-in, since at
//!          billion-digit scale its parallel lower-level divisions add
//!          workspace the sequential converter avoids). The streaming
//!          writer ([`write_decimal_to`]) uses the same splitting in
//!          bounded batches and is the default streamed path.
//!
//! All backends produce identical output; tests assert it.

use malachite::base::num::arithmetic::traits::{DivMod, DivModPrecomputed, Pow, SquareAssign};
use malachite::base::num::basic::traits::Zero;
use malachite::base::num::conversion::traits::Digits;
use malachite::base::num::logic::traits::SignificantBits;
use malachite::natural::Natural;
use std::cmp::Ordering;
use std::fmt::Write as FmtWrite;
use std::io::{self, Write as IoWrite};

/// Wraps an `io::Write` sink to (a) count the bytes written and (b) retain the
/// first `cap` bytes, so callers can stream digits to a file while still
/// obtaining a small verification prefix without holding the full output in
/// memory.
pub struct CountingSink<W: IoWrite> {
    inner: W,
    count: usize,
    prefix: Vec<u8>,
    cap: usize,
}

impl<W: IoWrite> CountingSink<W> {
    pub fn new(inner: W, cap: usize) -> Self {
        Self { inner, count: 0, prefix: Vec::with_capacity(cap), cap }
    }
    pub fn count(&self) -> usize { self.count }
    pub fn prefix(&self) -> &[u8] { &self.prefix }
}

impl<W: IoWrite> IoWrite for CountingSink<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.count += n;
        if self.prefix.len() < self.cap {
            let take = buf.len().min(self.cap - self.prefix.len());
            self.prefix.extend_from_slice(&buf[..take]);
        }
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> { self.inner.flush() }
}

/// Subtrees at or below this level are converted (in parallel) and written
/// as one batch by the streaming writer: at most `19 * 2^16` ≈ 1.25M digits
/// (~1.25 MB of text) are held in memory at once.
const BATCH_LEVEL: usize = 16;

/// Writes the decimal digits of `n` directly to `sink` (e.g. a file) and
/// returns the exact number of digits written. Digits are emitted in order
/// without building the full string in memory: the number is split by
/// plain division depth-first (one division workspace live at a time), and
/// each subtree of at most ~1.25M digits is converted in parallel with
/// [`to_decimal_string_pdc2`]'s splitting, written, and dropped. This is
/// the memory-friendly path for very large outputs (e.g. billion-digit
/// runs where the output string alone is ~1 GiB), and is both faster and
/// lighter than the previous all-the-way sequential variant (which also
/// retained precomputed division data for every level).
pub fn write_decimal_to<W: IoWrite>(n: Natural, mut sink: W) -> io::Result<usize> {
    if n == Natural::ZERO {
        sink.write_all(b"0")?;
        return Ok(1);
    }

    let mut powers = powers_until(&n);
    let k = powers.len();
    if k == 0 {
        let s = n.to_string();
        sink.write_all(s.as_bytes())?;
        return Ok(s.len());
    }

    let mut counted = CountingSink::new(sink, 0);
    if k <= BATCH_LEVEL {
        let s = convert_par2(n, k, k, 2, &powers, false);
        counted.write_all(s.as_bytes())?;
    } else {
        // The largest power is only used for this root split; release it
        // before recursing so it is not held alongside the child batches.
        let top = powers.pop().unwrap();
        let (q, r) = n.div_mod(&top);
        drop(top);
        write_rec(q, k - 1, k, &powers, false, &mut counted)?;
        write_rec(r, k - 1, k, &powers, true, &mut counted)?;
    }
    counted.flush()?;
    Ok(counted.count())
}

fn write_rec<W: IoWrite>(
    n: Natural,
    j: usize,
    top_j: usize,
    powers: &[Natural],
    pad: bool,
    out: &mut W,
) -> io::Result<()> {
    if j <= BATCH_LEVEL {
        let s = convert_par2(n, j, top_j, 2, powers, pad);
        return out.write_all(s.as_bytes());
    }
    // `div_mod` consumes `n`, so the dividend is freed here; only the
    // remainder `r` stays live across the left recursion (unavoidable
    // for in-order emission).
    let (q, r) = n.div_mod(&powers[j - 1]);
    if !pad && q == Natural::ZERO {
        return write_rec(r, j - 1, top_j, powers, false, out);
    }
    write_rec(q, j - 1, top_j, powers, pad, out)?;
    write_rec(r, j - 1, top_j, powers, true, out)
}

/// 10^19 is the largest power of ten that fits in a `u64`.
const BASE_DIGITS: usize = 19;
const BASE: u64 = 10_000_000_000_000_000_000;

/// Stop splitting once a subtree covers `19 * 2^BASE_LEVEL` digits and hand
/// the chunk to malachite's converter.
const BASE_LEVEL: usize = 15;

/// Largest bit length that still uses the normal fast converter. This is
/// just under 1B decimal digits (~3.322 Gbit); at 1B+ digits conversion
/// switches to the bounded-memory sequential path.
const FAST_RADIX_MAX_BITS: u64 = 3_321_900_000;

/// Start using rayon at this level. Lower levels are too small to be worth
/// scheduling.
const PAR_LEVEL: usize = 9;

/// Converts a `Natural` to its decimal string representation.
///
/// The implementation is selected with `PI_RADIX`:
/// * `pdc` — parallel divide-and-conquer.
/// * `dc` — sequential divide-and-conquer.
/// * `limbs` — malachite's optimized base-10^19 limb converter.
/// * anything else — malachite's built-in converter.
#[allow(dead_code)]
pub fn to_decimal_string(n: &Natural) -> String {
    match std::env::var("PI_RADIX").as_deref() {
        Ok("pdc") => to_decimal_string_pdc(n),
        Ok("pdc2") => to_decimal_string_pdc2(n),
        Ok("dc") => to_decimal_string_dc(n),
        Ok("limbs") => to_decimal_string_limbs(n),
        Ok("gmp") => to_decimal_string_gmp(n),
        // Default policy by size: runs below 1B digits use the unrestricted
        // parallel converter (trades workspace RAM for speed, measured
        // ~11-20% faster conversion); at 1B+ digits use the sequential
        // converter, whose workspace stays bounded at billion-digit scale.
        // `PI_RADIX=pdc2` selects the bounded parallel variant explicitly at
        // any size.
        _ if (4_000_000..=radix_fast_max_bits()).contains(&n.significant_bits()) => {
            to_decimal_string_fast_owned(n.clone())
        }
        _ => to_decimal_string_std(n),
    }
}

#[inline]
fn radix_fast_max_bits() -> u64 {
    if crate::binary_split::in_memory_only() {
        u64::MAX
    } else {
        FAST_RADIX_MAX_BITS
    }
}

/// Owned-input counterpart of [`to_decimal_string`]. The divide-and-conquer
/// converters consume the input instead of cloning it before the first split,
/// removing a full input-sized copy from conversion peak memory and time.
pub fn to_decimal_string_owned(n: Natural) -> String {
    match std::env::var("PI_RADIX").as_deref() {
        Ok("pdc") => to_decimal_string_pdc_owned(n),
        Ok("pdc2") => to_decimal_string_pdc2_owned(n),
        Ok("gmp") => to_decimal_string_gmp(&n),
        Ok("dc") => {
            let s = to_decimal_string_dc(&n);
            drop(n);
            s
        }
        Ok("limbs") => {
            let s = to_decimal_string_limbs(&n);
            drop(n);
            s
        }
        _ if (4_000_000..=radix_fast_max_bits()).contains(&n.significant_bits()) => {
            to_decimal_string_fast_owned(n)
        }
        _ => {
            let s = to_decimal_string_std(&n);
            drop(n);
            s
        }
    }
}

/// Computes `(lo, hi)` such that `lo * 2^shift <= 5^exp <= hi * 2^shift` with
/// `prec` bits of precision (~256 bits). Only O(log exp) tiny multiplications,
/// zero large-integer allocation.
pub(crate) fn pow5_bounds(exp: u64, prec: u64) -> (Natural, i64, Natural, i64) {
    // Returns (lo_mant, shift, hi_mant, shift) with lo <= 5^exp / 2^shift <= hi.
    let one = Natural::from(1u32);
    let mut lo = Natural::from(1u32);
    let mut hi = Natural::from(1u32);
    let mut sh_lo: i64 = 0;
    let mut sh_hi: i64 = 0;

    let mut base_lo = Natural::from(5u32);
    let mut base_hi = Natural::from(5u32);
    let mut bsh_lo: i64 = 0;
    let mut bsh_hi: i64 = 0;

    let mut e = exp;
    let trim_down = |mut x: Natural, sh: &mut i64| -> Natural {
        let b = x.significant_bits();
        if b > prec {
            let d = b - prec;
            x >>= d;
            *sh += d as i64;
        }
        x
    };
    let trim_up = |mut x: Natural, sh: &mut i64| -> Natural {
        let b = x.significant_bits();
        if b > prec {
            let d = b - prec;
            let mask = (&one << d) - &one;
            let rem = (&x & mask) != Natural::ZERO;
            x >>= d;
            if rem {
                x += &one;
            }
            *sh += d as i64;
        }
        x
    };

    while e > 0 {
        if (e & 1) != 0 {
            lo = trim_down(lo * &base_lo, &mut sh_lo);
            sh_lo += bsh_lo;
            hi = trim_up(hi * &base_hi, &mut sh_hi);
            sh_hi += bsh_hi;
        }
        e >>= 1;
        if e > 0 {
            base_lo = trim_down(&base_lo * &base_lo, &mut bsh_lo);
            bsh_lo *= 2;
            base_hi = trim_up(&base_hi * &base_hi, &mut bsh_hi);
            bsh_hi *= 2;
        }
    }
    (lo, sh_lo, hi, sh_hi)
}

/// Fast mathematically verified extraction of the top 50 decimal digits of `n`
/// when `n` has `expected_len` digits. Uses 256-bit interval arithmetic on
/// `10^(expected_len - 50) = 5^e * 2^e`; falls back to `None` if bounds ever
/// disagree.
fn fast_top_50(n: &Natural, expected_len: usize) -> Option<String> {
    let e = (expected_len - 50) as u64;
    let n_bits = n.significant_bits();
    if n_bits <= e {
        return None;
    }
    let prec = 256u64;
    let (lo5, sh_lo, hi5, sh_hi) = pow5_bounds(e, prec);
    // Compute floor(n / (5^e * 2^e)) = floor(n / (m * 2^(e + sh)))
    let q_for = |m: &Natural, sh: i64| -> Option<Natural> {
        let total_sh = e as i64 + sh;
        if total_sh < 0 {
            return None;
        }
        let u_sh = total_sh as u64;
        if n_bits <= u_sh {
            return None;
        }
        Some((n >> u_sh) / m)
    };
    let q_hi = q_for(&lo5, sh_lo)?; // upper bound on quotient
    let q_lo = q_for(&hi5, sh_hi)?; // lower bound on quotient
    if q_hi != q_lo {
        return None;
    }
    let s = q_lo.to_string();
    (s.len() == 50).then_some(s)
}

/// Format the parts shown by the compute command without converting every
/// digit to text. The expected length is checked before using it. Other callers
/// that need all digits continue to use the full converters.
pub fn decimal_summary(n: Natural, expected_len: usize) -> (usize, String, Option<String>) {
    if expected_len > 60 {
        if let Some(prefix) = fast_top_50(&n, expected_len) {
            let suffix = (&n % Natural::from(10_000_000_000u64)).to_string();
            return (expected_len, prefix, Some(format!("{suffix:0>10}")));
        }
        let exponent = (expected_len - 50) as u64;
        // floor(n / 10^exponent) = floor((n >> exponent) / 5^exponent).
        let high = (&n >> exponent) / Natural::from(5u32).pow(exponent);
        let prefix = high.to_string();
        if prefix.len() == 50 {
            let suffix = (&n % Natural::from(10_000_000_000u64)).to_string();
            return (expected_len, prefix, Some(format!("{suffix:0>10}")));
        }
    }
    let raw = to_decimal_string_owned(n);
    let last = (raw.len() > 60).then(|| raw[raw.len() - 10..].to_owned());
    let prefix = raw[..raw.len().min(50)].to_owned();
    (raw.len(), prefix, last)
}

/// Computes `(q, r) = n.div_mod(10^m)` using `10^m = 5^m * 2^m`.
///
/// `pow5` must equal `5^m` and `div5_data` must be `Natural::precompute_div_mod_data(&pow5)`.
/// Reuses `n`'s limb buffer in-place for the remainder.
fn div_mod_pow10<D>(n: Natural, m: u64, pow5: &Natural, div5_data: Option<&D>) -> (Natural, Natural)
where
    for<'a> Natural:
        DivModPrecomputed<&'a Natural, Data = D, DivOutput = Natural, ModOutput = Natural>,
{
    let word_shift = (m / 64) as usize;
    let bit_shift = (m % 64) as u32;
    let mut limbs = n.into_limbs_asc();
    if limbs.len() <= word_shift {
        return (Natural::ZERO, Natural::from_owned_limbs_asc(limbs));
    }

    let n_hi = if bit_shift == 0 {
        Natural::from_owned_limbs_asc(limbs.split_off(word_shift))
    } else {
        let mut hi = Vec::with_capacity(limbs.len() - word_shift);
        let inv_shift = 64 - bit_shift;
        for i in word_shift..(limbs.len() - 1) {
            hi.push((limbs[i] >> bit_shift) | (limbs[i + 1] << inv_shift));
        }
        hi.push(limbs[limbs.len() - 1] >> bit_shift);
        Natural::from_owned_limbs_asc(hi)
    };

    if &n_hi < pow5 {
        if bit_shift == 0 {
            limbs.extend_from_slice(n_hi.as_limbs_asc());
        }
        return (Natural::ZERO, Natural::from_owned_limbs_asc(limbs));
    }

    let (q, r_hi) = if let Some(data) = div5_data {
        n_hi.div_mod_precomputed(pow5, data)
    } else {
        n_hi.div_mod(pow5)
    };
    let r_hi_limbs = r_hi.as_limbs_asc();
    if bit_shift == 0 {
        limbs.extend_from_slice(r_hi_limbs);
    } else {
        let lo_top = limbs[word_shift] & ((1u64 << bit_shift) - 1);
        limbs.truncate(word_shift);
        if r_hi_limbs.is_empty() {
            if lo_top != 0 {
                limbs.push(lo_top);
            }
        } else {
            let inv_shift = 64 - bit_shift;
            let mut carry = lo_top;
            for &rl in r_hi_limbs {
                limbs.push((rl << bit_shift) | carry);
                carry = rl >> inv_shift;
            }
            if carry != 0 {
                limbs.push(carry);
            }
        }
    }
    (q, Natural::from_owned_limbs_asc(limbs))
}

fn collect_fast_chunks<D>(
    n: Natural,
    level: usize,
    entries: &[(Natural, u64, Option<D>)],
    chunk_digits: usize,
    pad: bool,
    out: &mut Vec<(String, usize)>,
) where
    D: Send + Sync,
    for<'a> Natural:
        DivModPrecomputed<&'a Natural, Data = D, DivOutput = Natural, ModOutput = Natural>,
{
    if level == 0 {
        let s = n.to_string();
        let pad_to = if pad { chunk_digits } else { 0 };
        out.push((s, pad_to));
        return;
    }

    let (pow5, exp, data) = &entries[level - 1];
    let (q, r) = div_mod_pow10(n, *exp, pow5, data.as_ref());
    if q == Natural::ZERO {
        if !pad {
            collect_fast_chunks(r, level - 1, entries, chunk_digits, false, out);
            return;
        }
        out.push((String::new(), chunk_digits << (level - 1)));
        collect_fast_chunks(r, level - 1, entries, chunk_digits, true, out);
        return;
    }

    let (mut left, mut right) = rayon::join(
        || {
            let mut v = Vec::new();
            collect_fast_chunks(q, level - 1, entries, chunk_digits, pad, &mut v);
            v
        },
        || {
            let mut v = Vec::new();
            collect_fast_chunks(r, level - 1, entries, chunk_digits, true, &mut v);
            v
        },
    );
    out.append(&mut left);
    out.append(&mut right);
}

/// Parallel balanced decimal converter splitting by `10^m = 5^m * 2^m`.
pub fn to_decimal_string_fast_owned(n: Natural) -> String {
    let bits = n.significant_bits();
    if bits < 500_000 {
        return n.to_string();
    }

    let est_digits = (bits * 30103 / 100_000) + 1;
    let depth: usize = if let Ok(v) = std::env::var("PI_RADIX_DEPTH") {
        v.parse().unwrap_or(4).clamp(1, 6)
    } else if est_digits < 4_000_000 {
        3
    } else if est_digits < 25_000_000 {
        4
    } else {
        5
    };
    let num_chunks = 1u64 << depth;
    let chunk_digits = (est_digits / num_chunks).max(1);

    let mut pow5 = Vec::with_capacity(depth);
    let mut p = Natural::from(5u32).pow(chunk_digits);
    for idx in 0..depth {
        if idx + 1 == depth {
            pow5.push(p);
            break;
        }
        let next = &p * &p;
        pow5.push(p);
        p = next;
    }

    use rayon::prelude::*;
    // Skip expensive Newton/Barrett inverse precomputation on the top 2 levels,
    // which are only divided 1 and 2 times respectively.
    let entries: Vec<(Natural, u64, _)> = pow5
        .into_par_iter()
        .enumerate()
        .map(|(j, p)| {
            let exp = chunk_digits << j;
            let data = if j + 2 < depth {
                Some(Natural::precompute_div_mod_data(&p))
            } else {
                None
            };
            (p, exp, data)
        })
        .collect();

    let mut chunks = Vec::with_capacity(num_chunks as usize);
    collect_fast_chunks(n, depth, &entries, chunk_digits as usize, false, &mut chunks);
    drop(entries);

    let total_len: usize = chunks.iter().map(|(s, pad_to)| s.len().max(*pad_to)).sum();
    let mut result = String::with_capacity(total_len);
    for (s, pad_to) in chunks {
        if s.len() < pad_to {
            let zeros = pad_to - s.len();
            let new_len = result.len() + zeros;
            // Safety: pushing ASCII '0' bytes keeps UTF-8 valid.
            unsafe {
                result.as_mut_vec().resize(new_len, b'0');
            }
        }
        result.push_str(&s);
    }
    result
}

/// Malachite's built-in decimal converter.
pub fn to_decimal_string_std(n: &Natural) -> String {
    n.to_string()
}

/// Converts via Rug/GMP's `mpz_get_str`: a subquadratic divide-and-conquer
/// base conversion with a much smaller workspace than Malachite's
/// `Display` path. Produces identical output (asserted in tests).
pub fn to_decimal_string_gmp(n: &Natural) -> String {
    use rug::{integer::Order, Integer as RugInteger};
    RugInteger::from_digits(&n.to_limbs_asc(), Order::Lsf).to_string()
}

/// Converts via malachite's optimized base-10^19 limb extraction, then
/// formats each 19-digit limb.
pub fn to_decimal_string_limbs(n: &Natural) -> String {
    let limbs: Vec<u64> = n.to_digits_asc(&BASE);
    let mut out = String::with_capacity((n.significant_bits() as usize * 30103 / 100_000) + 2);
    match limbs.split_last() {
        None => out.push('0'),
        Some((&top, rest)) => {
            write!(out, "{}", top).unwrap();
            for &limb in rest.iter().rev() {
                write!(out, "{:0width$}", limb, width = BASE_DIGITS).unwrap();
            }
        }
    }
    out
}

/// Builds `[10^19, (10^19)^2, (10^19)^4, ...]` containing every power
/// `<= n`. The first power strictly greater than `n` is needed only as a
/// level bound, never as a divisor, so it is not retained: its clone was
/// up to twice the input size held live for the whole conversion.
fn powers_until(n: &Natural) -> Vec<Natural> {
    let mut powers = Vec::new();
    let mut power = Natural::from(BASE);
    let n_bits = n.significant_bits();
    loop {
        if power.cmp(n) != Ordering::Greater {
            // Squaring roughly doubles the bit length. If the square would
            // certainly exceed `n`, stop instead of allocating the overshoot
            // power (up to 2x the input size) only to discard it — at 1B
            // digits that transient was ~830 MB.
            if power.significant_bits().saturating_mul(2) > n_bits + 1 {
                powers.push(power);
                break;
            }
            // Compute the square as a new value and move `power` into the
            // table: avoids holding a clone of `power` alongside `power`
            // while `square_assign` runs.
            let next = &power * &power;
            powers.push(power);
            power = next;
        } else {
            break;
        }
    }
    powers
}

fn convert<D>(n: Natural, k: usize, powers: &[(Natural, D)], pad: bool, out: &mut impl FmtWrite)
where
    for<'a> Natural: DivModPrecomputed<
        &'a Natural,
        Data = D,
        DivOutput = Natural,
        ModOutput = Natural,
    >,
{
    if k == 0 {
        let v = u64::try_from(&n).expect("base-10^19 limb did not fit in u64");
        if pad {
            write!(out, "{:0width$}", v, width = BASE_DIGITS).unwrap();
        } else {
            write!(out, "{}", v).unwrap();
        }
        return;
    }

    let (power, data) = &powers[k - 1];
    let (q, r) = n.div_mod_precomputed(power, data);
    if !pad && q == Natural::ZERO {
        convert(r, k - 1, powers, false, out);
    } else {
        convert(q, k - 1, powers, pad, out);
        convert(r, k - 1, powers, true, out);
    }
}

pub fn to_decimal_string_dc(n: &Natural) -> String {
    if n == &Natural::ZERO {
        return "0".to_string();
    }

    let mut powers = Vec::new();
    let mut power = Natural::from(BASE);
    while power.cmp(n) != Ordering::Greater {
        let data = Natural::precompute_div_mod_data(&power);
        powers.push((power.clone(), data));
        power.square_assign();
    }

    let k = powers.len();
    let capacity = (n.significant_bits() as usize * 30103 / 100_000) + 2;
    let mut out = String::with_capacity(capacity);
    convert(n.clone(), k, &powers, false, &mut out);
    out
}

/// Parallel divide-and-conquer converter.
///
/// Splits by powers of `10^19`, stops at `BASE_LEVEL` and lets malachite
/// convert each chunk, and converts the two halves of a split concurrently.
#[allow(dead_code)]
pub fn to_decimal_string_pdc(n: &Natural) -> String {
    to_decimal_string_pdc_owned(n.clone())
}

fn to_decimal_string_pdc_owned(n: Natural) -> String {
    if n == Natural::ZERO {
        return "0".to_string();
    }

    let vals = powers_until(&n);
    let k = vals.len();
    if k == 0 {
        return n.to_string();
    }

    // The largest power is only used as a bound, so it needs no division data.
    use rayon::prelude::*;
    let entries: Vec<(Natural, _)> = vals[..k]
        .par_iter()
        .map(|p| (p.clone(), Natural::precompute_div_mod_data(p)))
        .collect();

    convert_par(n, k, &entries, false)
}

fn convert_par<D>(n: Natural, j: usize, entries: &[(Natural, D)], pad: bool) -> String
where
    D: Send + Sync,
    for<'a> Natural: DivModPrecomputed<
        &'a Natural,
        Data = D,
        DivOutput = Natural,
        ModOutput = Natural,
    >,
{
    if j <= BASE_LEVEL {
        let s = n.to_string();
        if pad {
            let target = BASE_DIGITS << j;
            if s.len() < target {
                let mut out = String::with_capacity(target);
                for _ in 0..target - s.len() {
                    out.push('0');
                }
                out.push_str(&s);
                return out;
            }
        }
        return s;
    }

    let (power, data) = &entries[j - 1];
    let (q, r) = n.div_mod_precomputed(power, data);

    if !pad && q == Natural::ZERO {
        return convert_par(r, j - 1, entries, false);
    }

    let (qs, rs) = if j >= PAR_LEVEL {
        rayon::join(
            || convert_par(q, j - 1, entries, pad),
            || convert_par(r, j - 1, entries, true),
        )
    } else {
        (
            convert_par(q, j - 1, entries, pad),
            convert_par(r, j - 1, entries, true),
        )
    };

    let mut out = qs;
    out.push_str(&rs);
    out
}

/// Parallel divide-and-conquer converter, v2.
///
/// Same recursive shape as [`to_decimal_string_pdc`], but splits use plain
/// division by the precomputed powers of `10^19`. At the top levels each
/// divisor is used only once or twice, so computing its precomputed
/// inverse (Barrett data) costs more than the division it accelerates —
/// measured ~0.5s of inverse precomputation at 10M digits, which is why
/// `pdc` matched the sequential converter despite using all cores.
///
/// Parallelism is deliberately withheld from the top two split levels:
/// concurrent full-size divisions each allocate a workspace comparable to
/// the operand, which at 50M digits stacked ~400MB of extra peak RSS.
/// Below those levels divisions are at most a quarter of the input size.
/// Withholding the top levels costs most of the parallel gain (~5%
/// conversion improvement measured at 50M digits), so this backend is
/// opt-in (`PI_RADIX=pdc2`) rather than the default; the streaming writer
/// reuses the same splitting inside bounded-size batches.
#[allow(dead_code)]
pub fn to_decimal_string_pdc2(n: &Natural) -> String {
    to_decimal_string_pdc2_owned(n.clone())
}

fn to_decimal_string_pdc2_owned(n: Natural) -> String {
    if n == Natural::ZERO {
        return "0".to_string();
    }
    let vals = powers_until(&n);
    let k = vals.len();
    if k == 0 {
        return n.to_string();
    }
    convert_par2(n, k, k, 2, &vals, false)
}

/// Unrestricted-parallel variant of [`to_decimal_string_pdc2`]: every
/// split level runs in parallel (measured ~11% faster conversion at 10M
/// digits, ~20% at 50M). Concurrent top-level divisions stack their
/// workspaces, which at 50M digits raised the run peak from ~1.0GB to
/// ~1.4GB — the automatic default below 1B digits (~3.322 Gbit), matching
/// the normal settings used at 10M/50M. Inputs at 1B+ digits use the
/// sequential converter (or the bounded `pdc2` when explicitly selected),
/// which needs no such workspace headroom.
#[allow(dead_code)]
pub fn to_decimal_string_pdc2_fast(n: &Natural) -> String {
    to_decimal_string_pdc2_fast_owned(n.clone())
}

#[allow(dead_code)]
fn to_decimal_string_pdc2_fast_owned(n: Natural) -> String {
    if n == Natural::ZERO {
        return "0".to_string();
    }
    let vals = powers_until(&n);
    let k = vals.len();
    if k == 0 {
        return n.to_string();
    }
    convert_par2(n, k, k, 0, &vals, false)
}

fn convert_par2(
    n: Natural,
    j: usize,
    top_j: usize,
    seq_top: usize,
    powers: &[Natural],
    pad: bool,
) -> String {
    if j <= BASE_LEVEL {
        let s = n.to_string();
        if pad {
            let target = BASE_DIGITS << j;
            if s.len() < target {
                let mut out = String::with_capacity(target);
                for _ in 0..target - s.len() {
                    out.push('0');
                }
                out.push_str(&s);
                return out;
            }
        }
        return s;
    }

    let (q, r) = n.div_mod(&powers[j - 1]);
    if !pad && q == Natural::ZERO {
        return convert_par2(r, j - 1, top_j, seq_top, powers, false);
    }

    let (qs, rs) = if j + seq_top <= top_j {
        rayon::join(
            || convert_par2(q, j - 1, top_j, seq_top, powers, pad),
            || convert_par2(r, j - 1, top_j, seq_top, powers, true),
        )
    } else {
        (
            convert_par2(q, j - 1, top_j, seq_top, powers, pad),
            convert_par2(r, j - 1, top_j, seq_top, powers, true),
        )
    };

    let mut out = qs;
    out.push_str(&rs);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use malachite::base::num::arithmetic::traits::Pow;

    fn check(n: Natural) {
        let expected = to_decimal_string_std(&n);
        assert_eq!(to_decimal_string_dc(&n), expected, "dc mismatch");
        assert_eq!(to_decimal_string_limbs(&n), expected, "limbs mismatch");
        assert_eq!(to_decimal_string_pdc(&n), expected, "pdc mismatch");
        assert_eq!(to_decimal_string_pdc2(&n), expected, "pdc2 mismatch");
        assert_eq!(to_decimal_string_pdc2_fast(&n), expected, "pdc2_fast mismatch");
        assert_eq!(to_decimal_string_gmp(&n), expected, "gmp mismatch");
    }

    #[test]
    fn summary_matches_full_decimal_conversion() {
        for digits in [1u64, 49, 50, 59, 60, 61, 100, 1000, 5000] {
            for n in [
                Natural::from(10u32).pow(digits),
                Natural::from(10u32).pow(digits) - Natural::from(1u32),
                Natural::from(10u32).pow(digits) + Natural::from(123u32),
            ] {
                let raw = n.to_string();
                let expected_last = (raw.len() > 60).then(|| raw[raw.len() - 10..].to_owned());
                for expected_len in [raw.len(), raw.len() + 5] {
                    let (len, prefix, last) = decimal_summary(n.clone(), expected_len);
                    assert_eq!(len, raw.len());
                    assert_eq!(prefix, raw[..raw.len().min(50)]);
                    assert_eq!(last, expected_last);
                }
            }
        }
    }

    #[test]
    fn test_write_decimal_to_matches_std() {
        use malachite::base::num::arithmetic::traits::Pow as _;
        let values = [
            Natural::from(0u32),
            Natural::from(1u32),
            Natural::from(BASE),
            Natural::from(10u32).pow(5000u64) + Natural::from(1u32),
            Natural::from(10u32).pow(200_000u64) - Natural::from(1u32),
            Natural::from(10u32).pow(200_000u64) + Natural::from(12345u32),
        ];
        for n in values {
            let expected = to_decimal_string_std(&n);
            let mut buf: Vec<u8> = Vec::new();
            let written = write_decimal_to(n, &mut buf).unwrap();
            assert_eq!(written, expected.len(), "written count mismatch");
            assert_eq!(buf, expected.as_bytes(), "streamed digits mismatch");
        }
    }

    #[test]
    fn test_small_values() {
        for v in [0u64, 1, 9, 10, 99, 12345, 999_999_999_999_999_999, BASE] {
            check(Natural::from(v));
        }
    }

    #[test]
    fn test_powers_of_ten() {
        for p in [19u64, 20, 38, 39, 100, 1000, 5000, 200_000] {
            check(Natural::from(10u32).pow(p));
            check(Natural::from(10u32).pow(p) + Natural::from(1u32));
            check(Natural::from(10u32).pow(p) - Natural::from(1u32));
        }
    }

    #[test]
    fn test_random_large() {
        let mut state = 0x2545F4914F6CDD1Du64;
        for _ in 0..8 {
            let mut n = Natural::from(0u32);
            for _ in 0..200 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                n = n * Natural::from(1u64 << 32) + Natural::from(state);
            }
            check(n);
        }
    }
}
