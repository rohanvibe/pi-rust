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

use malachite::base::num::arithmetic::traits::{DivMod, DivModPrecomputed, SquareAssign};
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
pub fn write_decimal_to<W: IoWrite>(n: &Natural, mut sink: W) -> io::Result<usize> {
    if n == &Natural::ZERO {
        sink.write_all(b"0")?;
        return Ok(1);
    }

    let powers = powers_until(n);
    let k = powers.len();
    if k == 0 {
        let s = n.to_string();
        sink.write_all(s.as_bytes())?;
        return Ok(s.len());
    }

    let mut counted = CountingSink::new(sink, 0);
    write_rec(n.clone(), k, k, &powers, false, &mut counted)?;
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
const BASE_LEVEL: usize = 13;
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
pub fn to_decimal_string(n: &Natural) -> String {
    match std::env::var("PI_RADIX").as_deref() {
        Ok("pdc") => to_decimal_string_pdc(n),
        Ok("pdc2") => to_decimal_string_pdc2(n),
        Ok("dc") => to_decimal_string_dc(n),
        Ok("limbs") => to_decimal_string_limbs(n),
        // Default policy by size: small inputs use the unrestricted
        // parallel converter (trades workspace RAM for speed, measured
        // ~11-20% faster conversion up to ~64M digits); large inputs use
        // the sequential converter, whose workspace stays bounded at
        // billion-digit scale. `PI_RADIX=pdc2` selects the bounded
        // parallel variant explicitly at any size.
        _ if (4_000_000..=212_000_000).contains(&n.significant_bits()) => {
            to_decimal_string_pdc2_fast(n)
        }
        _ => to_decimal_string_std(n),
    }
}

/// Malachite's built-in decimal converter.
pub fn to_decimal_string_std(n: &Natural) -> String {
    n.to_string()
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
    while power.cmp(n) != Ordering::Greater {
        powers.push(power.clone());
        power.square_assign();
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
pub fn to_decimal_string_pdc(n: &Natural) -> String {
    if n == &Natural::ZERO {
        return "0".to_string();
    }

    let vals = powers_until(n);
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

    convert_par(n.clone(), k, &entries, false)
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
pub fn to_decimal_string_pdc2(n: &Natural) -> String {
    if n == &Natural::ZERO {
        return "0".to_string();
    }
    let vals = powers_until(n);
    let k = vals.len();
    if k == 0 {
        return n.to_string();
    }
    convert_par2(n.clone(), k, k, 2, &vals, false)
}

/// Unrestricted-parallel variant of [`to_decimal_string_pdc2`]: every
/// split level runs in parallel (measured ~11% faster conversion at 10M
/// digits, ~20% at 50M). Concurrent top-level divisions stack their
/// workspaces, which at 50M digits raised the run peak from ~1.0GB to
/// ~1.4GB — acceptable at these sizes, so this is the automatic default
/// for inputs up to ~64M digits (212M bits) where the trade is worthwhile.
/// Larger inputs use the sequential converter (or the bounded `pdc2` when
/// explicitly selected), which needs no such workspace headroom.
pub fn to_decimal_string_pdc2_fast(n: &Natural) -> String {
    if n == &Natural::ZERO {
        return "0".to_string();
    }
    let vals = powers_until(n);
    let k = vals.len();
    if k == 0 {
        return n.to_string();
    }
    convert_par2(n.clone(), k, k, 0, &vals, false)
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
            let written = write_decimal_to(&n, &mut buf).unwrap();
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
