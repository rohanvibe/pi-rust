use rayon::join;
use malachite::natural::Natural;
use rug::{integer::Order, ops::Pow, Complete, Integer};
use std::time::Instant;

const A: u64 = 13_591_409;
const B: u64 = 545_140_134;
const C: u64 = 10_939_058_860_032_000;
const D: u64 = 426_880;
const LEAF_BLOCK: u64 = 64;

fn leaf_block_size() -> u64 {
    std::env::var("PI_GMP_LEAF_BLOCK")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v > 0)
        .unwrap_or(LEAF_BLOCK)
}

#[derive(Clone)]
struct Node {
    p: Integer,
    q: Integer,
    t: Integer,
}

fn from_u128(n: u128) -> Integer {
    let hi = Integer::from((n >> 64) as u64) << 64;
    hi + Integer::from(n as u64)
}

fn leaf(n: u64) -> Node {
    if n == 0 {
        return Node {
            p: Integer::from(1),
            q: Integer::from(1),
            t: Integer::from(A),
        };
    }

    let ni = n as u128;
    let p = (6 * ni - 5) * (2 * ni - 1) * (6 * ni - 1);
    let q = ni
        .checked_mul(ni)
        .and_then(|v| v.checked_mul(ni))
        .and_then(|v| v.checked_mul(C as u128));
    let lin = (A as u128) + (B as u128) * ni;
    let q = q.map(from_u128).unwrap_or_else(|| {
        let x = Integer::from(n);
        x.clone().pow(3) * C
    });
    let p = from_u128(p);
    let mut t = &p * from_u128(lin);
    if n % 2 == 1 {
        t = -t;
    }
    Node { p, q, t }
}

fn combine(left: Node, right: Node, need_p: bool, parallel: bool) -> Node {
    let Node {
        p: lp,
        q: lq,
        t: lt,
    } = left;
    let Node {
        p: rp,
        q: rq,
        t: rt,
    } = right;

    let (p, q, t) = if parallel {
        let ((p, q), (tq, pt)) = join(
            || {
                join(
                    || {
                        if need_p {
                            (&lp * &rp).complete()
                        } else {
                            Integer::from(1)
                        }
                    },
                    || (&lq * &rq).complete(),
                )
            },
            || {
                let tq = (&lt * &rq).complete();
                let pt = (&lp * &rt).complete();
                (tq, pt)
            },
        );
        let mut t = tq;
        t += pt;
        (p, q, t)
    } else {
        // Sequential: one product (and one FFT scratch) live at a time,
        // each operand dropped right after its last product.
        let tq = (&lt * &rq).complete();
        drop(lt);
        let q = (&lq * &rq).complete();
        drop(lq);
        drop(rq);
        let p = if need_p {
            let p = (&lp * &rp).complete();
            drop(rp);
            p
        } else {
            drop(rp);
            Integer::from(1)
        };
        let pt = (&lp * &rt).complete();
        drop(lp);
        drop(rt);
        let mut t = tq;
        t += &pt;
        (p, q, t)
    };
    Node { p, q, t }
}

fn leaf_block(a: u64, b: u64) -> Node {
    let mut node = leaf(a);
    for i in a + 1..b {
        let term = leaf(i);
        let mut t = node.t;
        t *= &term.q;
        let mut pt = term.t;
        pt *= &node.p;
        t += pt;
        let mut p = node.p;
        p *= term.p;
        let mut q = node.q;
        q *= term.q;
        node = Node { p, q, t };
    }
    node
}

/// Streaming spill of a Rug node to disk (same on-disk format as the
/// Malachite engine's `arithmetic::spill_node`): per operand, u64 LE limb
/// count then u64 LE limbs; `T` preceded by one sign byte. Limbs go
/// through a fixed 8 KiB buffer — no full-size byte copy.
fn spill_rug_node(node: &Node, path: &std::path::Path) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};
    fn write_int<W: Write>(w: &mut W, v: &Integer) -> std::io::Result<()> {
        let limbs = v.to_digits::<u64>(Order::Lsf);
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
    let tmp: std::path::PathBuf = {
        let mut p = path.to_path_buf();
        p.set_extension("tmp");
        p
    };
    {
        let file = std::fs::File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        write_int(&mut w, &node.p)?;
        write_int(&mut w, &node.q)?;
        w.write_all(&[node.t.is_negative() as u8])?;
        write_int(&mut w, &node.t)?;
        w.flush()?;
    }
    std::fs::rename(&tmp, path)
}

fn load_rug_node(path: &std::path::Path) -> std::io::Result<Node> {
    use rug::ops::NegAssign;
    use std::io::{BufReader, Read};
    fn read_int<R: Read>(r: &mut R) -> std::io::Result<Integer> {
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr)?;
        let count = u64::from_le_bytes(hdr) as usize;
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
        Ok(Integer::from_digits(&limbs, Order::Lsf))
    }
    let file = std::fs::File::open(path)?;
    let mut r = BufReader::with_capacity(1 << 20, file);
    let p = read_int(&mut r)?;
    let q = read_int(&mut r)?;
    let mut sign = [0u8; 1];
    r.read_exact(&mut sign)?;
    let mut t = read_int(&mut r)?;
    if sign[0] != 0 {
        t.neg_assign();
    }
    Ok(Node { p, q, t })
}

fn split(a: u64, b: u64, need_p: bool) -> Node {
    let block = leaf_block_size();
    if b - a <= block {
        return leaf_block(a, b);
    }
    let mid = a + (b - a) / 2;

    // Huge subtrees: spill the left child to disk while the right child
    // is built, then merge sequentially (one FFT scratch at a time) —
    // mirrors the Malachite engine's spill path. Without this, the
    // parallel combine holds both children plus all products and their
    // concurrent FFT scratches, which is what OOM-kills `gmp` at
    // billion-digit scale. The spill dir is on a real disk (see
    // `binary_split::spill_path`), not tmpfs.
    if b - a >= crate::binary_split::spill_min_terms() {
        let left = split(a, mid, true);
        let path = crate::binary_split::spill_path();
        if spill_rug_node(&left, &path).is_ok() {
            drop(left);
            let right = split(mid, b, need_p);
            let left = load_rug_node(&path).expect("spill reload failed (disk error)");
            let _ = std::fs::remove_file(&path);
            return combine(left, right, need_p, false);
        }
        let right = split(mid, b, need_p);
        return combine(left, right, need_p, false);
    }
    let (left, right) = if b - a <= 2048 {
        (split(a, mid, true), split(mid, b, need_p))
    } else {
        join(
            || split(a, mid, true),
            || split(mid, b, need_p),
        )
    };
    combine(left, right, need_p, b - a > 32_768)
}

pub struct GmpTimings {
    pub split: f64,
    pub sqrt: f64,
    pub divide: f64,
    pub convert: f64,
    pub iterations: u64,
}

/// Split + sqrt + division, returning pi's integer part as a Rug integer
/// (scaled by 10^precision, precision = digits + 20 guard digits).
/// Operands are dropped as soon as their last use passes: previously
/// `tree.q`/`tree.t` stayed live through the division expression and the
/// numerator through the quotient formation, stacking several
/// root-size integers at the division peak.
fn compute_pi_rug(digits: usize) -> (Integer, GmpTimings) {
    let terms = ((digits as f64) / 14.181647462725477).ceil() as u64 + 1;
    let precision = digits + 20;

    let t_split = Instant::now();
    let tree = split(0, terms, false);
    let split_sec = t_split.elapsed().as_secs_f64();
    crate::search::trim_allocator();

    let t_sqrt = Instant::now();
    let shift = (2 * precision) as u32;
    let mut target = Integer::from(5).pow(shift);
    target *= 10_005u32;
    target <<= shift;
    let mut scaled_sqrt = target.sqrt();
    let sqrt_sec = t_sqrt.elapsed().as_secs_f64();
    scaled_sqrt *= D as u32;

    let Node { q, t, .. } = tree;
    let t_div = Instant::now();
    let numerator = (&scaled_sqrt * &q).complete();
    drop(scaled_sqrt);
    drop(q);
    let pi = (&numerator / &t).complete();
    drop(numerator);
    drop(t);
    let divide_sec = t_div.elapsed().as_secs_f64();

    (
        pi,
        GmpTimings {
            split: split_sec,
            sqrt: sqrt_sec,
            divide: divide_sec,
            convert: 0.0,
            iterations: terms,
        },
    )
}

pub fn compute(digits: usize) -> (String, GmpTimings) {
    let (pi, mut timings) = compute_pi_rug(digits);

    let t_convert = Instant::now();
    // GMP and Malachite both use base-2 limbs internally. Transfer the limbs
    // directly so Malachite's faster decimal formatter can handle output.
    // The Rug quotient is dropped before conversion now that its limbs
    // are copied out, instead of staying live through the string build.
    let limbs = pi.to_digits::<u64>(Order::Lsf);
    drop(pi);
    let natural = Natural::from_owned_limbs_asc(limbs);
    let decimal = crate::radix::to_decimal_string_owned(natural);
    timings.convert = t_convert.elapsed().as_secs_f64();

    (decimal, timings)
}

/// Like [`compute`], but streams the decimal digits to `path` instead of
/// materialising the full string (the in-memory form is ~1 GB at 1B
/// digits). Truncates to `digits + 1` bytes, dropping the guard digits.
/// Returns `(bytes_written, prefix, timings)`.
pub fn compute_stream(
    digits: usize,
    path: &std::path::Path,
    prefix_cap: usize,
) -> std::io::Result<(usize, String, GmpTimings)> {
    let (pi, mut timings) = compute_pi_rug(digits);
    crate::search::trim_allocator();

    let t_convert = Instant::now();
    let limbs = pi.to_digits::<u64>(Order::Lsf);
    drop(pi);
    let natural = Natural::from_owned_limbs_asc(limbs);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(path)?;
    let mut sink = crate::radix::CountingSink::new(file, prefix_cap);
    let written = crate::radix::write_decimal_to(natural, &mut sink)?;
    let prefix = String::from_utf8_lossy(sink.prefix()).to_string();
    drop(sink);
    timings.convert = t_convert.elapsed().as_secs_f64();

    let f = std::fs::File::options().write(true).open(path)?;
    f.set_len((digits + 1) as u64)?;
    Ok((written.min(digits + 1), prefix, timings))
}
