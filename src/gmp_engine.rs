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
        (p, q, tq + pt)
    } else {
        let p = if need_p {
            (&lp * &rp).complete()
        } else {
            Integer::from(1)
        };
        let q = (&lq * &rq).complete();
        let tq = (&lt * &rq).complete();
        let pt = (&lp * &rt).complete();
        (p, q, tq + pt)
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

fn split(a: u64, b: u64, need_p: bool) -> Node {
    let block = leaf_block_size();
    if b - a <= block {
        return leaf_block(a, b);
    }
    let mid = a + (b - a) / 2;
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

pub fn compute(digits: usize) -> (String, GmpTimings) {
    let terms = ((digits as f64) / 14.181647462725477).ceil() as u64 + 1;
    let precision = digits + 20;

    let t_split = Instant::now();
    let tree = split(0, terms, false);
    let split_sec = t_split.elapsed().as_secs_f64();

    let t_sqrt = Instant::now();
    let mut ten = Integer::from(10);
    ten = ten.pow((2 * precision) as u32);
    ten *= 10_005;
    let sqrt = ten.sqrt();
    let sqrt_sec = t_sqrt.elapsed().as_secs_f64();

    let t_div = Instant::now();
    let numerator = Integer::from(D) * sqrt * tree.q;
    let pi = numerator / tree.t;
    let divide_sec = t_div.elapsed().as_secs_f64();

    let t_convert = Instant::now();
    // GMP and Malachite both use base-2 limbs internally. Transfer the limbs
    // directly so Malachite's faster decimal formatter can handle output.
    let limbs = pi.to_digits::<u64>(Order::Lsf);
    let natural = Natural::from_owned_limbs_asc(limbs);
    let decimal = crate::radix::to_decimal_string(&natural);
    let convert_sec = t_convert.elapsed().as_secs_f64();

    (
        decimal,
        GmpTimings {
            split: split_sec,
            sqrt: sqrt_sec,
            divide: divide_sec,
            convert: convert_sec,
            iterations: terms,
        },
    )
}
