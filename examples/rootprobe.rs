#[path = "../src/arithmetic.rs"]
mod arithmetic;

use arithmetic::{combine_final_par, combine_par, SplitNode};
use malachite::integer::Integer;
use malachite::natural::Natural;
use std::time::Instant;

fn rand_natural(limbs: usize, seed: u64) -> Natural {
    let mut state = seed;
    let mut xs = Vec::with_capacity(limbs);
    for _ in 0..limbs {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        xs.push(state);
    }
    Natural::from_limbs_asc(&xs)
}

fn rss_hwm() -> (f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let (mut r, mut h) = (0.0, 0.0);
    for line in s.lines() {
        if line.starts_with("VmRSS:") {
            r = line.split_whitespace().nth(1).unwrap().parse::<f64>().unwrap() / 1024.0;
        } else if line.starts_with("VmHWM:") {
            h = line.split_whitespace().nth(1).unwrap().parse::<f64>().unwrap() / 1024.0;
        }
    }
    (r, h)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let digits: usize = args.first().map(|s| s.parse().unwrap()).unwrap_or(66_500_000);
    let workers: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(3);
    let need_p: bool = args.get(2).map(|s| s == "p").unwrap_or(false);
    let limbs = ((digits as f64 * std::f64::consts::LOG2_10) as usize) / 64;
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build_global()
        .unwrap();
    println!("digits={digits} limbs={limbs} workers={workers} need_p={need_p}");

    let lp = rand_natural(limbs, 0x1111);
    let lq = rand_natural(limbs, 0x2222);
    let lt = Integer::from(rand_natural(limbs, 0x3333));
    let rp = rand_natural(limbs, 0x4444);
    let rq = rand_natural(limbs, 0x5555);
    let rt = Integer::from(rand_natural(limbs, 0x6666));
    let left = SplitNode { p: lp, q: lq, t: lt };
    let right = SplitNode { p: rp, q: rq, t: rt };
    println!("before: rss/hwm={:?}", rss_hwm());

    let t = Instant::now();
    let n = if need_p {
        combine_par(&left, &right)
    } else {
        combine_final_par(&left, &right)
    };
    println!(
        "combine: {:.3}s rss/hwm={:?} qbits={}",
        t.elapsed().as_secs_f64(),
        rss_hwm(),
        malachite::base::num::logic::traits::SignificantBits::significant_bits(&n.q)
    );
}
