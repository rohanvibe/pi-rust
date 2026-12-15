use malachite::base::num::logic::traits::SignificantBits;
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

fn rss_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    for line in s.lines() {
        if line.starts_with("VmRSS:") || line.starts_with("VmHWM:") {
            let kb: f64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
            if line.starts_with("VmRSS:") {
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn hwm_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    for line in s.lines() {
        if line.starts_with("VmHWM:") {
            let kb: f64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
            return kb / 1024.0;
        }
    }
    0.0
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let digits: usize = args.first().map(|s| s.parse().unwrap()).unwrap_or(66_000_000);
    let nthreads: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(1);
    let bits = (digits as f64 * std::f64::consts::LOG2_10) as usize;
    let limbs = bits / 64;
    println!("digits={digits} limbs={limbs} threads={nthreads}");

    let pairs: Vec<(Natural, Natural)> = (0..nthreads)
        .map(|i| {
            (
                rand_natural(limbs, 0x9E3779B97F4A7C15 ^ (i as u64 + 1)),
                rand_natural(limbs, 0xD1B54A32D192ED03 ^ (i as u64 + 1)),
            )
        })
        .collect();
    println!("after inputs: rss={:.0}MB hwm={:.0}MB", rss_mb(), hwm_mb());

    let t = Instant::now();
    let handles: Vec<_> = pairs
        .into_iter()
        .map(|(a, b)| {
            std::thread::spawn(move || {
                let p = &a * &b;
                p.significant_bits()
            })
        })
        .collect();
    let mut bits_out = Vec::new();
    for h in handles {
        bits_out.push(h.join().unwrap());
    }
    println!(
        "mul x{}: {:.3}s bits={:?} rss={:.0}MB hwm={:.0}MB",
        nthreads,
        t.elapsed().as_secs_f64(),
        bits_out,
        rss_mb(),
        hwm_mb()
    );
}
