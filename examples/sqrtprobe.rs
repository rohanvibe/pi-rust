use malachite::base::num::arithmetic::traits::{FloorSqrt, Pow};
use malachite::natural::Natural;
use std::time::Instant;

fn rss() -> (f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let mut r = 0.0;
    let mut h = 0.0;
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
    let digits: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse().unwrap())
        .unwrap_or(133_000_000);
    let p = digits + 10;
    println!("precision={p} start rss/hwm={:?}", rss());

    let t = Instant::now();
    let ten = Natural::from(10u32).pow(2 * p as u64);
    println!(
        "after pow: {:.2}s rss/hwm={:?} bits={}",
        t.elapsed().as_secs_f64(),
        rss(),
        malachite::base::num::logic::traits::SignificantBits::significant_bits(&ten)
    );

    let t = Instant::now();
    let target = Natural::from(10005u32) * ten;
    println!("after *10005: {:.2}s rss/hwm={:?}", t.elapsed().as_secs_f64(), rss());

    let t = Instant::now();
    let s = target.floor_sqrt();
    println!(
        "after isqrt: {:.2}s rss/hwm={:?} bits={}",
        t.elapsed().as_secs_f64(),
        rss(),
        malachite::base::num::logic::traits::SignificantBits::significant_bits(&s)
    );
}
