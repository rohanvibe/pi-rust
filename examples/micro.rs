use malachite::base::num::arithmetic::traits::FloorSqrt;
use malachite::base::num::logic::traits::SignificantBits;
use malachite::natural::Natural;
use std::time::Instant;

fn rand_natural(limbs: usize) -> Natural {
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut xs = Vec::with_capacity(limbs);
    for _ in 0..limbs {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        xs.push(state);
    }
    Natural::from_limbs_asc(&xs)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let digits: usize = args.first().map(|s| s.parse().unwrap()).unwrap_or(25_000_000);
    let bits = (digits as f64 * std::f64::consts::LOG2_10) as usize;
    let limbs = bits / 64;
    println!("digits={digits} bits={bits} limbs={limbs}");

    let a = rand_natural(limbs);
    let b = rand_natural(limbs);

    let t = Instant::now();
    let p = &a * &b;
    println!("mul({limbs},{limbs}): {:.3}s  bits={}", t.elapsed().as_secs_f64(), p.significant_bits());

    let t = Instant::now();
    let q = &p / &b;
    println!("div(2N,N): {:.3}s  bits={}", t.elapsed().as_secs_f64(), q.significant_bits());

    let t = Instant::now();
    let s = p.clone().floor_sqrt();
    println!("isqrt(2N): {:.3}s  bits={}", t.elapsed().as_secs_f64(), s.significant_bits());

    let t = Instant::now();
    let str = p.to_string();
    println!("to_string(2N): {:.3}s  len={}", t.elapsed().as_secs_f64(), str.len());
}
