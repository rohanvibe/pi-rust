#[path = "../src/arithmetic.rs"]
mod arithmetic;
#[path = "../src/binary_split_gcd.rs"]
mod binary_split_gcd;
#[path = "../src/binary_split.rs"]
mod binary_split;
#[path = "../src/search.rs"]
mod search;

use binary_split::binary_split_range_no_p;
use malachite::base::num::logic::traits::SignificantBits;
use std::time::Instant;

fn main() {
    let digits: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse().unwrap())
        .unwrap_or(10_000_000);
    let workers: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(3);
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build_global()
        .unwrap();
    let terms = ((digits as f64) / 14.181647462725477).ceil() as u64 + 1;
    println!("digits={digits} terms={terms}");
    let t = Instant::now();
    let tree = binary_split_range_no_p(0, terms);
    println!(
        "split {:.2}s p_bits={} q_bits={} t_bits={}  (q_digits~{})",
        t.elapsed().as_secs_f64(),
        tree.p.significant_bits(),
        tree.q.significant_bits(),
        tree.t.significant_bits(),
        tree.q.significant_bits() * 30103 / 100_000
    );
}
