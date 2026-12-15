use crate::arithmetic::{
    combine_final_owned, combine_final_par, combine_owned, combine_par, leaf_block, load_node,
    spill_node, SplitNode,
};

/// Recursively builds the Chudnovsky tree.
///
/// `need_p` says whether this subtree's `P` is consumed by its parent. `T`
/// always needs the left child's `P`, so the left subtree is always built with
/// `need_p = true`. Only the right subtree can inherit `need_p = false`, which
/// skips `P` along the entire right spine of the tree.
/// Number of Chudnovsky terms folded into a single leaf block. Larger values
/// remove more small-multiplication / scheduling overhead from the bottom of
/// the tree; 256 is a good balance on this machine.
const LEAF_BLOCK: u64 = 256;

fn combine_dispatch(left: &SplitNode, right: &SplitNode, need_p: bool, len: u64) -> SplitNode {
    if need_p {
        if len > 32768 {
            combine_par(left, right)
        } else {
            combine_owned(left.clone(), right.clone())
        }
    } else if len > 32768 {
        combine_final_par(left, right)
    } else {
        combine_final_owned(left.clone(), right.clone())
    }
}

/// Subtrees covering at least this many terms spill their left child to a
/// temporary file while the right child is computed (see `split`), and
/// merge sequentially instead of in parallel. The default (14M terms)
/// engages at the root only for runs of ≈200M+ output digits — below that
/// the fast parallel path is untouched. Deeper levels spill only on
/// proportionally larger runs, so both the RAM saving and the runtime
/// cost grow with problem size, where the trade is worth it. Override
/// with `PI_SPILL_TERMS`.
pub(crate) fn spill_min_terms() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PI_SPILL_TERMS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or(14_000_000)
    })
}

pub(crate) fn spill_path() -> std::path::PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "pi_engine_spill_{}_{}.bin",
        std::process::id(),
        n
    ))
}

fn split(a: u64, b: u64, need_p: bool) -> SplitNode {
    let len = b - a;
    if len <= LEAF_BLOCK {
        return leaf_block(a, b);
    }
    let mid = a + len / 2;

    // Huge-subtree path: compute the left child, spill its limbs to a
    // temporary file, and free them while the right child is built. The
    // merge then runs sequentially (one product and one multiplication
    // scratch live at a time, operands freed as consumed) instead of the
    // parallel combine, whose live products and concurrent FFT scratches
    // set the peak RSS at billion-digit scale. Disk traffic is a few
    // subtree-sized writes — seconds against minutes of arithmetic at
    // these sizes. If the spill write fails, fall through to the normal
    // in-memory path with the left child still resident.
    if len >= spill_min_terms() {
        let left = split(a, mid, true);
        let path = spill_path();
        if spill_node(&left, &path).is_ok() {
            drop(left);
            let right = split(mid, b, need_p);
            let left = load_node(&path).expect("spill reload failed (disk error)");
            let _ = std::fs::remove_file(&path);
            return if need_p {
                combine_owned(left, right)
            } else {
                combine_final_owned(left, right)
            };
        }
        let right = split(mid, b, need_p);
        return combine_dispatch(&left, &right, need_p, len);
    }

    let (left, right) = if len <= 2048 {
        (split(a, mid, true), split(mid, b, need_p))
    } else {
        rayon::join(
            || split(a, mid, true),
            || split(mid, b, need_p),
        )
    };

    combine_dispatch(&left, &right, need_p, len)
}

/// Builds the full tree, including every `P`.
pub fn binary_split_range(a: u64, b: u64) -> SplitNode {
    split(a, b, true)
}

/// Builds the final tree while skipping `P` on the right spine.
///
/// `compute_pi` only reads the root `Q` and `T`. `T` depends on the left
/// child's `P` at every combine, but the right child's `P` is only needed to
/// form the parent's `P`. Therefore, when the root `P` is not needed, the
/// right child's `P` is not needed either — recursively, all the way down the
/// right spine.
pub fn binary_split_range_no_p(a: u64, b: u64) -> SplitNode {
    split(a, b, false)
}
