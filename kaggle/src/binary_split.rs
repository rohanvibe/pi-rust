use crate::arithmetic::{
    combine_final_owned, combine_final_par, combine_owned, combine_par, leaf_block, SplitNode,
};
use std::sync::OnceLock;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// Detect Kaggle `--kaggle` mode from the environment so we can pick
/// hardware-appropriate scheduling defaults.
fn kaggle_mode() -> bool {
    std::env::var_os("PI_KAGGLE").is_some()
        || std::env::var_os("KAGGLE_KERNEL_RUN_TYPE").is_some()
        || std::path::Path::new("/kaggle/working").is_dir()
}

/// Number of Chudnovsky terms folded into a single leaf block. Larger values
/// remove more small-multiplication / scheduling overhead from the bottom of
/// the tree. Defaults to 128 under `--kaggle` (fewer, bigger tasks), 64
/// otherwise. Tunable with `PI_LEAF_BLOCK`.
fn leaf_block_size() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        env_u64("PI_LEAF_BLOCK", if kaggle_mode() { 128 } else { 64 })
    })
}

/// Subtrees at or below this size are split sequentially. Lowering it exposes
/// more parallelism (useful on Kaggle's 96-core TPU VM) at the cost of more
/// rayon scheduling. Defaults to 512 under `--kaggle`, 2048 otherwise.
/// Override with `PI_PAR_MIN_TERMS`.
fn par_min_terms() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        env_u64("PI_PAR_MIN_TERMS", if kaggle_mode() { 512 } else { 2048 })
    })
}

/// Subtrees larger than this use the fully parallel combine. Defaults to
/// 16384 under `--kaggle` (more parallel combines on many-core machines),
/// 32768 otherwise. Override with `PI_PAR_COMBINE_TERMS`.
fn par_combine_terms() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        env_u64("PI_PAR_COMBINE_TERMS", if kaggle_mode() { 16384 } else { 32768 })
    })
}

/// Recursively builds the Chudnovsky tree.
///
/// `need_p` says whether this subtree's `P` is consumed by its parent. `T`
/// always needs the left child's `P`, so the left subtree is always built with
/// `need_p = true`. Only the right subtree can inherit `need_p = false`, which
/// skips `P` along the entire right spine of the tree.
fn split(a: u64, b: u64, need_p: bool) -> SplitNode {
    let len = b - a;
    let leaf = leaf_block_size();
    if len <= leaf {
        return leaf_block(a, b);
    }
    let mid = a + len / 2;
    let par_min = par_min_terms().max(leaf);
    let (left, right) = if len <= par_min {
        (split(a, mid, true), split(mid, b, need_p))
    } else {
        rayon::join(
            || split(a, mid, true),
            || split(mid, b, need_p),
        )
    };

    let par_combine = par_combine_terms();
    if need_p {
        if len > par_combine {
            combine_par(&left, &right)
        } else {
            combine_owned(left, right)
        }
    } else if len > par_combine {
        combine_final_par(&left, &right)
    } else {
        combine_final_owned(left, right)
    }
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
