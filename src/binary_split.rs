use crate::arithmetic::{
    combine_final_owned, combine_final_par, combine_owned, combine_par, leaf_block, SplitNode,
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

fn split(a: u64, b: u64, need_p: bool) -> SplitNode {
    let len = b - a;
    if len <= LEAF_BLOCK {
        return leaf_block(a, b);
    }
    let mid = a + len / 2;
    let (left, right) = if len <= 2048 {
        (split(a, mid, true), split(mid, b, need_p))
    } else {
        rayon::join(
            || split(a, mid, true),
            || split(mid, b, need_p),
        )
    };

    if need_p {
        if len > 32768 {
            combine_par(&left, &right)
        } else {
            combine_owned(left, right)
        }
    } else if len > 32768 {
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
