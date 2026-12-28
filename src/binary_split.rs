use crate::arithmetic::{
    combine_final_owned, combine_final_par_owned, combine_owned, combine_par_owned, leaf_block,
    load_node, spill_node_owned, SplitNode,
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

fn combine_dispatch(left: SplitNode, right: SplitNode, need_p: bool, len: u64) -> SplitNode {
    if need_p {
        if len > 32768 {
            combine_par_owned(left, right)
        } else {
            combine_owned(left, right)
        }
    } else if len > 32768 {
        combine_final_par_owned(left, right)
    } else {
        combine_final_owned(left, right)
    }
}

/// Subtrees covering at least this many terms spill their left child to a
/// temporary file while the right child is computed (see `split`), and
/// merge sequentially instead of in parallel. The default
/// (70,513,671 terms = one billion output digits) engages only at runs of
/// ≈1B+ output digits — below that the fast parallel path is untouched,
/// so 800M runs use the same normal settings as 10M/50M runs. Deeper levels
/// spill only on proportionally larger runs, so both the RAM saving and the
/// runtime cost grow with problem size, where the trade is worth it. Override
/// with `PI_SPILL_TERMS`.
static IN_MEMORY_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_in_memory_only(enabled: bool) {
    IN_MEMORY_ONLY.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn in_memory_only() -> bool {
    IN_MEMORY_ONLY.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn spill_min_terms() -> u64 {
    if IN_MEMORY_ONLY.load(std::sync::atomic::Ordering::Relaxed) {
        return u64::MAX;
    }
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PI_SPILL_TERMS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or(70_513_671)
    })
}

/// Directory holding spill files. This must be a real disk filesystem:
/// spilling exists to trade RAM for disk, but `/tmp` is tmpfs (RAM-backed)
/// on many systems — there the "spilled" subtree stays resident in memory
/// (and counts against the cgroup limit), defeating the spill and, at
/// billion-digit scale, filling small tmpfs mounts outright. Default: a
/// `.pi_spill` directory next to the output file (`PI_OUTPUT`'s directory)
/// or in the working directory; override with `PI_SPILL_DIR`. Falls back
/// to the system temp dir only if the directory cannot be created.
fn spill_dir() -> std::path::PathBuf {
    static DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let base = std::env::var_os("PI_SPILL_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("PI_OUTPUT").map(|o| {
                    std::path::Path::new(&o)
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .map(|p| p.to_path_buf())
                        .unwrap_or_else(|| std::path::PathBuf::from("."))
                })
            })
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        let dir = base.join(".pi_spill");
        if std::fs::create_dir_all(&dir).is_ok() {
            dir
        } else {
            std::env::temp_dir()
        }
    })
    .clone()
}

pub(crate) fn spill_path() -> std::path::PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    spill_dir().join(format!(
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
        match spill_node_owned(left, &path) {
            Ok(()) => {
                let right = split(mid, b, need_p);
                let left = load_node(&path).expect("spill reload failed (disk error)");
                let _ = std::fs::remove_file(&path);
                return if need_p {
                    combine_owned(left, right)
                } else {
                    combine_final_owned(left, right)
                };
            }
            Err(left) => {
                // Spill failed; the left child was handed back intact.
                let right = split(mid, b, need_p);
                return combine_dispatch(left, right, need_p, len);
            }
        }
    }

    let (left, right) = if len <= 2048 {
        (split(a, mid, true), split(mid, b, need_p))
    } else {
        rayon::join(
            || split(a, mid, true),
            || split(mid, b, need_p),
        )
    };

    combine_dispatch(left, right, need_p, len)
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
#[allow(dead_code)]
pub fn binary_split_range_no_p(a: u64, b: u64) -> SplitNode {
    let (mut node, q_pow2) = binary_split_range_no_p_pow2(a, b);
    if q_pow2 > 0 {
        node.q <<= q_pow2;
    }
    node
}

/// Same as [`binary_split_range_no_p`], but returns `(node, q_pow2)` with
/// powers of 2 kept factored out of `node.q` (true `Q = node.q << q_pow2`).
/// Uses prime-factor cancellation automatically below the disk-spill threshold.
pub fn binary_split_range_no_p_pow2(a: u64, b: u64) -> (SplitNode, u64) {
    let len = b.saturating_sub(a);
    let use_gcd = std::env::var_os("PI_NO_GCD").is_none()
        && len >= 4_096
        && len < spill_min_terms();
    if use_gcd {
        crate::binary_split_gcd::binary_split_range_no_p_pow2(a, b)
    } else {
        (split(a, b, false), 0)
    }
}
