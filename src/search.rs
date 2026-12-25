use std::fs;

pub fn parse_suffix_number(input: &str) -> Option<u64> {
    let clean = input.trim().replace('_', "").replace(',', "");
    if clean.is_empty() {
        return None;
    }

    let mut split_idx = clean.len();
    for (i, c) in clean.char_indices() {
        if !c.is_ascii_digit() && c != '.' {
            split_idx = i;
            break;
        }
    }

    let (num_part, suffix_part) = clean.split_at(split_idx);
    let val: f64 = num_part.parse().ok()?;
    let suffix = suffix_part.trim().to_lowercase();

    let multiplier: f64 = match suffix.as_str() {
        "" => 1.0,
        "k" => 1e3,
        "m" => 1e6,
        "b" => 1e9,
        "t" => 1e12,
        "qa" | "q" => 1e15,
        _ => return None,
    };

    Some((val * multiplier).round() as u64)
}

pub fn format_suffix(num: u64) -> String {
    let f = num as f64;
    let abbrev = if f >= 1e15 {
        format_trimmed(f / 1e15, "Qa")
    } else if f >= 1e12 {
        format_trimmed(f / 1e12, "T")
    } else if f >= 1e9 {
        format_trimmed(f / 1e9, "B")
    } else if f >= 1e6 {
        format_trimmed(f / 1e6, "M")
    } else if f >= 1e3 {
        format_trimmed(f / 1e3, "K")
    } else {
        num.to_string()
    };

    let formatted_int = format_with_commas(num);
    format!("{} [{}]", abbrev, formatted_int)
}

fn format_trimmed(val: f64, unit: &str) -> String {
    let s = format!("{:.2}", val);
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    format!("{}{}", trimmed, unit)
}

pub fn format_with_commas(num: u64) -> String {
    let s = num.to_string();
    let mut result = String::new();
    let len = s.len();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }
    result
}

/// Zero-copy pattern search within raw Pi digits string.
/// Returns the 1-based decimal position if found within the digit limit.
pub fn search_pattern(raw: &str, target: &str, limit: usize) -> Option<usize> {
    search_pattern_from(raw, target, limit, 0)
}

/// Searches only starts at or after `previous_limit`'s overlap window.
/// `previous_limit` is the last decimal position searched by the prior chunk.
pub fn search_pattern_from(
    raw: &str,
    target: &str,
    limit: usize,
    previous_limit: usize,
) -> Option<usize> {
    if raw.len() <= 1 || target.is_empty() {
        return None;
    }
    // Keep enough overlap to find a match that crosses the previous chunk edge.
    let start = if previous_limit == 0 {
        1
    } else {
        previous_limit
            .saturating_sub(target.len().saturating_sub(1))
            .saturating_add(1)
            .max(1)
    };
    let max_search_bound = std::cmp::min(raw.len(), limit + target.len());
    if start >= max_search_bound {
        return None;
    }
    raw[start..max_search_bound]
        .find(target)
        .map(|idx| idx + start)
}

/// Formats the surrounding context of a found pattern.
pub fn format_surrounding(raw: &str, pos: usize, target: &str) -> String {
    let start = if pos > 5 { pos - 5 } else { 1 };
    let end = std::cmp::min(raw.len(), pos + target.len() + 15);
    let prefix = &raw[start..pos];
    let matched = &raw[pos..pos + target.len()];
    let suffix = &raw[pos + target.len()..end];
    format!("...{}[{}]{}...", prefix, matched, suffix)
}

/// Whether verbose memory/profile tracing was requested via `PI_MEM_TRACE`.
/// All `[mem]`/`[profile]` diagnostic lines are hidden unless this is set.
pub fn mem_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("PI_MEM_TRACE").is_some())
}

/// Reads the high-water mark resident memory from /proc/self/status (Linux).
pub fn get_peak_rss_mb() -> f64 {
    if let Ok(content) = fs::read_to_string("/proc/self/status") {
        for line in content.lines() {
            if line.starts_with("VmHWM:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(kb) = parts[1].parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}


/// Configures the glibc allocator for this workload's large, short-lived
/// buffers. Call once at startup, before creating the rayon thread pool or
/// performing any significant allocations:
///
/// - Cap arenas at 3 so parallel split multiplies do not retain hundreds of
///   MB of freed chunks in per-thread arenas (which `malloc_trim` cannot
///   release).
/// - Serve allocations >= 128 KiB directly via mmap so they are returned to
///   the OS as soon as they are freed, keeping the RSS high-water mark tied
///   to live data rather than allocator cache. This costs a little page-fault
///   time at large sizes, in exchange for a ~30-40% lower peak.
pub fn configure_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        const M_MMAP_THRESHOLD: i32 = -3;
        const M_ARENA_MAX: i32 = -8;
        let arenas = std::env::var("PI_ARENA_MAX")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(3);
        let mmap_kb = std::env::var("PI_MMAP_THRESHOLD_KB")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|&v| v >= 0)
            .unwrap_or(128);
        let _ = mallopt(M_ARENA_MAX, arenas);
        let _ = mallopt(M_MMAP_THRESHOLD, mmap_kb * 1024);
    }
}

/// Returns freed pages at the top of the main malloc arena to the OS
/// (Linux/glibc). After a stage that freed multi-hundred-MB blocks, this
/// drops the *current* RSS so those pages are not counted against the
/// process while the next stage allocates (the high-water mark is
/// unaffected, as it should be). Per-thread rayon arenas are not trimmed
/// by `malloc_trim`, but their large blocks go through mmap and are
/// already returned on free.
pub fn trim_allocator() {
    #[cfg(target_os = "linux")]
    unsafe {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        let _ = malloc_trim(0);
        if mem_trace() {
            print_malloc_info("after trim");
        }
    }
}

#[cfg(target_os = "linux")]
pub fn print_malloc_info(label: &str) {
    #[repr(C)]
    struct Mallinfo2 {
        arena: usize,
        ordblks: usize,
        smblks: usize,
        hblks: usize,
        hblkhd: usize,
        usmblks: usize,
        fsmblks: usize,
        uordblks: usize,
        fordblks: usize,
        keepcost: usize,
    }
    unsafe {
        extern "C" {
            fn mallinfo2() -> Mallinfo2;
        }
        let m = mallinfo2();
        eprintln!(
            "    [malloc {label}] rss={:.1} MB arena={:.1} uord={:.1} ford={:.1} hblkhd={:.1} keep={:.1}",
            get_current_rss_mb(),
            m.arena as f64 / 1048576.0,
            m.uordblks as f64 / 1048576.0,
            m.fordblks as f64 / 1048576.0,
            m.hblkhd as f64 / 1048576.0,
            m.keepcost as f64 / 1048576.0
        );
    }
}

pub fn get_current_rss_mb() -> f64 {
    if let Ok(content) = std::fs::read_to_string("/proc/self/status") {
        for line in content.lines() {
            if line.starts_with("VmRSS:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(kb) = parts[1].parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_search_pattern_basic() {
        // raw = "3" + "141592653589"
        let raw = "3141592653589";
        // '1' is at index 1 -> position 1
        assert_eq!(search_pattern(raw, "14159", 10), Some(1));
        // '926' is at index 5 (3.1415926...) -> position 5
        assert_eq!(search_pattern(raw, "926", 10), Some(5));
        // Not found
        assert_eq!(search_pattern(raw, "9999", 10), None);
    }

    #[test]
    fn test_format_surrounding() {
        let raw = "31415926535897932384626433832795";
        let text = format_surrounding(raw, 5, "9265");
        assert!(text.contains("[9265]"));
    }

    #[test]
    fn test_parse_suffix() {
        assert_eq!(parse_suffix_number("10M"), Some(10_000_000));
        assert_eq!(parse_suffix_number("500k"), Some(500_000));
        assert_eq!(parse_suffix_number("1.5B"), Some(1_500_000_000));
    }
}
