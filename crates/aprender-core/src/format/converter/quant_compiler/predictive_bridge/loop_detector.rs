//! 3-Channel Repetition Loop Detector (Boundary Law #16, Pillar XV `T15d`).

use std::collections::HashMap;

/// Result of the 3-channel repetition loop detector (Boundary Law #16).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopDetectionResult {
    /// `true` if a degenerate repetition loop was detected.
    pub is_loop: bool,
    /// Name of the first triggered detector channel, if any.
    pub channel: Option<String>,
}

fn has_16gram_repeat(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 19 {
        return false;
    }
    let mut counts: HashMap<&[&str], usize> = HashMap::new();
    for window in words.windows(16) {
        let c = counts.entry(window).or_insert(0);
        *c += 1;
        if *c >= 4 {
            return true;
        }
    }
    false
}

fn find_tail_motif_span(text: &str) -> Option<usize> {
    let tail_chars: Vec<char> = text.chars().collect();
    let tail_start = tail_chars.len().saturating_sub(1500);
    let tail_str: String = tail_chars[tail_start..].iter().collect();
    let tail_len = tail_chars.len() - tail_start;
    for span in [24usize, 40, 64, 96] {
        if tail_len >= span * 6 {
            let pat: String = tail_chars[tail_chars.len() - span..].iter().collect();
            if !pat.trim().is_empty() && tail_str.matches(&pat).count() >= 6 {
                return Some(span);
            }
        }
    }
    None
}

fn has_line_repeat(text: &str) -> bool {
    let mut line_counts: HashMap<&str, usize> = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 16 {
            let c = line_counts.entry(trimmed).or_insert(0);
            *c += 1;
            if *c >= 8 {
                return true;
            }
        }
    }
    false
}

fn has_long_punctuation_run(text: &str, min_run: usize) -> bool {
    let mut prev: Option<char> = None;
    let mut run: usize = 0;
    for ch in text.chars() {
        if matches!(ch, '?' | '!' | '.') {
            if prev == Some(ch) {
                run += 1;
            } else {
                prev = Some(ch);
                run = 1;
            }
            if run >= min_run {
                return true;
            }
        } else {
            prev = None;
            run = 0;
        }
    }
    false
}

fn extract_signed_integers(text: &str) -> Vec<i64> {
    let mut nums: Vec<i64> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let neg = bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        if !(bytes[i].is_ascii_digit() || neg) {
            i += 1;
            continue;
        }
        let start = i;
        i += usize::from(neg);
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if let Ok(val) = text[start..i].parse::<i64>() {
            nums.push(val);
        }
    }
    nums
}

fn has_arithmetic_spiral(text: &str, min_len: usize) -> bool {
    if min_len < 3 {
        return false;
    }
    let nums = extract_signed_integers(text);
    if nums.len() < min_len {
        return false;
    }

    let mut run_len = 2usize;
    let mut prev_step = nums[1].saturating_sub(nums[0]);
    for idx in 2..nums.len() {
        let step = nums[idx].saturating_sub(nums[idx - 1]);
        if step != 0 && step == prev_step {
            run_len += 1;
            if run_len >= min_len {
                return true;
            }
        } else {
            prev_step = step;
            run_len = 2;
        }
    }
    false
}

/// Detect degenerate repetition loops across 3 orthogonal channels (Boundary Law #16):
/// 16-gram repeats, punctuation/tail motifs, and monotonic arithmetic spirals / line repeats.
#[must_use]
pub fn detect_repetition_loop(text: &str) -> LoopDetectionResult {
    let hit = |ch: String| LoopDetectionResult {
        is_loop: true,
        channel: Some(ch),
    };
    if text.is_empty() {
        return LoopDetectionResult {
            is_loop: false,
            channel: None,
        };
    }
    if has_16gram_repeat(text) {
        return hit("16gram_x4".to_string());
    }
    if text.matches("???").count() >= 6 || has_long_punctuation_run(text, 12) {
        return hit("punctuation_motif".to_string());
    }
    if let Some(span) = find_tail_motif_span(text) {
        return hit(format!("tail_motif_{span}"));
    }
    if has_arithmetic_spiral(text, 10) {
        return hit("arithmetic_spiral".to_string());
    }
    if has_line_repeat(text) {
        return hit("line_repeat_x8".to_string());
    }
    LoopDetectionResult {
        is_loop: false,
        channel: None,
    }
}
