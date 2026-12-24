//! Record the system calls and timing of a traced command

use super::error::{Result, ValidateError};
use super::golden_trace::{SyscallTimingStats, TimingStats, TraceSyscallEntry};
use crate::filter::SyscallFilter;
use crate::tracer::{trace_command, TracerConfig, VisualizerEvent};
use std::collections::HashMap;

/// What one run of a command did
#[derive(Debug, Clone, Default)]
pub struct CapturedTrace {
    /// System calls of the main thread, in order
    pub syscalls: Vec<TraceSyscallEntry>,
    /// Timing per system call
    pub timing: TimingStats,
}

/// Run a command under the tracer and record its system calls.
///
/// Only the main thread is recorded. A call that never returns (`exit_group`)
/// is not part of the record.
pub fn capture_trace(command: &[String]) -> Result<CapturedTrace> {
    let (sender, receiver) = std::sync::mpsc::channel();
    let config = TracerConfig {
        timing_mode: true,
        statistics_mode: true,
        filter: SyscallFilter::all(),
        visualizer_sink: Some(sender),
        ..TracerConfig::default()
    };
    trace_command(command, config).map_err(|e| ValidateError::TraceCaptureError(e.to_string()))?;

    let syscalls: Vec<TraceSyscallEntry> = receiver.try_iter().map(entry_from_event).collect();
    let timing = timing_stats(&syscalls);
    Ok(CapturedTrace { syscalls, timing })
}

/// The tracer reports no timestamp, so `timestamp_ns` stays 0.
fn entry_from_event(event: VisualizerEvent) -> TraceSyscallEntry {
    TraceSyscallEntry {
        timestamp_ns: 0,
        syscall_nr: event.syscall_nr as u32,
        duration_ns: event.duration_us.saturating_mul(1000),
        return_value: event.result,
        args: Vec::new(),
        string_args: Vec::new(),
    }
}

/// Name of a system call, or `syscall_N` when the table has no name for it
pub(super) fn syscall_label(number: u32) -> String {
    match crate::syscalls::syscall_name(i64::from(number)) {
        "unknown" => format!("syscall_{number}"),
        name => name.to_string(),
    }
}

/// Summarise durations per system call
fn timing_stats(syscalls: &[TraceSyscallEntry]) -> TimingStats {
    let mut durations: HashMap<String, Vec<u64>> = HashMap::new();
    for entry in syscalls {
        durations.entry(syscall_label(entry.syscall_nr)).or_default().push(entry.duration_ns);
    }
    TimingStats {
        total_duration_ns: syscalls.iter().map(|entry| entry.duration_ns).sum(),
        syscall_count: syscalls.len() as u64,
        by_syscall: durations.into_iter().map(|(name, d)| (name, summarise(d))).collect(),
    }
}

/// `durations` holds at least one value: a key exists only once a call was seen.
fn summarise(mut durations: Vec<u64>) -> SyscallTimingStats {
    durations.sort_unstable();
    let count = durations.len();
    let total_ns: u64 = durations.iter().sum();
    let mean = total_ns as f64 / count as f64;
    let variance = durations.iter().map(|&d| (d as f64 - mean).powi(2)).sum::<f64>() / count as f64;
    let percentile = |p: usize| durations[(count * p).div_ceil(100).max(1) - 1];
    SyscallTimingStats {
        count: count as u64,
        total_ns,
        mean_ns: total_ns / count as u64,
        std_ns: variance.sqrt() as u64,
        min_ns: durations[0],
        max_ns: durations[count - 1],
        p50_ns: percentile(50),
        p95_ns: percentile(95),
        p99_ns: percentile(99),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_real_command_is_recorded() {
        let trace = capture_trace(&["true".to_string()]).expect("trace");
        assert!(!trace.syscalls.is_empty());
        assert_eq!(trace.timing.syscall_count, trace.syscalls.len() as u64);
        assert_eq!(
            trace.timing.by_syscall.values().map(|s| s.count).sum::<u64>(),
            trace.timing.syscall_count
        );
    }

    #[test]
    fn an_empty_command_is_an_error() {
        let error = capture_trace(&[]).expect_err("nothing to run");
        assert!(matches!(error, ValidateError::TraceCaptureError(_)));
    }

    #[test]
    fn a_call_without_a_name_keeps_its_number() {
        assert_eq!(syscall_label(99_999), "syscall_99999");
        assert_eq!(syscall_label(nix::libc::SYS_read as u32), "read");
    }

    #[test]
    fn summary_matches_hand_computed_values() {
        let stats = summarise(vec![4000, 2000, 6000, 8000]);
        assert_eq!((stats.count, stats.total_ns, stats.mean_ns), (4, 20_000, 5000));
        assert_eq!((stats.min_ns, stats.max_ns), (2000, 8000));
        assert_eq!((stats.p50_ns, stats.p95_ns, stats.p99_ns), (4000, 8000, 8000));
        assert_eq!(stats.std_ns, 2236);
    }
}
