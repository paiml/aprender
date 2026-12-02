//! Monitor command implementation

use crate::cli::logging::log;
use crate::cli::LogLevel;
use crate::config::MonitorArgs;

/// Drift monitoring is refused until it reads a real distribution from the input
/// and baseline. Before #7705 this computed PSI from two literal bucket vectors and
/// printed a drift status for any input.
pub fn run_monitor(args: MonitorArgs, level: LogLevel) -> Result<(), String> {
    log(level, LogLevel::Normal, &format!("Monitoring: {}", args.input.display()));

    // Check if file exists
    if !args.input.exists() {
        return Err(format!("File not found: {}", args.input.display()));
    }

    Err("drift monitoring is not implemented: no distribution is read from the input or baseline"
        .to_string())
}
