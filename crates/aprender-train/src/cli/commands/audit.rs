//! Audit command implementation

use crate::cli::logging::log;
use crate::cli::LogLevel;
use crate::config::{AuditArgs, AuditType, OutputFormat};

/// Run bias audit: demographic parity ratio and equalized odds.
pub fn run_audit(args: AuditArgs, level: LogLevel) -> Result<(), String> {
    log(level, LogLevel::Normal, &format!("Auditing: {}", args.input.display()));

    if !args.input.exists() {
        return Err(format!("File not found: {}", args.input.display()));
    }

    log(level, LogLevel::Normal, &format!("  Audit type: {}", args.audit_type));
    log(level, LogLevel::Normal, &format!("  Threshold: {}", args.threshold));

    if let Some(attr) = &args.protected_attr {
        log(level, LogLevel::Normal, &format!("  Protected attribute: {attr}"));
    }

    match args.audit_type {
        // The input is never read, so a metric or PASS would be fabricated. Refuse instead (#7704).
        AuditType::Bias => {
            return Err("bias audit is not implemented: the input is not read".to_string())
        }
        AuditType::Fairness => {
            return Err("fairness audit is not implemented: the input is not read".to_string())
        }
        // The input is never scanned, so a PASS would be fabricated. Refuse instead (#7703).
        AuditType::Privacy => {
            return Err("privacy audit is not implemented: the input is not scanned".to_string())
        }
        AuditType::Security => {
            return Err("security audit is not implemented: the input is not scanned".to_string())
        }
    }

    Ok(())
}
