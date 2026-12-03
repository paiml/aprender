//! Std-only RFC 3339 UTC timestamps, replacing the former `chrono` dependency
//! (RUSTSEC-2026-0543, rmedia#3184).
//!
//! [`format_rfc3339_utc`] is byte-identical to the former
//! `chrono::Utc::now().to_rfc3339()`: `YYYY-MM-DDTHH:MM:SS[.fff[fff[fff]]]+00:00`,
//! fractional digits only as needed, in groups of 3.

use std::time::{SystemTime, UNIX_EPOCH};

/// Format a UTC instant given as seconds since the Unix epoch plus nanoseconds.
#[cfg(any(feature = "llm", feature = "llm-types", test))]
#[must_use]
pub fn format_rfc3339_utc(secs: i64, nanos: u32) -> String {
    let (y, m, d, tod) = civil_from_secs(secs);
    let frac = if nanos == 0 {
        String::new()
    } else if nanos % 1_000_000 == 0 {
        format!(".{:03}", nanos / 1_000_000)
    } else if nanos % 1_000 == 0 {
        format!(".{:06}", nanos / 1_000)
    } else {
        format!(".{nanos:09}")
    };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}{frac}+00:00",
        tod / 3_600,
        tod % 3_600 / 60,
        tod % 60
    )
}

/// Format a UTC instant as `YYYY-MM-DDTHH:MM:SS.mmmZ` (always milliseconds).
#[must_use]
pub fn format_utc_millis_z(secs: i64, nanos: u32) -> String {
    let (y, m, d, tod) = civil_from_secs(secs);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z",
        tod / 3_600,
        tod % 3_600 / 60,
        tod % 60,
        nanos / 1_000_000
    )
}

/// Current UTC time as RFC 3339 (`+00:00` offset, fractional seconds as needed).
#[cfg(any(feature = "llm", feature = "llm-types", test))]
#[must_use]
pub fn now_rfc3339() -> String {
    let (secs, nanos) = now_parts();
    format_rfc3339_utc(secs, nanos)
}

/// Current UTC time as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
#[must_use]
pub fn now_utc_millis_z() -> String {
    let (secs, nanos) = now_parts();
    format_utc_millis_z(secs, nanos)
}

/// Seconds and nanoseconds since the Unix epoch, from the system clock.
#[must_use]
pub fn now_parts() -> (i64, u32) {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => (
            i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
            d.subsec_nanos(),
        ),
        Err(e) => {
            // Before the epoch: split into whole seconds and a non-negative nanos part.
            let d = e.duration();
            let (s, n) = (
                i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
                d.subsec_nanos(),
            );
            if n == 0 {
                (-s, 0)
            } else {
                (-s - 1, 1_000_000_000 - n)
            }
        }
    }
}

/// Civil date and seconds-of-day for a Unix timestamp (Howard Hinnant's algorithm).
fn civil_from_secs(secs: i64) -> (i64, i64, i64, i64) {
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d, tod)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_and_known_instants() {
        assert_eq!(format_rfc3339_utc(0, 0), "1970-01-01T00:00:00+00:00");
        assert_eq!(
            format_rfc3339_utc(1_700_000_000, 0),
            "2023-11-14T22:13:20+00:00"
        );
        assert_eq!(
            format_rfc3339_utc(951_782_400, 0),
            "2000-02-29T00:00:00+00:00"
        );
    }

    #[test]
    fn fractional_digits_in_groups_of_three() {
        assert_eq!(
            format_rfc3339_utc(0, 5_000_000),
            "1970-01-01T00:00:00.005+00:00"
        );
        assert_eq!(
            format_rfc3339_utc(0, 5_000),
            "1970-01-01T00:00:00.000005+00:00"
        );
        assert_eq!(
            format_rfc3339_utc(0, 5),
            "1970-01-01T00:00:00.000000005+00:00"
        );
    }

    #[test]
    fn utc_millis_shape() {
        assert_eq!(format_utc_millis_z(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            format_utc_millis_z(1_700_000_000, 123_456_789),
            "2023-11-14T22:13:20.123Z"
        );
    }

    #[test]
    fn negative_seconds_before_epoch() {
        assert_eq!(format_rfc3339_utc(-1, 0), "1969-12-31T23:59:59+00:00");
    }

    #[test]
    fn now_is_well_formed() {
        let s = now_rfc3339();
        assert!(s.ends_with("+00:00"), "{s}");
        assert_eq!(&s[4..5], "-");
        let z = now_utc_millis_z();
        assert!(z.ends_with('Z') && z.len() == 24, "{z}");
    }
}
