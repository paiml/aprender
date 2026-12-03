//! Std-only RFC 3339 UTC timestamps (PMAT-7191), byte-identical to the former
//! `chrono::Utc::now().to_rfc3339()`:
//! `YYYY-MM-DDTHH:MM:SS[.fff[fff[fff]]]+00:00`, fractional digits only as
//! needed, in groups of 3.
//!
//! Shared time helper for the chrono removal (issue #7191): unix seconds to
//! RFC 3339 with [`format_rfc3339_utc`], RFC 3339 back to unix seconds with
//! [`parse_rfc3339`]. No dependency beyond `std`.

/// Format a UTC instant (seconds since the Unix epoch plus nanoseconds).
pub fn format_rfc3339_utc(secs: i64, nanos: u32) -> String {
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    // Civil-from-days (Howard Hinnant), proleptic Gregorian.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let frac = if nanos == 0 {
        String::new()
    } else if nanos.is_multiple_of(1_000_000) {
        format!(".{:03}", nanos / 1_000_000)
    } else if nanos.is_multiple_of(1_000) {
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

/// Parse an RFC 3339 timestamp into `(unix seconds, nanoseconds)`.
///
/// Accepts `Z` or a `±HH:MM` offset, and optional fractional seconds (digits
/// past nanoseconds are truncated). Returns `None` for any malformed or
/// out-of-range field, including leap seconds (`:60`).
pub fn parse_rfc3339(s: &str) -> Option<(i64, u32)> {
    let b = s.as_bytes();
    let (y, mo, d) = parse_date(b)?;
    let (h, mi, se) = parse_time(b)?;
    let (nanos, end) = parse_fraction(b, 19)?;
    let offset = parse_offset(&b[end..])?;
    let days = days_from_civil(y, mo, d);
    Some((days * 86_400 + h * 3_600 + mi * 60 + se - offset, nanos))
}

/// `YYYY-MM-DD` at the start of `b`, range-checked for the month and day.
fn parse_date(b: &[u8]) -> Option<(i64, i64, i64)> {
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let (y, mo, d) = (digits(b, 0..4)?, digits(b, 5..7)?, digits(b, 8..10)?);
    let valid = (1..=12).contains(&mo) && (1..=days_in_month(y, mo)).contains(&d);
    valid.then_some((y, mo, d))
}

/// `Thh:mm:ss` at bytes 10..19 of `b`, range-checked.
fn parse_time(b: &[u8]) -> Option<(i64, i64, i64)> {
    if b.len() < 19 || b[10] != b'T' || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let (h, mi, se) = (digits(b, 11..13)?, digits(b, 14..16)?, digits(b, 17..19)?);
    let valid = h <= 23 && mi <= 59 && se <= 59;
    valid.then_some((h, mi, se))
}

/// Optional `.fff...` fraction at `start`. Returns the nanoseconds and the
/// index just past the fraction.
fn parse_fraction(b: &[u8], start: usize) -> Option<(u32, usize)> {
    if b.get(start) != Some(&b'.') {
        return Some((0, start));
    }
    let first = start + 1;
    let mut end = first;
    while end < b.len() && b[end].is_ascii_digit() {
        end += 1;
    }
    if end == first {
        return None;
    }
    // Only the first nine digits count; shorter fractions pad with zeros.
    let nanos = (0..9).fold(0_u32, |acc, k| {
        let digit = if first + k < end {
            u32::from(b[first + k] - b'0')
        } else {
            0
        };
        acc * 10 + digit
    });
    Some((nanos, end))
}

/// `Z`, or `±HH:MM` as seconds east of UTC. `rest` must end at the offset.
fn parse_offset(rest: &[u8]) -> Option<i64> {
    match rest {
        b"Z" => Some(0),
        [sign @ (b'+' | b'-'), _, _, b':', _, _] => {
            let (oh, om) = (digits(rest, 1..3)?, digits(rest, 4..6)?);
            if oh > 23 || om > 59 {
                return None;
            }
            let secs = oh * 3_600 + om * 60;
            Some(if *sign == b'-' { -secs } else { secs })
        }
        _ => None,
    }
}

/// Decimal value of the ASCII digits `b[r]`, or `None` if out of bounds or not all digits.
fn digits(b: &[u8], r: std::ops::Range<usize>) -> Option<i64> {
    let part = b.get(r)?;
    if part.is_empty() || !part.iter().all(u8::is_ascii_digit) {
        return None;
    }
    part.iter()
        .try_fold(0_i64, |acc, &c| Some(acc * 10 + i64::from(c - b'0')))
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        2 if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Days since 1970-01-01 for a proleptic Gregorian date (Howard Hinnant).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Current UTC time as RFC 3339.
pub fn now_rfc3339() -> String {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format_rfc3339_utc(
        i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
        d.subsec_nanos(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_rfc3339_utc_matches_chrono_output() {
        assert_eq!(format_rfc3339_utc(0, 0), "1970-01-01T00:00:00+00:00");
        assert_eq!(
            format_rfc3339_utc(951_782_400, 0),
            "2000-02-29T00:00:00+00:00"
        );
        assert_eq!(
            format_rfc3339_utc(1_700_000_000, 0),
            "2023-11-14T22:13:20+00:00"
        );
        assert_eq!(
            format_rfc3339_utc(4_102_444_800, 0),
            "2100-01-01T00:00:00+00:00"
        );
        assert_eq!(
            format_rfc3339_utc(4_107_542_400, 0),
            "2100-03-01T00:00:00+00:00"
        );
        assert_eq!(format_rfc3339_utc(-86_400, 0), "1969-12-31T00:00:00+00:00");
        assert_eq!(format_rfc3339_utc(-1, 0), "1969-12-31T23:59:59+00:00");
        assert_eq!(
            format_rfc3339_utc(1_700_000_000, 123_000_000),
            "2023-11-14T22:13:20.123+00:00"
        );
        assert_eq!(
            format_rfc3339_utc(1_700_000_000, 123_456_000),
            "2023-11-14T22:13:20.123456+00:00"
        );
        assert_eq!(
            format_rfc3339_utc(1_700_000_000, 123_456_789),
            "2023-11-14T22:13:20.123456789+00:00"
        );
    }

    #[test]
    fn round_trip_table() {
        // (unix seconds, nanos, RFC 3339 text)
        let table: &[(i64, u32, &str)] = &[
            (0, 0, "1970-01-01T00:00:00+00:00"),
            (-1, 0, "1969-12-31T23:59:59+00:00"),
            (-86_400, 0, "1969-12-31T00:00:00+00:00"),
            (-2_208_988_800, 0, "1900-01-01T00:00:00+00:00"),
            (951_782_400, 0, "2000-02-29T00:00:00+00:00"),
            (1_709_164_800, 0, "2024-02-29T00:00:00+00:00"),
            (1_709_251_199, 0, "2024-02-29T23:59:59+00:00"),
            (1_709_251_200, 0, "2024-03-01T00:00:00+00:00"),
            (4_107_542_400, 0, "2100-03-01T00:00:00+00:00"),
            (1_700_000_000, 0, "2023-11-14T22:13:20+00:00"),
            (1_700_000_000, 123_000_000, "2023-11-14T22:13:20.123+00:00"),
            (
                1_700_000_000,
                123_456_000,
                "2023-11-14T22:13:20.123456+00:00",
            ),
            (
                1_700_000_000,
                123_456_789,
                "2023-11-14T22:13:20.123456789+00:00",
            ),
        ];
        for &(secs, nanos, text) in table {
            assert_eq!(
                format_rfc3339_utc(secs, nanos),
                text,
                "format {secs} {nanos}"
            );
            assert_eq!(parse_rfc3339(text), Some((secs, nanos)), "parse {text}");
        }
    }

    #[test]
    fn parse_accepts_z_and_offsets() {
        // Negative offsets: local wall clock 17:13:20 at -05:00 is 22:13:20 UTC.
        assert_eq!(
            parse_rfc3339("2023-11-14T17:13:20-05:00"),
            Some((1_700_000_000, 0))
        );
        // Positive offsets: 23:43:20 at +01:30 is 22:13:20 UTC.
        assert_eq!(
            parse_rfc3339("2023-11-14T23:43:20+01:30"),
            Some((1_700_000_000, 0))
        );
        assert_eq!(
            parse_rfc3339("2023-11-14T22:13:20Z"),
            Some((1_700_000_000, 0))
        );
        // Offset that crosses a day boundary, leap day included.
        assert_eq!(
            parse_rfc3339("2024-02-29T00:30:00+01:00"),
            Some((1_709_164_800 - 1_800, 0))
        );
        assert_eq!(
            parse_rfc3339("2024-02-28T19:00:00-05:00"),
            Some((1_709_164_800, 0))
        );
        // Pre-1970 with a negative offset.
        assert_eq!(parse_rfc3339("1969-12-31T19:00:00-05:00"), Some((0, 0)));
        // Fractional digits past nanoseconds are truncated.
        assert_eq!(
            parse_rfc3339("1970-01-01T00:00:00.1234567891Z"),
            Some((0, 123_456_789))
        );
    }

    #[test]
    fn parse_rejects_malformed() {
        for bad in [
            "",
            "2024-02-29",
            "2024-02-29T00:00:00",
            "2024-02-29T00:00:00+0000",
            "2024-02-29T00:00:00+24:00",
            "2024-02-29T00:00:00+01:60",
            "2024-02-29T00:00:00.Z",
            "2024-02-29 00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2024-13-01T00:00:00Z",
            "2024-00-10T00:00:00Z",
            "2024-04-31T00:00:00Z",
            "2024-02-29T24:00:00Z",
            "2024-02-29T00:60:00Z",
            "2024-02-29T00:00:60Z",
            "2024-02-29T00:00:00Zjunk",
            "20a4-02-29T00:00:00Z",
        ] {
            assert_eq!(parse_rfc3339(bad), None, "accepted {bad:?}");
        }
    }

    #[test]
    fn now_rfc3339_shape() {
        let s = now_rfc3339();
        assert!(s.ends_with("+00:00"));
        assert_eq!(&s[4..5], "-");
        assert_eq!(&s[10..11], "T");
    }
}
