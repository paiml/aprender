//! First-party RFC 8785 JSON Canonicalization Scheme (JCS), with the notebook's refusals.
//!
//! Part II, Section 7: the hashed part of every record entry is written in JCS. On top of
//! RFC 8785 the notebook refuses
//! - a non-finite number;
//! - an integer, or an integer-valued float, outside `±(2^53 − 1)` (a `u64`/`i64` value
//!   must already be a decimal string);
//! - a string or key that is not in Unicode NFC.

use serde_json::Value;
use std::fmt::Write as _;
use thiserror::Error;
use unicode_normalization::is_nfc;

/// The largest integer a 64-bit float holds exactly, `2^53 − 1`.
pub const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

/// `2^53 − 1` as a float, the same bound as [`MAX_SAFE_INTEGER`] for float values.
const MAX_SAFE_F64: f64 = 9_007_199_254_740_991.0;

/// Why a value has no canonical form.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum JcsError {
    /// NaN or an infinity.
    #[error("non-finite number")]
    NonFinite,
    /// An integer a 64-bit float cannot hold exactly.
    #[error("integer {0} is outside ±(2^53-1); write it as a decimal string")]
    IntegerOutOfRange(String),
    /// A string or key that is not NFC.
    #[error("string is not in Unicode NFC: {0:?}")]
    NotNfc(String),
    /// A non-finite float met before serialisation, named by its value.
    #[error("non-finite float {0}")]
    NonFiniteFloat(String),
}

/// Refuse a non-finite float before it is turned into JSON. `serde_json::to_value` writes
/// NaN and the infinities as `null` with no error, so every site that serialises a float
/// calls this first.
///
/// # Errors
///
/// Returns [`JcsError::NonFiniteFloat`] naming the value.
pub fn check_finite(x: f64) -> Result<(), JcsError> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(JcsError::NonFiniteFloat(format!("{x}")))
    }
}

/// The canonical JSON text of `value`.
///
/// # Errors
///
/// Returns [`JcsError`] for a value the notebook refuses to canonicalize.
pub fn to_canonical_string(value: &Value) -> Result<String, JcsError> {
    let mut out = String::new();
    write_value(&mut out, value)?;
    Ok(out)
}

/// SHA-256 (64 lowercase hex) of the canonical form of `value`.
///
/// # Errors
///
/// Returns [`JcsError`] when `value` has no canonical form.
pub fn canonical_sha256(value: &Value) -> Result<String, JcsError> {
    Ok(crate::hash::sha256_hex(
        to_canonical_string(value)?.as_bytes(),
    ))
}

fn write_value(out: &mut String, value: &Value) -> Result<(), JcsError> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number_text(n)?),
        Value::String(s) => write_string(out, s)?,
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(out, item)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.encode_utf16().cmp(b.0.encode_utf16()));
            out.push('{');
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(out, k)?;
                out.push(':');
                write_value(out, v)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn number_text(n: &serde_json::Number) -> Result<String, JcsError> {
    if let Some(u) = n.as_u64() {
        return if u <= MAX_SAFE_INTEGER {
            Ok(u.to_string())
        } else {
            Err(JcsError::IntegerOutOfRange(u.to_string()))
        };
    }
    if let Some(i) = n.as_i64() {
        return if i.unsigned_abs() <= MAX_SAFE_INTEGER {
            Ok(i.to_string())
        } else {
            Err(JcsError::IntegerOutOfRange(i.to_string()))
        };
    }
    // A float reaches here only when it is not an integer in `u64`/`i64` range. One rule
    // covers every spelling: an integer-valued float is an integer, so it meets the same
    // `±(2^53 − 1)` refusal (`9007199254740993.0` parses to 2^53, `1e21` is integral).
    let x = n.as_f64().ok_or(JcsError::NonFinite)?;
    let text = format_f64(x)?;
    if x.fract() == 0.0 && x.abs() > MAX_SAFE_F64 {
        return Err(JcsError::IntegerOutOfRange(text));
    }
    Ok(text)
}

/// ECMAScript `Number.prototype.toString` for a finite `f64`, as RFC 8785 requires.
///
/// # Errors
///
/// Returns [`JcsError::NonFinite`] for NaN or an infinity.
pub fn format_f64(x: f64) -> Result<String, JcsError> {
    if !x.is_finite() {
        return Err(JcsError::NonFinite);
    }
    if x == 0.0 {
        return Ok("0".to_string()); // -0 too
    }
    let negative = x < 0.0;
    // Rust's `{:e}` prints the shortest digit string that round-trips; ECMAScript wants the
    // same digits except on an exact tie between two shortest strings, where it picks the
    // even one (ECMA-262 Number::toString step 5) and Rust rounds the tie up. RFC 8785's own
    // vector 0x43143ff3c1cb0959 (exactly …206.25) is such a tie.
    let x = x.abs();
    let sci = format!("{x:e}");
    let (mantissa, exp) = sci.split_once('e').ok_or(JcsError::NonFinite)?;
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exp: i32 = exp.parse().map_err(|_| JcsError::NonFinite)?;
    let digits = ties_to_even(x, digits, exp);
    let body = es_layout(&digits, exp + 1);
    Ok(if negative { format!("-{body}") } else { body })
}

/// Lay `digits` out as `d.ddde{exp}`, the form Rust parses.
fn sci_text(digits: &str, exp: i32) -> String {
    let (first, rest) = digits.split_at(1);
    if rest.is_empty() {
        format!("{first}e{exp}")
    } else {
        format!("{first}.{rest}e{exp}")
    }
}

/// When a neighbour of `digits` (same length, last digit ±1) also round-trips to `x` and
/// `x` lies exactly halfway between the two, return the one with the even last digit.
fn ties_to_even(x: f64, digits: String, exp: i32) -> String {
    let Ok(n) = digits.parse::<u64>() else {
        return digits;
    };
    let width = digits.len();
    for alt in [n.checked_sub(1), n.checked_add(1)].into_iter().flatten() {
        let alt_digits = format!("{alt:0width$}");
        if alt_digits.len() != width || alt_digits.starts_with('0') {
            continue;
        }
        if sci_text(&alt_digits, exp).parse::<f64>() != Ok(x) {
            continue;
        }
        let mid = format!("{}5", n.min(alt));
        if exact_digits(x, exp) == Some(mid) && alt % 2 == 0 {
            return alt_digits;
        }
    }
    digits
}

/// The exact decimal significand of `x` (trailing zeros dropped) when its decimal
/// exponent is `exp`; an `f64` has at most 767 significant decimal digits.
fn exact_digits(x: f64, exp: i32) -> Option<String> {
    let full = format!("{x:.800e}");
    let (mantissa, e) = full.split_once('e')?;
    if e.parse::<i32>().ok()? != exp {
        return None;
    }
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    Some(digits.trim_end_matches('0').to_string())
}

/// Lay out significant `digits` (`k` of them) with decimal exponent `n`, value
/// `0.digits × 10^n`, per ECMA-262 Number::toString steps 7–10.
fn es_layout(digits: &str, n: i32) -> String {
    let k = i32::try_from(digits.len()).unwrap_or(i32::MAX);
    if k <= n && n <= 21 {
        let zeros = usize::try_from(n - k).unwrap_or(0);
        return format!("{digits}{}", "0".repeat(zeros));
    }
    if 0 < n && n <= 21 {
        let cut = usize::try_from(n).unwrap_or(0);
        return format!("{}.{}", &digits[..cut], &digits[cut..]);
    }
    if -6 < n && n <= 0 {
        let zeros = usize::try_from(-n).unwrap_or(0);
        return format!("0.{}{digits}", "0".repeat(zeros));
    }
    let e = n - 1;
    let sign = if e < 0 { '-' } else { '+' };
    let (first, rest) = digits.split_at(1);
    if rest.is_empty() {
        format!("{first}e{sign}{}", e.unsigned_abs())
    } else {
        format!("{first}.{rest}e{sign}{}", e.unsigned_abs())
    }
}

fn write_string(out: &mut String, s: &str) -> Result<(), JcsError> {
    if !is_nfc(s) {
        return Err(JcsError::NotNfc(s.to_string()));
    }
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{09}' => out.push_str("\\t"),
            '\u{0a}' => out.push_str("\\n"),
            '\u{0c}' => out.push_str("\\f"),
            '\u{0d}' => out.push_str("\\r"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)] // `json!` expands to `to_value(..).unwrap()`
mod tests {
    use super::*;
    use serde_json::json;

    /// RFC 8785 Appendix B number vectors (IEEE-754 bits → canonical text), plus layout edges.
    #[test]
    fn rfc8785_number_table() {
        let table: [(u64, &str); 16] = [
            (0x0000_0000_0000_0000, "0"),
            (0x8000_0000_0000_0000, "0"),
            (0x0000_0000_0000_0001, "5e-324"),
            (0x8000_0000_0000_0001, "-5e-324"),
            (0x7fef_ffff_ffff_ffff, "1.7976931348623157e+308"),
            (0xffef_ffff_ffff_ffff, "-1.7976931348623157e+308"),
            (0x4340_0000_0000_0000, "9007199254740992"),
            (0xc340_0000_0000_0000, "-9007199254740992"),
            (0x4430_0000_0000_0000, "295147905179352830000"),
            (0x44b5_2d02_c7e1_4af5, "9.999999999999997e+22"),
            (0x44b5_2d02_c7e1_4af6, "1e+23"),
            (0x44b5_2d02_c7e1_4af7, "1.0000000000000001e+23"),
            (0x444b_1ae4_d6e2_ef4e, "999999999999999700000"),
            (0x444b_1ae4_d6e2_ef4f, "999999999999999900000"),
            (0x444b_1ae4_d6e2_ef50, "1e+21"),
            (0x3eb0_c6f7_a0b5_ed8c, "9.999999999999997e-7"),
        ];
        for (bits, want) in table {
            let x = f64::from_bits(bits);
            assert_eq!(format_f64(x).as_deref(), Ok(want), "bits {bits:#x}");
        }
    }

    #[test]
    fn more_rfc8785_number_vectors() {
        let table: [(u64, &str); 9] = [
            (0x3eb0_c6f7_a0b5_ed8d, "0.000001"),
            (0x41b3_de43_5555_5553, "333333333.3333332"),
            (0x41b3_de43_5555_5554, "333333333.33333325"),
            (0x41b3_de43_5555_5555, "333333333.3333333"),
            (0x41b3_de43_5555_5556, "333333333.3333334"),
            (0x41b3_de43_5555_5557, "333333333.33333343"),
            (0xbecb_f647_612f_3696, "-0.0000033333333333333333"),
            (0x4314_3ff3_c1cb_0959, "1424953923781206.2"),
            (0x0010_0000_0000_0000, "2.2250738585072014e-308"),
        ];
        for (bits, want) in table {
            assert_eq!(
                format_f64(f64::from_bits(bits)).as_deref(),
                Ok(want),
                "bits {bits:#x}"
            );
        }
    }

    #[test]
    fn non_finite_is_refused() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(format_f64(x), Err(JcsError::NonFinite));
        }
    }

    #[test]
    fn check_finite_names_the_refused_value() {
        assert_eq!(check_finite(1.5), Ok(()));
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                check_finite(x),
                Err(JcsError::NonFiniteFloat(format!("{x}")))
            );
        }
    }

    #[test]
    fn small_and_fractional_layouts() {
        let table: [(f64, &str); 7] = [
            (4.5, "4.5"),
            (0.002, "0.002"),
            (1e-7, "1e-7"),
            (1e-27, "1e-27"),
            (1e30, "1e+30"),
            (1e20, "100000000000000000000"),
            (-1.5e-9, "-1.5e-9"),
        ];
        for (x, want) in table {
            assert_eq!(format_f64(x).as_deref(), Ok(want), "{x}");
        }
    }

    #[test]
    fn float_one_and_integer_one_are_one_text() {
        let a = to_canonical_string(&json!(1.0)).expect("canon");
        let b = to_canonical_string(&json!(1)).expect("canon");
        assert_eq!(a, "1");
        assert_eq!(a, b);
    }

    #[test]
    fn keys_sort_by_utf16_code_units() {
        // U+1F600 is D83D DE00 in UTF-16, so it sorts before U+FF61 there, although its
        // code point is larger: a code-point sort would get this wrong.
        let v = json!({"\u{FF61}": 1, "\u{1F600}": 2, "a": 3, "\r": 4, "1": 5});
        let s = to_canonical_string(&v).expect("canon");
        assert_eq!(
            s,
            "{\"\\r\":4,\"1\":5,\"a\":3,\"\u{1F600}\":2,\"\u{FF61}\":1}"
        );
    }

    #[test]
    fn string_escapes() {
        let v = json!("q\"b\\\u{08}\u{09}\u{0a}\u{0c}\u{0d}\u{01}\u{1f}/\u{7f}é");
        let s = to_canonical_string(&v).expect("canon");
        assert_eq!(s, "\"q\\\"b\\\\\\b\\t\\n\\f\\r\\u0001\\u001f/\u{7f}é\"");
    }

    #[test]
    fn non_nfc_string_and_key_are_refused() {
        let decomposed = "e\u{301}"; // e + combining acute: NFD form of é
        assert!(matches!(
            to_canonical_string(&json!(decomposed)),
            Err(JcsError::NotNfc(_))
        ));
        let mut m = serde_json::Map::new();
        m.insert(decomposed.to_string(), json!(1));
        assert!(matches!(
            to_canonical_string(&Value::Object(m)),
            Err(JcsError::NotNfc(_))
        ));
    }

    #[test]
    fn integer_range_is_enforced() {
        let max = MAX_SAFE_INTEGER;
        assert_eq!(
            to_canonical_string(&json!(max)).as_deref(),
            Ok("9007199254740991")
        );
        let neg = -i64::try_from(max).expect("fits");
        assert_eq!(
            to_canonical_string(&json!(neg)).as_deref(),
            Ok("-9007199254740991")
        );
        assert!(matches!(
            to_canonical_string(&json!(max + 1)),
            Err(JcsError::IntegerOutOfRange(_))
        ));
        assert!(matches!(
            to_canonical_string(&json!(neg - 1)),
            Err(JcsError::IntegerOutOfRange(_))
        ));
        assert!(matches!(
            to_canonical_string(&json!(u64::MAX)),
            Err(JcsError::IntegerOutOfRange(_))
        ));
    }

    /// One range rule for every number spelling: an integer, or an integer-valued float,
    /// outside `±(2^53 − 1)` is refused. `9007199254740993.0` parses to the f64 2^53, so
    /// checking only the integer form let two different documents hash equal.
    #[test]
    fn number_spellings_share_one_range_rule() {
        let refused = [
            "9007199254740992",
            "9007199254740993",
            "9007199254740992.0",
            "9007199254740993.0",
            "-9007199254740992.0",
            "-9007199254740993.0",
            "9007199254740992e0",
            "9.007199254740993e15",
            "1e21",
            "1e308",
            "18446744073709551616",
        ];
        for text in refused {
            let v: Value = serde_json::from_str(text).expect("parses");
            assert!(
                matches!(to_canonical_string(&v), Err(JcsError::IntegerOutOfRange(_))),
                "{text} must be refused"
            );
        }
        // The boundary as a float value, built exactly: serde_json without `float_roundtrip`
        // parses the long literal `9007199254740991.0` one ulp low.
        for (x, want) in [
            (9_007_199_254_740_991.0_f64, "9007199254740991"),
            (-9_007_199_254_740_991.0_f64, "-9007199254740991"),
        ] {
            assert_eq!(to_canonical_string(&json!(x)).as_deref(), Ok(want), "{x}");
        }
        let accepted = [
            ("9007199254740991", "9007199254740991"),
            ("-0.0", "0"),
            ("0.0", "0"),
            ("1e15", "1000000000000000"),
            ("0.5", "0.5"),
            ("1e-7", "1e-7"),
        ];
        for (text, want) in accepted {
            let v: Value = serde_json::from_str(text).expect("parses");
            assert_eq!(to_canonical_string(&v).as_deref(), Ok(want), "{text}");
        }
    }

    #[test]
    fn nested_structure_is_canonical_and_whitespace_free() {
        let v = json!({"b": [true, null, {"z": 1, "y": "x"}], "a": -0.0});
        assert_eq!(
            to_canonical_string(&v).as_deref(),
            Ok("{\"a\":0,\"b\":[true,null,{\"y\":\"x\",\"z\":1}]}")
        );
    }

    #[test]
    fn canonical_sha256_is_order_independent() {
        let a = json!({"x": 1, "y": 2});
        let b = json!({"y": 2, "x": 1});
        assert_eq!(canonical_sha256(&a), canonical_sha256(&b));
        assert_ne!(
            canonical_sha256(&a),
            canonical_sha256(&json!({"x": 1, "y": 3}))
        );
    }
    /// Every output parses back to the same `f64` (deterministic LCG sweep over bit patterns).
    #[test]
    fn formatted_numbers_round_trip() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..20_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let x = f64::from_bits(state);
            if !x.is_finite() {
                continue;
            }
            let text = format_f64(x).expect("finite");
            let back: f64 = text.parse().expect("parses");
            assert!(back == x || (x == 0.0 && back == 0.0), "{x:e} -> {text}");
        }
    }

    #[test]
    fn exact_tie_picks_the_even_digit() {
        // 1424953923781206.25 is exactly halfway between the two 17-digit candidates.
        assert_eq!(
            format_f64(1_424_953_923_781_206.25).as_deref(),
            Ok("1424953923781206.2")
        );
        assert_eq!(
            format_f64(-1_424_953_923_781_206.25).as_deref(),
            Ok("-1424953923781206.2")
        );
    }
}
