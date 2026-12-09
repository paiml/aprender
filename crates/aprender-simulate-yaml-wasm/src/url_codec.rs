//! Canonical `#p=k1=v1&k2=v2&cam=...` URL hash encoder/decoder for Maya Studio.
//!
//! Security & Determinism invariants:
//! - Only parses strict finite decimal literals via `parse_decimal_f64`
//!   (zero `core::num::dec2flt` WASM bloat, never executes arbitrary expressions).
//! - Formats numbers via integer/fixed-point `push_f64_trim` (zero `core::fmt::float`
//!   Grisu3/Dragonbox table bloat on `wasm32`).
//! - Rejects unknown parameter keys against the spec's static allowlist.
//! - Rejects `NaN`, `±Inf`, empty keys, and malformed `cam=` payloads.
//! - Canonicalizes `-0.0` to `+0.0`.

use core::cmp::Ordering;
use core::fmt;

use crate::maya_camera::{canon_zero, Camera2D, Camera3D};

/// Camera state serialized into `cam=2d:...` or `cam=3d:...`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CameraState {
    Dim2(Camera2D),
    Dim3(Camera3D),
}

impl CameraState {
    /// Encode camera state as `2d:px,py,z` or `3d:yaw,pitch,dist,tx,ty,tz`.
    #[must_use]
    pub fn encode_cam(&self) -> String {
        let mut out = String::with_capacity(48);
        match *self {
            Self::Dim2(c) => {
                out.push_str("2d:");
                push_f64_trim(&mut out, c.pan_x);
                out.push(',');
                push_f64_trim(&mut out, c.pan_y);
                out.push(',');
                push_f64_trim(&mut out, c.zoom);
            }
            Self::Dim3(c) => {
                out.push_str("3d:");
                push_f64_trim(&mut out, c.yaw);
                out.push(',');
                push_f64_trim(&mut out, c.pitch);
                out.push(',');
                push_f64_trim(&mut out, c.dist);
                out.push(',');
                push_f64_trim(&mut out, c.target[0]);
                out.push(',');
                push_f64_trim(&mut out, c.target[1]);
                out.push(',');
                push_f64_trim(&mut out, c.target[2]);
            }
        }
        out
    }

    /// Strictly decode `2d:px,py,z` or `3d:yaw,pitch,dist,tx,ty,tz`.
    pub fn decode_cam(raw: &str) -> Result<Self, UrlCodecError> {
        if let Some(rest) = raw.strip_prefix("2d:") {
            let vals = parse_exact_floats::<3>(rest, raw)?;
            if vals[2] <= 0.0 {
                return Err(UrlCodecError::MalformedCamera(String::from(raw)));
            }
            return Ok(Self::Dim2(Camera2D::new(vals[0], vals[1], vals[2])));
        }
        if let Some(rest) = raw.strip_prefix("3d:") {
            let vals = parse_exact_floats::<6>(rest, raw)?;
            if vals[2] <= 0.0 {
                return Err(UrlCodecError::MalformedCamera(String::from(raw)));
            }
            return Ok(Self::Dim3(Camera3D::new(
                vals[0],
                vals[1],
                vals[2],
                [vals[3], vals[4], vals[5]],
            )));
        }
        Err(UrlCodecError::MalformedCamera(String::from(raw)))
    }
}

/// Decoded URL hash overrides.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UrlPatch {
    pub params: Vec<(String, f64)>,
    pub camera: Option<CameraState>,
}

/// Strict URL hash decoding error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UrlCodecError {
    UnknownParameter(String),
    InvalidNumber(String),
    MalformedPair(String),
    MalformedCamera(String),
}

impl fmt::Display for UrlCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownParameter(k) => {
                f.write_str("unknown parameter key: ")?;
                f.write_str(k)
            }
            Self::InvalidNumber(v) => {
                f.write_str("invalid finite number: ")?;
                f.write_str(v)
            }
            Self::MalformedPair(p) => {
                f.write_str("malformed key=value pair: ")?;
                f.write_str(p)
            }
            Self::MalformedCamera(c) => {
                f.write_str("malformed camera spec: ")?;
                f.write_str(c)
            }
        }
    }
}

/// Encode parameter overrides and optional camera state into `#p=...&cam=...`.
/// Returns an empty string when both `params` and `camera` are empty.
#[must_use]
pub fn encode_hash(params: &[(&str, f64)], camera: Option<&CameraState>) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    for &(k, v) in params {
        if !k.is_empty() && v.is_finite() {
            if count == 0 {
                out.push_str("#p=");
            } else {
                out.push('&');
            }
            out.push_str(k);
            out.push('=');
            push_f64_yaml(&mut out, v);
            count += 1;
        }
    }
    if let Some(cam) = camera {
        if count == 0 {
            out.push_str("#p=");
        } else {
            out.push('&');
        }
        out.push_str("cam=");
        out.push_str(&cam.encode_cam());
    }
    out
}

/// Strictly decode `#p=k1=v1&k2=v2&cam=...` against `allowed_keys`.
///
/// Accepts an empty hash (`""` or `"#"`) as an empty `UrlPatch`.
pub fn decode_hash(hash: &str, allowed_keys: &[&str]) -> Result<UrlPatch, UrlCodecError> {
    let trimmed = hash.trim();
    if trimmed.is_empty() || trimmed == "#" {
        return Ok(UrlPatch::default());
    }
    let body = trimmed
        .strip_prefix("#p=")
        .or_else(|| trimmed.strip_prefix("p="))
        .ok_or_else(|| UrlCodecError::MalformedPair(String::from(trimmed)))?;

    if body.is_empty() {
        return Ok(UrlPatch::default());
    }

    let mut patch = UrlPatch::default();
    for token in body.split('&') {
        if token.is_empty() {
            return Err(UrlCodecError::MalformedPair(String::from(token)));
        }
        let Some((key, val)) = token.split_once('=') else {
            return Err(UrlCodecError::MalformedPair(String::from(token)));
        };
        if key == "cam" {
            patch.camera = Some(CameraState::decode_cam(val)?);
            continue;
        }
        if !allowed_keys.contains(&key) {
            return Err(UrlCodecError::UnknownParameter(String::from(key)));
        }
        let num = parse_finite_f64(val)?;
        patch.params.push((String::from(key), num));
    }
    Ok(patch)
}

/// Lean, strict finite decimal `f64` parser (zero `core::num::dec2flt` bloat).
#[must_use]
pub(crate) fn parse_decimal_f64(raw: &str) -> Option<f64> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let neg = consume_sign(bytes, &mut i);
    let (mut acc, mut digits) = consume_int_digits(bytes, &mut i);
    let (frac, frac_digits) = consume_frac_digits(bytes, &mut i);
    acc += frac;
    digits += frac_digits;
    if digits == 0 {
        return None;
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        acc = scale_pow10(acc, parse_signed_exp(bytes, &mut i)?);
    }
    if i != bytes.len() {
        return None;
    }
    let signed = if neg { -acc } else { acc };
    signed.is_finite().then(|| canon_zero(signed))
}

fn consume_sign(bytes: &[u8], i: &mut usize) -> bool {
    match bytes.get(*i) {
        Some(b'-') => {
            *i += 1;
            true
        }
        Some(b'+') => {
            *i += 1;
            false
        }
        _ => false,
    }
}

fn consume_int_digits(bytes: &[u8], i: &mut usize) -> (f64, usize) {
    let mut acc = 0.0_f64;
    let mut digits = 0usize;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        acc = acc * 10.0 + f64::from(bytes[*i] - b'0');
        digits += 1;
        *i += 1;
    }
    (acc, digits)
}

fn consume_frac_digits(bytes: &[u8], i: &mut usize) -> (f64, usize) {
    if bytes.get(*i) != Some(&b'.') {
        return (0.0, 0);
    }
    *i += 1;
    let mut frac_acc = 0.0_f64;
    let mut frac_div = 1.0_f64;
    let mut digits = 0usize;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        frac_acc = frac_acc * 10.0 + f64::from(bytes[*i] - b'0');
        frac_div *= 10.0;
        digits += 1;
        *i += 1;
    }
    if digits > 0 {
        (frac_acc / frac_div, digits)
    } else {
        (0.0, 0)
    }
}

/// `acc * 10^exp` for any `exp`. `pow10_f64` alone is inf/0 outside
/// [-308, 308], which turned `0e400` into `0 * inf = NaN` and `0.0001e310`
/// into inf. Zero stays zero; otherwise the exponent is applied in 1e±308
/// chunks until it is in range, stopping early once the value saturates.
fn scale_pow10(mut acc: f64, mut exp: i32) -> f64 {
    if acc == 0.0 {
        return acc;
    }
    while exp > 308 && acc.is_finite() {
        acc *= 1e308;
        exp -= 308;
    }
    while exp < -308 && acc != 0.0 {
        acc *= 1e-308;
        exp += 308;
    }
    acc * pow10_f64(exp)
}

fn pow10_f64(exp: i32) -> f64 {
    if !(-308..=308).contains(&exp) {
        return if exp > 0 { f64::INFINITY } else { 0.0 };
    }
    let mut base = 10.0_f64;
    let mut e = exp.unsigned_abs();
    let mut res = 1.0_f64;
    while e > 0 {
        if (e & 1) != 0 {
            res *= base;
        }
        base *= base;
        e >>= 1;
    }
    if exp < 0 {
        1.0 / res
    } else {
        res
    }
}

fn parse_signed_exp(bytes: &[u8], i: &mut usize) -> Option<i32> {
    if *i >= bytes.len() {
        return None;
    }
    let neg = if bytes[*i] == b'-' {
        *i += 1;
        true
    } else if bytes[*i] == b'+' {
        *i += 1;
        false
    } else {
        false
    };
    let mut exp = 0_i32;
    let mut digits = 0usize;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        exp = exp
            .saturating_mul(10)
            .saturating_add(i32::from(bytes[*i] - b'0'));
        digits += 1;
        *i += 1;
    }
    if digits == 0 {
        return None;
    }
    Some(if neg { -exp } else { exp })
}

/// Channel Box / input text for one parameter value.
pub(crate) fn format_param_value(v: f64) -> String {
    let mut s = String::with_capacity(16);
    push_f64_yaml(&mut s, v);
    s
}

/// Lean zero-`core::fmt::float` decimal formatter rounded to 6 fractional digits.
///
/// The whole part and the fraction are split before scaling: scaling first
/// (`v * 1e6` cast to `u64`) saturated for |v| >= ~1.8e13 and printed a wrong
/// number. The whole part is printed exactly for every finite `f64`.
pub(crate) fn push_f64_trim(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push('0');
        return;
    }
    let a = v.abs();
    let mut whole = libm::trunc(a);
    // `a - whole` is exact; rounding the fraction can carry into the whole part.
    let mut frac_units = libm::round((a - whole) * 1_000_000.0);
    if frac_units >= 1_000_000.0 {
        whole += 1.0;
        frac_units = 0.0;
    }
    if whole == 0.0 && frac_units == 0.0 {
        out.push('0');
        return;
    }
    if v < 0.0 {
        out.push('-');
    }
    push_whole_f64(out, whole);
    let frac = frac_units as u32;
    if frac != 0 {
        out.push('.');
        let mut div = 100_000_u32;
        let mut rem = frac;
        while div > 0 && rem > 0 {
            let d = (rem / div) as u8;
            out.push((b'0' + d) as char);
            rem %= div;
            div /= 10;
        }
    }
}

/// Append a non-negative integral `f64` exactly in decimal.
///
/// Below 2^64 the `u64` cast is exact. Above it the value is
/// `mantissa * 2^shift` with `shift > 0`, expanded in base-1e9 limbs
/// (at most 35 limbs for `f64::MAX`).
fn push_whole_f64(out: &mut String, whole: f64) {
    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
    if whole < TWO_POW_64 {
        push_u64(out, whole as u64);
        return;
    }
    const LIMB: u64 = 1_000_000_000;
    let bits = whole.to_bits();
    let mut shift = ((bits >> 52) & 0x7FF) as u32 - 1075;
    let mantissa = (bits & ((1_u64 << 52) - 1)) | (1_u64 << 52);
    let mut limbs: Vec<u64> = vec![
        mantissa % LIMB,
        mantissa / LIMB % LIMB,
        mantissa / LIMB / LIMB,
    ];
    while shift > 0 {
        let s = shift.min(30);
        shift -= s;
        let mut carry = 0_u64;
        for limb in &mut limbs {
            let x = (*limb << s) + carry;
            *limb = x % LIMB;
            carry = x / LIMB;
        }
        while carry > 0 {
            limbs.push(carry % LIMB);
            carry /= LIMB;
        }
    }
    while limbs.len() > 1 && limbs.last() == Some(&0) {
        limbs.pop();
    }
    let mut iter = limbs.iter().rev();
    if let Some(&top) = iter.next() {
        push_u64(out, top);
    }
    for &limb in iter {
        let mut div = LIMB / 10;
        while div > 0 {
            out.push((b'0' + (limb / div % 10) as u8) as char);
            div /= 10;
        }
    }
}

/// Lean zero-`core::fmt::float` shortest-round-trip decimal formatter for YAML, share-link parameters and the Channel Box.
///
/// Emits the shortest decimal representation (Dragon4) that parses back to the
/// exact same `f64` bit pattern, using scientific notation for magnitudes below
/// `1e-4` or at/above `1e15` so small constants like `6.674e-11` never round to `0`.
pub(crate) fn push_f64_yaml(out: &mut String, v: f64) {
    if !v.is_finite() || v == 0.0 {
        out.push('0');
        return;
    }
    if v < 0.0 {
        out.push('-');
    }
    let a = v.abs();
    if a >= 1.0 && a < 1e15 && libm::trunc(a) == a {
        push_u64(out, a as u64);
        return;
    }
    let (digits, len, k) = dragon4_digits(a);
    let exp = k - 1;
    if (-4..15).contains(&exp) {
        push_plain_decimal(out, &digits[..len], exp);
    } else {
        push_scientific_decimal(out, &digits[..len], exp);
    }
}

fn push_plain_decimal(out: &mut String, digits: &[u8], exp: i32) {
    if exp >= 0 {
        let int_digits = (exp + 1) as usize;
        for i in 0..int_digits {
            let d = digits.get(i).copied().unwrap_or(0);
            out.push((b'0' + d) as char);
        }
        if digits.len() > int_digits {
            out.push('.');
            for &d in &digits[int_digits..] {
                out.push((b'0' + d) as char);
            }
        }
    } else {
        out.push_str("0.");
        for _ in 0..((-exp - 1) as usize) {
            out.push('0');
        }
        for &d in digits {
            out.push((b'0' + d) as char);
        }
    }
}

fn push_scientific_decimal(out: &mut String, digits: &[u8], exp: i32) {
    out.push((b'0' + digits[0]) as char);
    if digits.len() > 1 {
        out.push('.');
        for &d in &digits[1..] {
            out.push((b'0' + d) as char);
        }
    }
    out.push('e');
    if exp < 0 {
        out.push('-');
        push_u64(out, (-exp) as u64);
    } else {
        push_u64(out, exp as u64);
    }
}

fn dragon4_digits(a: f64) -> ([u8; 20], usize, i32) {
    let bits = a.to_bits();
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    let raw_mant = bits & ((1_u64 << 52) - 1);
    let (mant, e2, low_half) = if raw_exp == 0 {
        (raw_mant, -1074, false)
    } else {
        (
            raw_mant | (1_u64 << 52),
            raw_exp - 1075,
            raw_mant == 0 && raw_exp > 1,
        )
    };
    let even = (mant & 1) == 0;
    let mut r = bu_from_u64(mant);
    let mut s = bu_from_u64(1);
    let mut m_plus = bu_from_u64(1);
    let mut m_minus = bu_from_u64(1);
    let scale_shift = if low_half { 2 } else { 1 };
    bu_shl(&mut r, scale_shift);
    bu_shl(&mut s, scale_shift);
    if low_half {
        bu_shl(&mut m_plus, 1);
    }
    if e2 >= 0 {
        let sh = e2 as u32;
        bu_shl(&mut r, sh);
        bu_shl(&mut m_plus, sh);
        bu_shl(&mut m_minus, sh);
    } else {
        bu_shl(&mut s, (-e2) as u32);
    }
    let k = dragon4_scale(&mut r, &mut s, &mut m_plus, &mut m_minus, a, even);
    let (digits, len) = dragon4_emit(r, &s, m_plus, m_minus, even);
    (digits, len, k)
}

fn dragon4_scale(
    r: &mut Vec<u32>,
    s: &mut Vec<u32>,
    m_plus: &mut Vec<u32>,
    m_minus: &mut Vec<u32>,
    a: f64,
    even: bool,
) -> i32 {
    let mut k = libm::ceil(libm::log10(a)) as i32;
    if k >= 0 {
        bu_mul_pow10(s, k as u32);
    } else {
        let p = (-k) as u32;
        bu_mul_pow10(r, p);
        bu_mul_pow10(m_plus, p);
        bu_mul_pow10(m_minus, p);
    }
    let hi = bu_add(r, m_plus);
    while bu_ge(&hi, s, even) {
        bu_mul_u32(s, 10);
        k += 1;
    }
    loop {
        let mut hi10 = bu_add(r, m_plus);
        bu_mul_u32(&mut hi10, 10);
        if bu_ge(&hi10, s, even) {
            break;
        }
        bu_mul_u32(r, 10);
        bu_mul_u32(m_plus, 10);
        bu_mul_u32(m_minus, 10);
        k -= 1;
    }
    k
}

fn dragon4_emit(
    mut r: Vec<u32>,
    s: &[u32],
    mut m_plus: Vec<u32>,
    mut m_minus: Vec<u32>,
    even: bool,
) -> ([u8; 20], usize) {
    let mut digits = [0_u8; 20];
    let mut len = 0_usize;
    loop {
        bu_mul_u32(&mut r, 10);
        bu_mul_u32(&mut m_plus, 10);
        bu_mul_u32(&mut m_minus, 10);
        let mut d = 0_u8;
        while bu_cmp(&r, s) != Ordering::Less {
            bu_sub_assign(&mut r, s);
            d += 1;
        }
        let low = bu_le(&r, &m_minus, even);
        let hi = bu_add(&r, &m_plus);
        let high = bu_ge(&hi, s, even);
        if !low && !high {
            digits[len] = d;
            len += 1;
        } else {
            digits[len] = pick_final_digit(d, low, high, &r, s);
            len += 1;
            break;
        }
    }
    (digits, len)
}

fn pick_final_digit(d: u8, low: bool, high: bool, r: &[u32], s: &[u32]) -> u8 {
    if low && !high {
        return d;
    }
    if !low && high {
        return d + 1;
    }
    let mut r2 = r.to_vec();
    bu_shl(&mut r2, 1);
    match bu_cmp(&r2, s) {
        Ordering::Less => d,
        Ordering::Greater => d + 1,
        Ordering::Equal => {
            if d % 2 == 0 {
                d
            } else {
                d + 1
            }
        }
    }
}

fn bu_ge(a: &[u32], b: &[u32], inclusive: bool) -> bool {
    match bu_cmp(a, b) {
        Ordering::Greater => true,
        Ordering::Equal => inclusive,
        Ordering::Less => false,
    }
}

fn bu_le(a: &[u32], b: &[u32], inclusive: bool) -> bool {
    match bu_cmp(a, b) {
        Ordering::Less => true,
        Ordering::Equal => inclusive,
        Ordering::Greater => false,
    }
}

fn bu_from_u64(v: u64) -> Vec<u32> {
    let lo = v as u32;
    let hi = (v >> 32) as u32;
    if hi != 0 {
        vec![lo, hi]
    } else if lo != 0 {
        vec![lo]
    } else {
        Vec::new()
    }
}

fn bu_shl(a: &mut Vec<u32>, shift: u32) {
    if a.is_empty() || shift == 0 {
        return;
    }
    let words = (shift / 32) as usize;
    let bits = shift % 32;
    if bits != 0 {
        let mut carry = 0_u32;
        for limb in a.iter_mut() {
            let next = *limb >> (32 - bits);
            *limb = (*limb << bits) | carry;
            carry = next;
        }
        if carry != 0 {
            a.push(carry);
        }
    }
    if words > 0 {
        a.splice(0..0, core::iter::repeat(0_u32).take(words));
    }
}

fn bu_mul_u32(a: &mut Vec<u32>, m: u32) {
    if a.is_empty() || m == 1 {
        return;
    }
    let m64 = u64::from(m);
    let mut carry = 0_u64;
    for limb in a.iter_mut() {
        let prod = u64::from(*limb) * m64 + carry;
        *limb = prod as u32;
        carry = prod >> 32;
    }
    if carry != 0 {
        a.push(carry as u32);
    }
}

fn bu_mul_pow10(a: &mut Vec<u32>, mut p: u32) {
    const POW10: [u32; 10] = [
        1,
        10,
        100,
        1_000,
        10_000,
        100_000,
        1_000_000,
        10_000_000,
        100_000_000,
        1_000_000_000,
    ];
    while p >= 9 {
        bu_mul_u32(a, POW10[9]);
        p -= 9;
    }
    if p > 0 {
        bu_mul_u32(a, POW10[p as usize]);
    }
}

fn bu_add(a: &[u32], b: &[u32]) -> Vec<u32> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0_u64;
    for i in 0..n {
        let av = u64::from(a.get(i).copied().unwrap_or(0));
        let bv = u64::from(b.get(i).copied().unwrap_or(0));
        let sum = av + bv + carry;
        out.push(sum as u32);
        carry = sum >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    out
}

fn bu_sub_assign(a: &mut Vec<u32>, b: &[u32]) {
    let mut borrow = 0_i64;
    for i in 0..a.len() {
        let bv = i64::from(b.get(i).copied().unwrap_or(0));
        let diff = i64::from(a[i]) - bv - borrow;
        if diff < 0 {
            a[i] = (diff + (1_i64 << 32)) as u32;
            borrow = 1;
        } else {
            a[i] = diff as u32;
            borrow = 0;
        }
    }
    while a.last() == Some(&0) {
        a.pop();
    }
}

fn bu_cmp(a: &[u32], b: &[u32]) -> Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    Ordering::Equal
}

/// Lean zero-`core::fmt` unsigned decimal integer appender.
pub(crate) fn push_u64(out: &mut String, mut n: u64) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut len = 0usize;
    while n > 0 {
        buf[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    while len > 0 {
        len -= 1;
        out.push(buf[len] as char);
    }
}

fn parse_finite_f64(raw: &str) -> Result<f64, UrlCodecError> {
    parse_decimal_f64(raw).ok_or_else(|| UrlCodecError::InvalidNumber(String::from(raw)))
}

fn parse_exact_floats<const N: usize>(raw: &str, full: &str) -> Result<[f64; N], UrlCodecError> {
    let mut out = [0.0; N];
    let mut count = 0usize;
    for part in raw.split(',') {
        if count >= N {
            return Err(UrlCodecError::MalformedCamera(String::from(full)));
        }
        let v = parse_decimal_f64(part)
            .ok_or_else(|| UrlCodecError::MalformedCamera(String::from(full)))?;
        out[count] = canon_zero(v);
        count += 1;
    }
    if count != N {
        return Err(UrlCodecError::MalformedCamera(String::from(full)));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn encode_and_decode_roundtrip_2d_and_3d() {
        let cam2 = CameraState::Dim2(Camera2D::new(0.5, 0.3, 420.0));
        let encoded = encode_hash(&[("speed", 1.25), ("restitution", 0.9)], Some(&cam2));
        assert_eq!(encoded, "#p=speed=1.25&restitution=0.9&cam=2d:0.5,0.3,420");

        let decoded = decode_hash(&encoded, &["speed", "restitution"]).expect("valid hash");
        assert_eq!(decoded.params.len(), 2);
        assert_eq!(decoded.params[0], (String::from("speed"), 1.25));
        assert_eq!(decoded.params[1], (String::from("restitution"), 0.9));
        assert_eq!(decoded.camera, Some(cam2));

        let cam3 = CameraState::Dim3(Camera3D::new(0.5, 0.25, 4.0, [1.0, -0.5, 0.0]));
        let enc3 = encode_hash(&[("g0", 9.81)], Some(&cam3));
        assert!(enc3.contains("cam=3d:0.5,0.25,4,1,-0.5,0"));
        let dec3 = decode_hash(&enc3, &["g0"]).expect("valid 3d hash");
        assert_eq!(dec3.camera, Some(cam3));

        // Scientific notation & positive sign parsing.
        assert_eq!(parse_decimal_f64("+1.5e-2"), Some(0.015));
        assert_eq!(parse_decimal_f64("2e+2"), Some(200.0));
        assert_eq!(parse_decimal_f64(""), None);
        assert_eq!(parse_decimal_f64("1e"), None);
        assert_eq!(parse_decimal_f64("1e+"), None);
        assert_eq!(parse_decimal_f64("."), None);
    }

    #[test]
    fn empty_and_skipped_non_finite_encoding() {
        assert_eq!(encode_hash(&[], None), "");
        assert_eq!(encode_hash(&[("", 1.0), ("k", f64::NAN)], None), "");
        assert_eq!(encode_hash(&[("k", -0.0)], None), "#p=k=0");
        let mut s = String::new();
        push_f64_trim(&mut s, f64::NAN);
        assert_eq!(s, "0");
        assert_eq!(decode_hash("", &["k"]).expect("empty"), UrlPatch::default());
        assert_eq!(
            decode_hash("#", &["k"]).expect("hash only"),
            UrlPatch::default()
        );
        assert_eq!(
            decode_hash("#p=", &["k"]).expect("empty body"),
            UrlPatch::default()
        );
        assert_eq!(
            decode_hash("p=k=2", &["k"]).expect("no leading #").params,
            vec![(String::from("k"), 2.0)]
        );
    }

    /// Values whose `v * 1e6` exceeds `u64::MAX` (|v| >= ~1.8e13) used to
    /// saturate to `18446744073709.551615`. They must round-trip.
    #[test]
    fn push_f64_trim_large_magnitudes_round_trip() {
        let fmt = |v: f64| {
            let mut s = String::new();
            push_f64_trim(&mut s, v);
            s
        };
        assert_eq!(fmt(1e14), "100000000000000");
        assert_eq!(fmt(-1e14), "-100000000000000");
        assert_eq!(fmt(18_446_744_073_709_551_616.0), "18446744073709551616");
        assert_eq!(
            fmt(1_180_591_620_717_411_303_424.0),
            "1180591620717411303424"
        );
        assert_eq!(fmt(12_345_678_901_234.5), "12345678901234.5");
        assert_eq!(fmt(2.9999999), "3");
        for v in [1.8e13, 1e14, -3.5e15, 9.007e15, 1e20, -4.2e100, 1e300] {
            let back = parse_decimal_f64(&fmt(v)).expect("parses");
            assert!((back - v).abs() <= 1e-12 * v.abs(), "{v} -> {back}");
        }
    }

    /// Exponents outside [-308, 308] are valid when the mantissa brings the
    /// value back into range; `0eN` is zero for every `N`.
    #[test]
    fn parse_decimal_f64_out_of_range_exponents() {
        assert_eq!(parse_decimal_f64("0e400"), Some(0.0));
        assert_eq!(parse_decimal_f64("-0.0e999999"), Some(0.0));
        let big = parse_decimal_f64("0.0001e310").expect("1e306 is finite");
        assert!((big - 1e306).abs() <= 1e-12 * 1e306);
        let small = parse_decimal_f64("1000e-310").expect("1e-307 is finite");
        assert!((small - 1e-307).abs() <= 1e-12 * 1e-307);
        assert_eq!(parse_decimal_f64("1e400"), None);
        assert_eq!(parse_decimal_f64("1e-400"), Some(0.0));
    }

    #[test]
    fn push_f64_yaml_shortest_round_trip() {
        let fmt = |v: f64| {
            let mut s = String::new();
            push_f64_yaml(&mut s, v);
            s
        };
        assert_eq!(fmt(0.0), "0");
        assert_eq!(fmt(-0.0), "0");
        assert_eq!(fmt(f64::NAN), "0");
        assert_eq!(fmt(f64::INFINITY), "0");
        assert_eq!(fmt(6.674e-11), "6.674e-11");
        assert_eq!(fmt(1e-7), "1e-7");
        assert_eq!(fmt(-1e-7), "-1e-7");
        assert_eq!(fmt(0.0001), "0.0001");
        assert_eq!(fmt(3500.0), "3500");
        assert_eq!(fmt(1.25), "1.25");
        assert_eq!(fmt(9.81), "9.81");
        for v in [
            6.674e-11,
            -6.674e-11,
            1e-7,
            1e-6,
            1e-5,
            1e-4,
            0.1,
            0.3,
            1.0,
            core::f64::consts::PI,
            3500.0,
            1e14,
            1e15,
            1e20,
            1e300,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::MIN,
            2.0_f64.powi(-1022),
            2.0_f64.powi(53),
            0.999_999_999_999_999_9,
        ] {
            let s = fmt(v);
            let parsed: f64 = s.parse().expect("std parse");
            assert_eq!(parsed.to_bits(), v.to_bits(), "{v} -> {s} -> {parsed}");
        }
    }

    /// Parameter values must survive a share link: `push_f64_trim` rounds to 6
    /// decimals and turned `6.674e-11` / `1e-7` into `0`.
    #[test]
    fn encode_hash_keeps_small_and_precise_parameters() {
        let params = [("g", 6.674e-11), ("eps", 1e-7), ("x", 0.1234567)];
        let encoded = encode_hash(&params, None);
        assert_eq!(encoded, "#p=g=6.674e-11&eps=1e-7&x=0.1234567");
        let decoded = decode_hash(&encoded, &["g", "eps", "x"]).expect("valid hash");
        assert_eq!(decoded.params.len(), 3);
        for ((_, want), (_, got)) in params.iter().zip(decoded.params.iter()) {
            assert!((got - want).abs() <= 1e-12 * want.abs(), "{want} -> {got}");
        }
    }

    /// The Channel Box text for a parameter must not round it away either.
    #[test]
    fn channel_box_text_keeps_small_values() {
        assert_eq!(format_param_value(6.674e-11), "6.674e-11");
        assert_eq!(format_param_value(1.25), "1.25");
        assert_eq!(format_param_value(f64::NAN), "0");
        let back = parse_decimal_f64(&format_param_value(6.674e-11)).expect("parses");
        assert!((back - 6.674e-11).abs() <= 1e-12 * 6.674e-11);
    }

    #[test]
    fn strict_validation_rejects_bad_inputs() {
        let e1 = decode_hash("#p=evil=1.0", &["speed"]).expect_err("unknown key");
        assert_eq!(e1, UrlCodecError::UnknownParameter(String::from("evil")));
        assert!(e1.to_string().contains("unknown parameter"));

        let e2 = decode_hash("#p=speed=NaN", &["speed"]).expect_err("NaN");
        assert_eq!(e2, UrlCodecError::InvalidNumber(String::from("NaN")));
        assert!(e2.to_string().contains("invalid finite number"));

        let e3 = decode_hash("#p=speed=1+1", &["speed"]).expect_err("expression");
        assert_eq!(e3, UrlCodecError::InvalidNumber(String::from("1+1")));

        let e4 = decode_hash("#bad=1", &["speed"]).expect_err("missing #p=");
        assert!(matches!(e4, UrlCodecError::MalformedPair(_)));
        assert!(e4.to_string().contains("malformed key=value"));

        assert!(matches!(
            decode_hash("#p=speed", &["speed"]),
            Err(UrlCodecError::MalformedPair(_))
        ));
        assert!(matches!(
            decode_hash("#p=speed=1&&", &["speed"]),
            Err(UrlCodecError::MalformedPair(_))
        ));

        let c_err = decode_hash("#p=cam=4d:1,2,3", &[]).expect_err("bad prefix");
        assert!(matches!(c_err, UrlCodecError::MalformedCamera(_)));
        assert!(c_err.to_string().contains("malformed camera"));

        assert!(CameraState::decode_cam("2d:1,2,-5").is_err());
        assert!(CameraState::decode_cam("2d:1,2").is_err());
        assert!(CameraState::decode_cam("2d:1,2,3,4").is_err());
        assert!(CameraState::decode_cam("2d:1,NaN,3").is_err());
        assert!(CameraState::decode_cam("2d:1,abc,3").is_err());
        assert!(CameraState::decode_cam("3d:0,0,0,0,0,0").is_err());
    }
}
