//! Canonical `#p=k1=v1&k2=v2&cam=...` URL hash encoder/decoder for Maya Studio.
//!
//! Security & Determinism invariants:
//! - Only parses strict finite IEEE-754 decimal literals via `f64::from_str`
//!   (never executes arbitrary expressions or evaluates strings).
//! - Rejects unknown parameter keys against the spec's static allowlist.
//! - Rejects `NaN`, `±Inf`, empty keys, and malformed `cam=` payloads.
//! - Canonicalizes `-0.0` to `+0.0`.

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
        match *self {
            Self::Dim2(c) => format!(
                "2d:{},{},{}",
                fmt_num(c.pan_x),
                fmt_num(c.pan_y),
                fmt_num(c.zoom)
            ),
            Self::Dim3(c) => format!(
                "3d:{},{},{},{},{},{}",
                fmt_num(c.yaw),
                fmt_num(c.pitch),
                fmt_num(c.dist),
                fmt_num(c.target[0]),
                fmt_num(c.target[1]),
                fmt_num(c.target[2]),
            ),
        }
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
            Self::UnknownParameter(k) => write!(f, "unknown parameter key: {k}"),
            Self::InvalidNumber(v) => write!(f, "invalid finite number: {v}"),
            Self::MalformedPair(p) => write!(f, "malformed key=value pair: {p}"),
            Self::MalformedCamera(c) => write!(f, "malformed camera spec: {c}"),
        }
    }
}

/// Encode parameter overrides and optional camera state into `#p=...&cam=...`.
/// Returns an empty string when both `params` and `camera` are empty.
#[must_use]
pub fn encode_hash(params: &[(&str, f64)], camera: Option<&CameraState>) -> String {
    let mut parts: Vec<String> = Vec::new();
    for &(k, v) in params {
        if !k.is_empty() && v.is_finite() {
            parts.push(format!("{k}={}", fmt_num(v)));
        }
    }
    if let Some(cam) = camera {
        parts.push(format!("cam={}", cam.encode_cam()));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("#p={}", parts.join("&"))
    }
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

fn parse_finite_f64(raw: &str) -> Result<f64, UrlCodecError> {
    let parsed = raw
        .parse::<f64>()
        .map_err(|_| UrlCodecError::InvalidNumber(String::from(raw)))?;
    if !parsed.is_finite() {
        return Err(UrlCodecError::InvalidNumber(String::from(raw)));
    }
    Ok(canon_zero(parsed))
}

fn parse_exact_floats<const N: usize>(raw: &str, full: &str) -> Result<[f64; N], UrlCodecError> {
    let mut out = [0.0; N];
    let mut count = 0usize;
    for part in raw.split(',') {
        if count >= N {
            return Err(UrlCodecError::MalformedCamera(String::from(full)));
        }
        let v = part
            .parse::<f64>()
            .map_err(|_| UrlCodecError::MalformedCamera(String::from(full)))?;
        if !v.is_finite() {
            return Err(UrlCodecError::MalformedCamera(String::from(full)));
        }
        out[count] = canon_zero(v);
        count += 1;
    }
    if count != N {
        return Err(UrlCodecError::MalformedCamera(String::from(full)));
    }
    Ok(out)
}

fn fmt_num(v: f64) -> String {
    let c = canon_zero(v);
    let rounded = libm::round(c * 1e6) / 1e6;
    let s = format!("{:.6}", canon_zero(rounded));
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        String::from("0")
    } else {
        String::from(trimmed)
    }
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
    }

    #[test]
    fn empty_and_skipped_non_finite_encoding() {
        assert_eq!(encode_hash(&[], None), "");
        assert_eq!(encode_hash(&[("", 1.0), ("k", f64::NAN)], None), "");
        assert_eq!(encode_hash(&[("k", -0.0)], None), "#p=k=0");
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
