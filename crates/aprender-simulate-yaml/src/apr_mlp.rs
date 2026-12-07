//! Inline pure-byte base64 decoder and `.apr` v1/v2 MLP tensor reader.
//!
//! Zero external `base64` or `apr-format` dependencies.

use crate::error::SimYamlError;
use crate::expression::canonicalize_f64;
use sha2::{Digest, Sha256};

const BASE64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Decode a standard base64 string (ignoring ASCII whitespace) into raw bytes.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, SimYamlError> {
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut buf = [0u8; 4];
    let mut len = 0usize;
    let mut pad = 0usize;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if pad > 0 && b != b'=' {
            return Err(SimYamlError::InvalidBase64(
                "non-padding character after `=`".to_string(),
            ));
        }
        if b == b'=' {
            buf[len] = 0;
            len += 1;
            pad += 1;
        } else {
            let val = decode_b64_char(b)?;
            buf[len] = val;
            len += 1;
        }
        if len == 4 {
            flush_b64_quad(buf, pad, &mut out)?;
            len = 0;
            pad = 0;
        }
    }
    if len != 0 {
        return Err(SimYamlError::InvalidBase64(
            "input length is not a multiple of 4".to_string(),
        ));
    }
    Ok(out)
}

fn decode_b64_char(b: u8) -> Result<u8, SimYamlError> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        other => Err(SimYamlError::InvalidBase64(format!(
            "invalid base64 byte 0x{other:02x}"
        ))),
    }
}

fn flush_b64_quad(buf: [u8; 4], pad: usize, out: &mut Vec<u8>) -> Result<(), SimYamlError> {
    if pad > 2 {
        return Err(SimYamlError::InvalidBase64(
            "excessive base64 padding".to_string(),
        ));
    }
    let n = (u32::from(buf[0]) << 18)
        | (u32::from(buf[1]) << 12)
        | (u32::from(buf[2]) << 6)
        | u32::from(buf[3]);
    out.push(((n >> 16) & 0xff) as u8);
    if pad < 2 {
        out.push(((n >> 8) & 0xff) as u8);
    }
    if pad == 0 {
        out.push((n & 0xff) as u8);
    }
    Ok(())
}

/// Encode raw bytes into standard base64.
#[must_use]
pub fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(BASE64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(BASE64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(BASE64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(BASE64_TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Compute lowercase hex SHA-256 digest of a byte slice.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Single dense MLP layer (`row-major [out_dim][in_dim]` weights + `out_dim` biases).
#[derive(Debug, Clone, PartialEq)]
pub struct MlpLayer {
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Row-major `out_dim * in_dim` weights.
    pub weights: Vec<f32>,
    /// `out_dim` biases.
    pub biases: Vec<f32>,
}

/// Pure-byte `.apr` v1/v2 MLP model.
#[derive(Debug, Clone, PartialEq)]
pub struct AprMlp {
    /// Container format version (`1` for `APRN`, `2` for `APR\0`).
    pub format_version: u16,
    /// Expected input dimension.
    pub input_dim: usize,
    /// Expected output dimension.
    pub output_dim: usize,
    /// Sequential dense layers.
    pub layers: Vec<MlpLayer>,
}

impl AprMlp {
    /// Parse an `.apr` v1 (`APRN`) or v2 (`APR\0`) MLP binary buffer and optionally verify SHA-256.
    pub fn from_bytes(bytes: &[u8], expected_sha256: Option<&str>) -> Result<Self, SimYamlError> {
        if let Some(expected) = expected_sha256 {
            let actual = sha256_hex(bytes);
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(SimYamlError::Sha256Mismatch {
                    expected: expected.to_string(),
                    actual,
                });
            }
        }
        if bytes.len() < 16 {
            return Err(SimYamlError::InvalidAprModel(
                "buffer shorter than 16-byte .apr header".to_string(),
            ));
        }
        let format_version = parse_magic(&bytes[0..4], read_u16_le(bytes, 4)?)?;
        let layer_count = usize::from(read_u16_le(bytes, 6)?);
        let input_dim = read_u32_le(bytes, 8)? as usize;
        let output_dim = read_u32_le(bytes, 12)? as usize;
        if layer_count == 0 || layer_count > 8 {
            return Err(SimYamlError::InvalidAprModel(format!(
                "invalid layer count {layer_count} (must be 1..=8)"
            )));
        }
        let mut cursor = 16usize;
        let mut layers = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            let layer = read_layer(bytes, &mut cursor)?;
            layers.push(layer);
        }
        if cursor != bytes.len() {
            return Err(SimYamlError::InvalidAprModel(
                "trailing bytes after MLP layers".to_string(),
            ));
        }
        validate_dimensions(&layers, input_dim, output_dim)?;
        Ok(Self {
            format_version,
            input_dim,
            output_dim,
            layers,
        })
    }

    /// Encode this MLP into `.apr` v1 (`APRN`) binary bytes.
    #[must_use]
    pub fn to_v1_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"APRN");
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&(self.layers.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.input_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.output_dim as u32).to_le_bytes());
        for layer in &self.layers {
            out.extend_from_slice(&(layer.in_dim as u32).to_le_bytes());
            out.extend_from_slice(&(layer.out_dim as u32).to_le_bytes());
            for w in &layer.weights {
                out.extend_from_slice(&w.to_le_bytes());
            }
            for b in &layer.biases {
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        out
    }

    /// Run a deterministic forward pass using `libm::tanh` activations.
    pub fn forward(&self, inputs: &[f64]) -> Result<Vec<f64>, SimYamlError> {
        if inputs.len() != self.input_dim {
            return Err(SimYamlError::InvalidAprModel(format!(
                "input dim mismatch: expected {}, got {}",
                self.input_dim,
                inputs.len()
            )));
        }
        let mut cur: Vec<f64> = inputs.to_vec();
        for layer in &self.layers {
            let mut next = Vec::with_capacity(layer.out_dim);
            for o in 0..layer.out_dim {
                let mut acc = f64::from(layer.biases[o]);
                let row = o * layer.in_dim;
                for (i, &x) in cur.iter().enumerate() {
                    acc += f64::from(layer.weights[row + i]) * x;
                }
                let activated = canonicalize_f64(libm::tanh(acc), "apr_mlp.forward")?;
                next.push(activated);
            }
            cur = next;
        }
        Ok(cur)
    }
}

fn parse_magic(magic: &[u8], version: u16) -> Result<u16, SimYamlError> {
    match (magic, version) {
        (b"APRN", 1) => Ok(1),
        (b"APR\0", 2) => Ok(2),
        _ => Err(SimYamlError::InvalidAprModel(format!(
            "unrecognized .apr magic/version ({magic:?}, v{version})"
        ))),
    }
}

fn read_layer(bytes: &[u8], cursor: &mut usize) -> Result<MlpLayer, SimYamlError> {
    let in_dim = read_u32_le(bytes, *cursor)? as usize;
    let out_dim = read_u32_le(bytes, *cursor + 4)? as usize;
    *cursor += 8;
    if in_dim == 0 || out_dim == 0 {
        return Err(SimYamlError::InvalidAprModel(
            "layer dimensions must be non-zero".to_string(),
        ));
    }
    let weight_count = in_dim
        .checked_mul(out_dim)
        .ok_or_else(|| SimYamlError::InvalidAprModel("layer weight count overflow".to_string()))?;
    let needed_bytes = weight_count
        .checked_add(out_dim)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| SimYamlError::InvalidAprModel("layer byte size overflow".to_string()))?;
    let remaining = bytes.len().saturating_sub(*cursor);
    if needed_bytes > remaining {
        return Err(SimYamlError::InvalidAprModel(format!(
            "layer requires {needed_bytes} bytes, only {remaining} bytes available"
        )));
    }
    let mut weights = Vec::with_capacity(weight_count);
    for _ in 0..weight_count {
        let w = read_f32_le(bytes, *cursor)?;
        *cursor += 4;
        weights.push(w);
    }
    let mut biases = Vec::with_capacity(out_dim);
    for _ in 0..out_dim {
        let b = read_f32_le(bytes, *cursor)?;
        *cursor += 4;
        biases.push(b);
    }
    Ok(MlpLayer {
        in_dim,
        out_dim,
        weights,
        biases,
    })
}

fn validate_dimensions(
    layers: &[MlpLayer],
    input_dim: usize,
    output_dim: usize,
) -> Result<(), SimYamlError> {
    let mut expected_in = input_dim;
    for layer in layers {
        if layer.in_dim != expected_in {
            return Err(SimYamlError::InvalidAprModel(format!(
                "layer input dim {} does not match previous dim {expected_in}",
                layer.in_dim
            )));
        }
        expected_in = layer.out_dim;
    }
    if expected_in != output_dim {
        return Err(SimYamlError::InvalidAprModel(format!(
            "final layer output dim {expected_in} does not match header output_dim {output_dim}"
        )));
    }
    Ok(())
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, SimYamlError> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| SimYamlError::InvalidAprModel("unexpected EOF reading u16".to_string()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, SimYamlError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| SimYamlError::InvalidAprModel("unexpected EOF reading u32".to_string()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Result<f32, SimYamlError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| SimYamlError::InvalidAprModel("unexpected EOF reading f32".to_string()))?;
    let val = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
    if !val.is_finite() {
        return Err(SimYamlError::NonFinite {
            context: "apr_mlp weight/bias".to_string(),
        });
    }
    Ok(val)
}
