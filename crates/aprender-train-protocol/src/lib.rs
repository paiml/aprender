#![cfg_attr(test, allow(clippy::disallowed_methods))]
use core::fmt;
use core::ops::{Deref, DerefMut};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
pub mod lifecycle;
pub use lifecycle::{Interrupter, JobStateMachine, TransitionError, ALLOWED_TRANSITIONS};
/// `metadata.version` of the workspace `contracts/apr-recipe-v1.yaml`.
/// The `recipe_contract_matches_workspace` test reads that file at runtime and fails if this drifts.
pub const RECIPE_CONTRACT_VERSION: &str = "1.0.0";
/// Schema name of the recipe contract: the file stem of `contracts/apr-recipe-v1.yaml`.
pub const RECIPE_SCHEMA: &str = "apr-recipe-v1";
#[rustfmt::skip]
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm64ec", target_arch = "powerpc64"), repr(align(128)))]
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm64ec", target_arch = "powerpc64")), repr(align(64)))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CachePadded<T>(pub T);
#[rustfmt::skip]
impl<T> CachePadded<T> {
    pub const fn new(value: T) -> Self { Self(value) }
    pub fn into_inner(self) -> T { self.0 }
}
#[rustfmt::skip]
impl<T> Deref for CachePadded<T> { type Target = T; fn deref(&self) -> &T { &self.0 } }
#[rustfmt::skip]
impl<T> DerefMut for CachePadded<T> { fn deref_mut(&mut self) -> &mut T { &mut self.0 } }
#[derive(Copy, Clone, Debug, Default)]
pub struct MetricF32(pub f32);
#[rustfmt::skip]
impl PartialEq for MetricF32 {
    fn eq(&self, o: &Self) -> bool { (self.0.is_nan() && o.0.is_nan()) || self.0 == o.0 }
}
impl Eq for MetricF32 {}
#[rustfmt::skip]
impl Serialize for MetricF32 {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.0.is_nan() { s.serialize_str("NaN") }
        else if self.0.is_infinite() { s.serialize_str(if self.0.is_sign_positive() { "Inf" } else { "-Inf" }) }
        else { s.serialize_f32(self.0) }
    }
}
impl<'de> Deserialize<'de> for MetricF32 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        #[rustfmt::skip]
        impl Visitor<'_> for V {
            type Value = MetricF32;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("finite number, \"NaN\", \"Inf\", \"-Inf\", or null") }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> { Ok(MetricF32(f32::NAN)) }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> { Ok(MetricF32(v as f32)) }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> { Ok(MetricF32(v as f32)) }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                let f = v as f32;
                f.is_finite().then_some(MetricF32(f)).ok_or_else(|| E::custom("non-finite f32"))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v {
                    "NaN" => Ok(MetricF32(f32::NAN)),
                    "Inf" => Ok(MetricF32(f32::INFINITY)),
                    "-Inf" => Ok(MetricF32(f32::NEG_INFINITY)),
                    _ => Err(E::custom("expected \"NaN\", \"Inf\", or \"-Inf\"")),
                }
            }
        }
        d.deserialize_any(V)
    }
}
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Sha256Digest(pub [u8; 32]);
impl Serialize for Sha256Digest {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 64];
        for (i, &b) in self.0.iter().enumerate() {
            (buf[i * 2], buf[i * 2 + 1]) = (HEX[usize::from(b >> 4)], HEX[usize::from(b & 0x0f)]);
        }
        s.serialize_str(core::str::from_utf8(&buf).unwrap_or(""))
    }
}
#[rustfmt::skip]
fn hex_nibble(b: u8) -> Option<u8> {
    match b { b'0'..=b'9' => Some(b - b'0'), b'a'..=b'f' => Some(b - b'a' + 10), _ => None }
}
impl<'de> Deserialize<'de> for Sha256Digest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        #[rustfmt::skip]
        impl Visitor<'_> for V {
            type Value = Sha256Digest;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("64 lowercase hex characters") }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                let raw = v.as_bytes();
                if raw.len() != 64 { return Err(E::custom("expected 64 lowercase hex characters")); }
                let mut out = [0u8; 32];
                for (dst, pair) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                    let (Some(hi), Some(lo)) = (hex_nibble(pair[0]), hex_nibble(pair[1])) else { return Err(E::custom("invalid hex")); };
                    *dst = (hi << 4) | lo;
                }
                Ok(Sha256Digest(out))
            }
        }
        d.deserialize_str(V)
    }
}
#[rustfmt::skip]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InlineStr<const CAP: usize> { len: u8, buf: [u8; CAP] }
#[rustfmt::skip]
impl<const CAP: usize> Default for InlineStr<CAP> {
    fn default() -> Self { let () = Self::VALID_CAP; Self { len: 0, buf: [0; CAP] } }
}
impl<const CAP: usize> InlineStr<CAP> {
    const VALID_CAP: () = assert!(CAP <= u8::MAX as usize);
    pub fn from_trunc(s: &str) -> Self {
        let () = Self::VALID_CAP;
        let mut out = Self::default();
        if s.len() <= CAP {
            out.buf[..s.len()].copy_from_slice(s.as_bytes());
            out.len = u8::try_from(s.len()).unwrap_or(u8::MAX);
            return out;
        }
        let lim = if CAP >= 3 { CAP - 3 } else { CAP };
        let mut end = s.len().min(lim);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        out.buf[..end].copy_from_slice(&s.as_bytes()[..end]);
        if CAP >= 3 {
            out.buf[end..end + 3].copy_from_slice("…".as_bytes());
            end += 3;
        }
        out.len = u8::try_from(end).unwrap_or(u8::MAX);
        out
    }
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..(self.len as usize).min(CAP)]).unwrap_or("")
    }
}
#[rustfmt::skip]
impl<const CAP: usize> Serialize for InlineStr<CAP> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> { s.serialize_str(self.as_str()) }
}
impl<'de, const CAP: usize> Deserialize<'de> for InlineStr<CAP> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<const N: usize>;
        #[rustfmt::skip]
        impl<const N: usize> Visitor<'_> for V<N> {
            type Value = InlineStr<N>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "UTF-8 string <= {N} bytes without NUL") }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                let () = InlineStr::<N>::VALID_CAP;
                if v.len() > N || v.as_bytes().contains(&0) { return Err(E::custom("InlineStr bounds or NUL violation")); }
                let mut out = InlineStr::<N>::default();
                out.buf[..v.len()].copy_from_slice(v.as_bytes());
                out.len = u8::try_from(v.len()).map_err(|_| E::custom("length overflow"))?;
                Ok(out)
            }
        }
        d.deserialize_str(V::<CAP>)
    }
}
#[rustfmt::skip]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum JobStatus { Validating, Planned, Queued, Running, Cancelling, Succeeded, Failed, Cancelled }
#[rustfmt::skip]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum AndonCode { TelemetryOverflow, LossDivergence, NanGradient, VramOom, ThroughputDrop }
#[rustfmt::skip]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTelemetry { pub util_pct: u8, pub temp_c: u8, pub power_w: u16, pub vram_used_mib: u32, pub vram_total_mib: u32 }
#[rustfmt::skip]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TrainEventPayload {
    StateChanged { from: JobStatus, to: JobStatus },
    StepMetrics { step: u64, epoch: u32, train_loss: MetricF32, lr: MetricF32, grad_norm: MetricF32, tokens_per_sec: MetricF32 },
    EvalMetrics { step: u64, eval_loss: MetricF32, perplexity: MetricF32 },
    GpuTelemetry(GpuTelemetry),
    AndonAlert { code: AndonCode, message: InlineStr<103> },
    CheckpointSaved { step: u64, sha256: Sha256Digest, path: InlineStr<63> },
}
#[rustfmt::skip]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequencedTrainEvent { pub seq_id: u64, pub timestamp_unix_ms: u64, pub payload: TrainEventPayload }
const _: () = assert!(core::mem::size_of::<SequencedTrainEvent>() == 128);
pub mod ring;
pub use ring::{spsc_ring, spsc_ring_typed, RingFull, SpscConsumer, SpscProducer, RING_CAPACITY};
pub mod wal;
pub use wal::*;
pub mod monitor;
pub use monitor::*;
pub mod receipt;
pub use receipt::*;
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    /// A packaged .crate has no workspace root above it; the in-tree checks skip there.
    fn in_workspace() -> bool {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../Cargo.toml")
            .is_file()
    }
    #[test]
    fn recipe_contract_matches_workspace() {
        if !in_workspace() {
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../contracts/apr-recipe-v1.yaml");
        let c = provable_contracts::schema::parse_contract(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(c.metadata.version, RECIPE_CONTRACT_VERSION);
        assert_eq!(
            path.file_stem().and_then(|s| s.to_str()),
            Some(RECIPE_SCHEMA)
        );
        assert!(
            c.equations.contains_key("recipe_schema"),
            "missing recipe_schema"
        );
    }
    #[test]
    fn f_proto_001_runtime_deps_only() {
        if !in_workspace() {
            return;
        }
        let mut in_deps = false;
        let mut deps = BTreeSet::new();
        for l in include_str!("../Cargo.toml").lines().map(str::trim) {
            if l.starts_with('[') {
                in_deps = l == "[dependencies]";
            } else if in_deps && !l.is_empty() && !l.starts_with('#') {
                deps.insert(l.split(['=', '.']).next().unwrap().trim());
            }
        }
        let want = BTreeSet::from(["serde", "serde_json", "serde-saphyr"]);
        assert_eq!(deps, want);
        assert_eq!(deps.len(), 3);
    }
    #[test]
    #[rustfmt::skip]
    fn f_proto_002_event_size_and_cache_padded_align() {
        assert_eq!(core::mem::size_of::<SequencedTrainEvent>(), 128);
        let expect = if cfg!(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm64ec", target_arch = "powerpc64")) { 128 } else { 64 };
        assert_eq!(core::mem::align_of::<CachePadded<u8>>(), expect);
        assert_eq!(RECIPE_SCHEMA, "apr-recipe-v1");
        assert!(!RECIPE_CONTRACT_VERSION.is_empty());
    }
    #[test]
    fn inline_str_truncates_with_ellipsis_on_utf8_boundary() {
        assert_eq!(InlineStr::<5>::from_trunc("hello").as_str(), "hello");
        let over = InlineStr::<5>::from_trunc("hello world");
        assert!(over.as_str() == "he…" && over.as_str().ends_with('…'));
        assert_eq!(InlineStr::<5>::from_trunc("aééé").as_str(), "a…");
        assert_eq!(InlineStr::<5>::from_trunc("🦀🦀").as_str(), "…");
        assert_eq!(InlineStr::<2>::from_trunc("hello").as_str(), "he");
        assert_eq!(InlineStr::<2>::from_trunc("🦀").as_str(), "");
    }
}
