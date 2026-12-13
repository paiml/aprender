#![cfg_attr(test, allow(clippy::disallowed_methods))]
use core::ops::{Deref, DerefMut};
use serde::{Deserialize, Serialize};
include!(concat!(env!("OUT_DIR"), "/recipe_contract.rs"));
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
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MetricF32(pub f32);
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sha256Digest(pub [u8; 32]);
#[rustfmt::skip]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InlineStr<const CAP: usize> { len: u8, buf: [u8; CAP] }
#[rustfmt::skip]
impl<const CAP: usize> Default for InlineStr<CAP> { fn default() -> Self { Self { len: 0, buf: [0; CAP] } } }
impl<const CAP: usize> InlineStr<CAP> {
    pub fn from_trunc(s: &str) -> Self {
        let mut out = Self::default();
        let mut end = s.len().min(CAP.min(u8::MAX as usize));
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        out.buf[..end].copy_from_slice(&s.as_bytes()[..end]);
        out.len = u8::try_from(end).unwrap_or(u8::MAX);
        out
    }
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..(self.len as usize).min(CAP)]).unwrap_or("")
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
#[derive(Copy, Clone, Debug)]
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
#[derive(Copy, Clone, Debug)]
pub struct SequencedTrainEvent { pub seq_id: u64, pub timestamp_unix_ms: u64, pub payload: TrainEventPayload }
const _: () = assert!(core::mem::size_of::<SequencedTrainEvent>() == 128);
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverrideEntry(pub String, pub String);
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverrideSet(pub Vec<OverrideEntry>);
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputDigest(pub String, pub Sha256Digest);
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitStamp(pub String, pub bool);
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeV1(pub String);
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainPlan(pub RecipeV1, pub OverrideSet);
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingSnapshot(pub JobStatus, pub u64, pub MetricF32);
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptV1(pub Sha256Digest, pub JobStatus);
pub trait JobController {
    type EventRx;
    type SnapshotRx;
    fn status(&self) -> JobStatus;
    fn events(&self) -> Self::EventRx;
    fn snapshots(&self) -> Self::SnapshotRx;
    fn cancel(&self);
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    #[test]
    fn f_proto_001_runtime_deps_only() {
        let mut in_deps = false;
        let mut deps = BTreeSet::new();
        for l in include_str!("../Cargo.toml").lines().map(str::trim) {
            if l.starts_with('[') {
                in_deps = l == "[dependencies]";
            } else if in_deps && !l.is_empty() && !l.starts_with('#') {
                deps.insert(l.split(['=', '.']).next().unwrap().trim());
            }
        }
        assert_eq!(
            deps,
            BTreeSet::from(["serde", "serde_json", "serde-saphyr"])
        );
        assert_eq!(deps.len(), 3);
    }
    #[test]
    fn f_proto_002_event_size_and_cache_padded_align() {
        assert_eq!(core::mem::size_of::<SequencedTrainEvent>(), 128);
        let expect = if cfg!(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "arm64ec",
            target_arch = "powerpc64"
        )) {
            128
        } else {
            64
        };
        assert_eq!(core::mem::align_of::<CachePadded<u8>>(), expect);
        assert_eq!(RECIPE_SCHEMA, "apr-recipe-v1");
        assert!(!RECIPE_CONTRACT_VERSION.is_empty());
    }
}
