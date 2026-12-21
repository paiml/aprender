use super::TunerDataCollector;
use crate::tuner::data_collector::TrainingSample;
use crate::tuner::error::TunerError;
use crate::tuner::features::TunerFeatures;
use crate::tuner::types::{BottleneckClass, KernelType};
use std::io::Write;
use std::path::PathBuf;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("trueno_apr2_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn load_apr2_rejects_zero_and_oversized_payload_length() {
    let dir = TempDir::new("bounds");
    // Pin literal 64 MiB cap (kills MAX = 32 MiB mutant)
    assert_eq!(TunerDataCollector::MAX_APR2_PAYLOAD_BYTES, 64 * 1024 * 1024);

    for bad_len in [0u32, 64 * 1024 * 1024 + 1, u32::MAX] {
        let path = dir.0.join(format!("bad_{bad_len}.apr"));
        let mut buf = Vec::with_capacity(8);
        buf.extend_from_slice(b"APR2");
        buf.extend_from_slice(&bad_len.to_le_bytes());
        std::fs::write(&path, &buf).expect("write");

        let err =
            TunerDataCollector::load_apr(&path).expect_err("must reject out-of-bounds length");
        assert!(
            matches!(err, TunerError::InvalidFormat(ref msg) if msg.contains("out of bounds")),
            "expected InvalidFormat(out of bounds) for len={bad_len}, got {err:?}"
        );
    }

    // Exact lower (1) and upper (64 MiB) literal boundaries pass length check and hit EOF (Io)
    for ok_len in [1u32, 64 * 1024 * 1024] {
        let path = dir.0.join(format!("ok_{ok_len}_truncated.apr"));
        let mut buf = Vec::with_capacity(8);
        buf.extend_from_slice(b"APR2");
        buf.extend_from_slice(&ok_len.to_le_bytes());
        std::fs::write(&path, &buf).expect("write");
        let err = TunerDataCollector::load_apr(&path).expect_err("truncated payload must fail");
        assert!(
            matches!(err, TunerError::Io(_)),
            "expected Io EOF for literal boundary len={ok_len}, got {err:?}"
        );
    }
}

#[test]
fn save_apr2_rejects_oversized_payload_before_creating_file() {
    let dir = TempDir::new("save_bounds");
    let path = dir.0.join("oversized.apr");

    let mut collector = TunerDataCollector::new();
    collector.samples.push(TrainingSample {
        features: TunerFeatures::default(),
        throughput_tps: 100.0,
        best_kernel: KernelType::TiledQ4K,
        bottleneck: BottleneckClass::MemoryBound,
        timestamp: "2026-12-21T00:00:00Z".to_string(),
        hardware_id: "x".repeat(64 * 1024 * 1024),
    });

    let err = collector.save_apr(&path).expect_err("save_apr must reject > 64 MiB payload");
    assert!(
        matches!(err, TunerError::InvalidFormat(ref msg) if msg.contains("out of bounds")),
        "expected InvalidFormat(out of bounds), got {err:?}"
    );
    assert!(!path.exists(), "oversized save_apr must not create/truncate target file");
}

#[test]
fn load_apr2_roundtrip_and_rejects_trailing_bytes() {
    let dir = TempDir::new("trailing");
    let path = dir.0.join("valid.apr");

    let collector = TunerDataCollector::new();
    collector.save_apr(&path).expect("save_apr");
    let loaded = TunerDataCollector::load_apr(&path).expect("load_apr");
    assert_eq!(loaded.samples().len(), 0);

    // Appending a single trailing byte after CRC32 must fail closed
    let mut file = std::fs::OpenOptions::new().append(true).open(&path).expect("open");
    file.write_all(&[0x00]).expect("append trailing byte");
    drop(file);

    let err = TunerDataCollector::load_apr(&path).expect_err("trailing byte must be rejected");
    assert!(
        matches!(err, TunerError::InvalidFormat(ref msg) if msg == "Trailing bytes after APR2 CRC32"),
        "expected Trailing bytes InvalidFormat, got {err:?}"
    );
}
