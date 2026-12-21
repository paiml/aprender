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
fn save_apr2_enforces_exact_64_mib_boundary_without_truncating_existing_file() {
    let dir = TempDir::new("save_bounds");
    let exact_path = dir.0.join("exact_64mib.apr");
    let existing_path = dir.0.join("existing.apr");
    let missing_path = dir.0.join("oversized.apr");

    // Pre-write a valid APR2 file to verify oversized save_apr never truncates it
    TunerDataCollector::new().save_apr(&existing_path).expect("seed valid file");
    let sentinel = std::fs::read(&existing_path).expect("read sentinel");

    let mut collector = TunerDataCollector::new();
    collector.samples.push(TrainingSample {
        features: TunerFeatures::default(),
        throughput_tps: 100.0,
        best_kernel: KernelType::TiledQ4K,
        bottleneck: BottleneckClass::MemoryBound,
        timestamp: "2026-12-21T00:00:00Z".to_string(),
        hardware_id: String::new(),
    });
    let base_len = serde_json::to_string(&collector.samples).expect("base json").len();

    // Exact 67_108_864-byte JSON payload is accepted (kills len >= MAX mutant)
    collector.samples[0].hardware_id = "x".repeat(67_108_864 - base_len);
    assert_eq!(serde_json::to_string(&collector.samples).expect("exact json").len(), 67_108_864);
    collector.save_apr(&exact_path).expect("exact 64 MiB payload must succeed");
    assert_eq!(
        std::fs::metadata(&exact_path).expect("meta").len(),
        (4 + 4 + 67_108_864 + 4) as u64
    );

    // 67_108_865-byte JSON payload is rejected without creating missing file or truncating existing file
    collector.samples[0].hardware_id.push('x');
    assert_eq!(serde_json::to_string(&collector.samples).expect("over json").len(), 67_108_865);

    let err_missing = collector.save_apr(&missing_path).expect_err("64 MiB + 1 must fail");
    assert!(
        matches!(err_missing, TunerError::InvalidFormat(ref msg) if msg.contains("out of bounds")),
        "expected InvalidFormat(out of bounds), got {err_missing:?}"
    );
    assert!(!missing_path.exists(), "oversized save_apr must not create target file");

    let err_existing =
        collector.save_apr(&existing_path).expect_err("64 MiB + 1 over existing file must fail");
    assert!(
        matches!(err_existing, TunerError::InvalidFormat(ref msg) if msg.contains("out of bounds")),
        "expected InvalidFormat(out of bounds), got {err_existing:?}"
    );
    assert_eq!(
        std::fs::read(&existing_path).expect("read existing"),
        sentinel,
        "oversized save_apr must leave pre-existing file bytes untouched"
    );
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
