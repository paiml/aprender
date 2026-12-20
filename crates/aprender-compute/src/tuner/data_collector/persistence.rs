//! Persistent training data storage (T-TUNER-003, GitHub #80).
//!
//! APR binary format: `MAGIC(4) + LEN(4) + JSON(n) + CRC32(4)`.

use crate::tuner::error::TunerError;
use crate::tuner::hardware_identity::HardwareIdentity;
use crate::tuner::helpers::crc32_hash;
use serde::{Deserialize, Serialize};

use super::types::TrainingSample;
use super::TunerDataCollector;

impl TunerDataCollector {
    // ========================================================================
    // T-TUNER-003: Persistent Training Data (GitHub #80)
    // ========================================================================

    /// Training data cache path
    #[cfg(feature = "hardware-detect")]
    pub fn cache_path() -> std::path::PathBuf {
        let hw_id = Self::hardware_id();
        dirs::cache_dir()
            .unwrap_or_else(|| std::path::PathBuf::from(".cache"))
            .join("trueno")
            .join(format!("training_data_{}.apr", hw_id))
    }

    /// Generate stable hardware fingerprint (independent of runtime cgroup core quotas)
    #[cfg(feature = "hardware-detect")]
    pub fn hardware_id() -> String {
        let key = HardwareIdentity::host_cpu().key();
        format!("{:08x}", crc32_hash(key.as_bytes()))
    }

    #[cfg(feature = "hardware-detect")]
    pub fn load_or_create() -> Self {
        Self::load_or_create_at(&Self::cache_path(), &HardwareIdentity::host_cpu())
    }
    #[cfg(any(feature = "hardware-detect", test))]
    pub(crate) fn load_or_create_at(path: &std::path::Path, expected: &HardwareIdentity) -> Self {
        if !path.exists() {
            return Self::new();
        }
        match Self::load_verified(path, expected) {
            Ok(c) => c,
            Err(_) => {
                let mut c = Self::new();
                c.persist_blocked = true;
                c
            }
        }
    }
    #[cfg(any(feature = "hardware-detect", test))]
    pub(crate) fn load_verified(
        path: &std::path::Path,
        expected: &HardwareIdentity,
    ) -> Result<Self, TunerError> {
        let c = Self::load_apr(path)?;
        if c.hardware_identity.as_ref() != Some(expected) {
            return Err(TunerError::InvalidFormat(
                "hardware_identity mismatch or unbound cache".into(),
            ));
        }
        Ok(c)
    }

    /// Save training data to APR format
    pub fn save_apr<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), TunerError> {
        use std::io::Write;
        if self.persist_blocked {
            return Err(TunerError::InvalidFormat(
                "refusing to overwrite unverified or legacy cache file".into(),
            ));
        }

        // Ensure parent directory exists
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;
        }

        let json = match self.hardware_identity.as_ref() {
            Some(hw) => {
                #[derive(Serialize)]
                struct B<'a> {
                    hardware_identity: &'a HardwareIdentity,
                    samples: &'a [TrainingSample],
                }
                serde_json::to_string(&B { hardware_identity: hw, samples: &self.samples })
            }
            None => serde_json::to_string(&self.samples),
        }
        .map_err(|e| TunerError::Serialization(e.to_string()))?;
        let json_bytes = json.as_bytes();

        // Create APR format: MAGIC + LEN + JSON + CRC32
        let mut file = std::fs::File::create(path.as_ref())
            .map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;

        // Write magic bytes: "APR2" (version 2 for training data)
        file.write_all(b"APR2").map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;

        // Write length as u32 little-endian
        let len = json_bytes.len() as u32;
        file.write_all(&len.to_le_bytes())
            .map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;

        // Write JSON
        file.write_all(json_bytes).map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;

        // Write CRC32 checksum
        let checksum = crc32_hash(json_bytes);
        file.write_all(&checksum.to_le_bytes())
            .map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;

        Ok(())
    }

    /// Load training data from APR format
    pub fn load_apr<P: AsRef<std::path::Path>>(path: P) -> Result<Self, TunerError> {
        use std::io::Read;

        let mut file = std::fs::File::open(path.as_ref())
            .map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;

        // Read and verify magic
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic).map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;
        if &magic != b"APR2" {
            return Err(TunerError::InvalidFormat(format!("Expected APR2 magic, got {:?}", magic)));
        }

        // Read length
        let mut len_bytes = [0u8; 4];
        file.read_exact(&mut len_bytes)
            .map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;
        let len = u32::from_le_bytes(len_bytes) as usize;

        // Read JSON
        let mut json_bytes = vec![0u8; len];
        file.read_exact(&mut json_bytes)
            .map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;

        // Read and verify CRC32
        let mut crc_bytes = [0u8; 4];
        file.read_exact(&mut crc_bytes)
            .map_err(|e: std::io::Error| TunerError::Io(e.to_string()))?;
        let stored_crc = u32::from_le_bytes(crc_bytes);
        let computed_crc = crc32_hash(&json_bytes);

        if stored_crc != computed_crc {
            return Err(TunerError::InvalidFormat(format!(
                "CRC mismatch: stored={:08x}, computed={:08x}",
                stored_crc, computed_crc
            )));
        }

        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Stored {
            Bound { hardware_identity: HardwareIdentity, samples: Vec<TrainingSample> },
            Legacy(Vec<TrainingSample>),
        }
        let mut c = Self::new();
        match serde_json::from_slice::<Stored>(&json_bytes)
            .map_err(|e| TunerError::Serialization(e.to_string()))?
        {
            Stored::Bound { hardware_identity, samples } => {
                c = c.with_hardware_identity(hardware_identity)?;
                c.samples = samples;
            }
            Stored::Legacy(samples) => c.samples = samples,
        }
        Ok(c)
    }

    /// Append a sample to the cached training data (refuses to overwrite unverified/legacy cache)
    #[cfg(feature = "hardware-detect")]
    pub fn record_and_persist(
        &mut self,
        profiler: &crate::brick::BrickProfiler,
        config: &crate::tuner::features::RunConfig,
        kernel: crate::tuner::types::KernelType,
    ) -> Result<(), TunerError> {
        self.record_and_persist_at(&Self::cache_path(), profiler, config, kernel)
    }
    #[cfg(any(feature = "hardware-detect", test))]
    pub(crate) fn record_and_persist_at(
        &mut self,
        path: &std::path::Path,
        profiler: &crate::brick::BrickProfiler,
        config: &crate::tuner::features::RunConfig,
        kernel: crate::tuner::types::KernelType,
    ) -> Result<(), TunerError> {
        self.hardware_identity.get_or_insert_with(HardwareIdentity::host_cpu);
        self.record(profiler, config, kernel);
        self.save_apr(path)
    }

    /// Import samples from JSON
    pub fn from_json(json: &str) -> Result<Self, TunerError> {
        let samples: Vec<TrainingSample> =
            serde_json::from_str(json).map_err(|e| TunerError::Serialization(e.to_string()))?;

        let mut c = Self::new();
        c.samples = samples;
        Ok(c)
    }

    /// Import samples from the Five-Whys archive (85 labeled iterations)
    /// Bootstrap initial training data from historical analysis
    pub fn bootstrap_from_five_whys() -> Self {
        // Five-Whys archive has 85 labeled iterations from SHOWCASE-BRICK-001
        // Each iteration has: features, throughput, kernel selection, bottleneck

        // Returns empty collector -- data will be collected from real runs
        // Five-Whys archive loading is not yet implemented
        Self::new()
    }
}
