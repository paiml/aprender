//! #8079 / G-4: Multi-shard GGUF sibling discovery (`*-00001-of-00002.gguf`)
//! and cross-shard tensor index resolution.
//!
//! Frontier models (e.g. `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`) split
//! tensors across numbered shards (`per_layer_token_embd.weight` in shard 2).
//! Opening shard 1 alone fails with misleading missing-tensor errors; this
//! module discovers all sibling shards `00001..=MMMMM`, fails closed naming any
//! missing shard file, and resolves tensors across the full shard set.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// Parsed components of a sharded GGUF filename (`<stem>-NNNNN-of-MMMMM.gguf`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufShardSpec {
    /// Filename prefix before `-NNNNN-of-MMMMM.gguf`.
    pub stem: String,
    /// 1-based shard index (`1..=total`).
    pub index: usize,
    /// Total number of shards (`>= 2`).
    pub total: usize,
    /// Zero-padding width (typically 5, e.g. `00001`).
    pub width: usize,
}

/// Errors returned when discovering or resolving across sharded GGUF files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardDiscoveryError {
    /// A required sibling shard file does not exist on disk.
    MissingShard {
        /// Expected path of the missing sibling shard.
        expected_path: PathBuf,
        /// 1-based index of the missing shard.
        shard_index: usize,
        /// Total expected shard count.
        total_shards: usize,
    },
    /// Same tensor name appeared in two different shards.
    DuplicateTensor {
        /// Tensor name.
        name: String,
        /// First shard index (0-based into shard list).
        first_shard: usize,
        /// Second shard index (0-based into shard list).
        second_shard: usize,
    },
    /// Required tensor was not present in any discovered shard.
    MissingTensor {
        /// Missing tensor name.
        name: String,
        /// Number of shards searched.
        shards_searched: usize,
    },
}

impl fmt::Display for ShardDiscoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingShard {
                expected_path,
                shard_index,
                total_shards,
            } => write!(
                f,
                "missing GGUF shard {shard_index}/{total_shards}: {}",
                expected_path.display()
            ),
            Self::DuplicateTensor {
                name,
                first_shard,
                second_shard,
            } => write!(
                f,
                "duplicate tensor `{name}` in shards {first_shard} and {second_shard}"
            ),
            Self::MissingTensor {
                name,
                shards_searched,
            } => write!(
                f,
                "tensor `{name}` not found across {shards_searched} GGUF shard(s)"
            ),
        }
    }
}

impl std::error::Error for ShardDiscoveryError {}

/// Parse `<stem>-NNNNN-of-MMMMM.gguf` from a file path, returning `None` for single-file GGUFs.
#[must_use]
pub fn parse_gguf_shard_name(path: &Path) -> Option<GgufShardSpec> {
    let fname = path.file_name()?.to_str()?;
    let base = fname.strip_suffix(".gguf")?;
    let (left, total_str) = base.rsplit_once("-of-")?;
    let (stem, idx_str) = left.rsplit_once('-')?;
    if stem.is_empty() || idx_str.is_empty() || total_str.is_empty() {
        return None;
    }
    if !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let index: usize = idx_str.parse().ok()?;
    let total: usize = total_str.parse().ok()?;
    if total < 2 || index == 0 || index > total {
        return None;
    }
    Some(GgufShardSpec {
        stem: stem.to_string(),
        index,
        total,
        width: idx_str.len().max(total_str.len()),
    })
}

/// Discover all sibling GGUF shards in order `1..=M`.
///
/// For a non-sharded `.gguf` path, returns `Ok(vec![path.to_path_buf()])`.
/// For a sharded path, verifies every sibling shard exists on disk and fails
/// closed naming the exact missing shard file if any is absent.
pub fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>, ShardDiscoveryError> {
    let Some(spec) = parse_gguf_shard_name(path) else {
        return Ok(vec![path.to_path_buf()]);
    };
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut shards = Vec::with_capacity(spec.total);
    for i in 1..=spec.total {
        let name = format!(
            "{}-{:0width$}-of-{:0width$}.gguf",
            spec.stem,
            i,
            spec.total,
            width = spec.width
        );
        let candidate = parent.join(name);
        if !candidate.is_file() {
            return Err(ShardDiscoveryError::MissingShard {
                expected_path: candidate,
                shard_index: i,
                total_shards: spec.total,
            });
        }
        shards.push(candidate);
    }
    Ok(shards)
}

/// Merged tensor index mapping each tensor name to its owning 0-based shard index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardedTensorIndex {
    /// Total number of shards indexed.
    pub shard_count: usize,
    /// Map of tensor name -> 0-based shard index.
    pub tensor_to_shard: BTreeMap<String, usize>,
}

impl ShardedTensorIndex {
    /// Build a merged index from per-shard tensor name lists, refusing duplicates.
    pub fn from_shard_lists(shards: &[Vec<String>]) -> Result<Self, ShardDiscoveryError> {
        let mut tensor_to_shard = BTreeMap::new();
        for (shard_idx, names) in shards.iter().enumerate() {
            for name in names {
                if let Some(&first_shard) = tensor_to_shard.get(name) {
                    return Err(ShardDiscoveryError::DuplicateTensor {
                        name: name.clone(),
                        first_shard,
                        second_shard: shard_idx,
                    });
                }
                tensor_to_shard.insert(name.clone(), shard_idx);
            }
        }
        Ok(Self {
            shard_count: shards.len(),
            tensor_to_shard,
        })
    }

    /// Resolve which 0-based shard owns `tensor_name`.
    pub fn locate(&self, tensor_name: &str) -> Result<usize, ShardDiscoveryError> {
        self.tensor_to_shard
            .get(tensor_name)
            .copied()
            .ok_or_else(|| ShardDiscoveryError::MissingTensor {
                name: tensor_name.to_string(),
                shards_searched: self.shard_count,
            })
    }
}
