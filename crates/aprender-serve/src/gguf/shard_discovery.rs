//! #8079 / G-4: Multi-shard GGUF sibling discovery (`*-00001-of-00002.gguf`)
//! and cross-shard tensor index resolution (library surface).
//!
//! Frontier models (e.g. `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`) split
//! tensors across numbered shards (`per_layer_token_embd.weight` in shard 2).
//! This module provides the reusable discovery + index surface and
//! [`super::qwen4_split_reader::Qwen4SplitReader::open_from_shard`]; wiring
//! into the production `apr run` dense GGUF loader follows with Qwen4 forward
//! pass support in `#8079`.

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
    /// Filename carries `-NNNNN-of-MMMMM.gguf` with out-of-range shard numbering.
    InvalidShardNumbering {
        /// Offending shard path.
        path: PathBuf,
        /// Parsed 1-based shard index.
        index: usize,
        /// Parsed total shard count.
        total: usize,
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
            Self::InvalidShardNumbering { path, index, total } => write!(
                f,
                "invalid GGUF shard numbering ({index} of {total}): {}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for ShardDiscoveryError {}

fn parse_raw_shard_suffix(path: &Path) -> Option<GgufShardSpec> {
    if !path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return None;
    }
    let fname = path.file_name()?.to_str()?;
    let base_len = fname.len() - ".gguf".len();
    let base = &fname[..base_len];
    let lower_base = base.to_ascii_lowercase();
    let of_pos = lower_base.rfind("-of-")?;
    let left = &base[..of_pos];
    let total_str = &base[of_pos + 4..];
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
    Some(GgufShardSpec {
        stem: stem.to_string(),
        index,
        total,
        width: idx_str.len().max(total_str.len()),
    })
}

/// Parse `<stem>-NNNNN-of-MMMMM.gguf` (case-insensitive `-of-` / `.gguf`) from a file path,
/// returning `None` for single-file GGUFs or invalid shard bounds.
#[must_use]
pub fn parse_gguf_shard_name(path: &Path) -> Option<GgufShardSpec> {
    let spec = parse_raw_shard_suffix(path)?;
    if spec.total < 2 || spec.index == 0 || spec.index > spec.total {
        return None;
    }
    Some(spec)
}

fn scan_sibling_shards(parent: &Path, spec: &GgufShardSpec) -> BTreeMap<usize, PathBuf> {
    let mut by_index = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(parent) else {
        return by_index;
    };
    for p in entries.flatten().map(|e| e.path()).filter(|p| p.is_file()) {
        if let Some(other) = parse_gguf_shard_name(&p) {
            if other.stem.eq_ignore_ascii_case(&spec.stem) && other.total == spec.total {
                by_index.entry(other.index).or_insert(p);
            }
        }
    }
    by_index
}

/// Discover all sibling GGUF shards in order `1..=M`.
///
/// For a non-sharded `.gguf` path, returns `Ok(vec![path.to_path_buf()])`.
/// For a sharded path, matches siblings by `(stem, index, total)` across both
/// canonical zero-padded names and mixed-padding / case-variant filenames,
/// failing closed naming the expected missing shard if any is absent.
pub fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>, ShardDiscoveryError> {
    let Some(raw) = parse_raw_shard_suffix(path) else {
        return Ok(vec![path.to_path_buf()]);
    };
    if raw.total < 2 || raw.index == 0 || raw.index > raw.total {
        return Err(ShardDiscoveryError::InvalidShardNumbering {
            path: path.to_path_buf(),
            index: raw.index,
            total: raw.total,
        });
    }
    let spec = raw;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut by_index = scan_sibling_shards(parent, &spec);
    let mut shards = Vec::with_capacity(spec.total);
    for i in 1..=spec.total {
        if let Some(found) = by_index.remove(&i) {
            shards.push(found);
            continue;
        }
        let expected_path = parent.join(format!(
            "{}-{:0width$}-of-{:0width$}.gguf",
            spec.stem,
            i,
            spec.total,
            width = spec.width
        ));
        return Err(ShardDiscoveryError::MissingShard {
            expected_path,
            shard_index: i,
            total_shards: spec.total,
        });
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
