//! #8079 / G-4: Multi-shard GGUF sibling discovery (`*-00001-of-00002.gguf`)
//! and cross-shard tensor index resolution (library surface).
//!
//! Frontier models (e.g. `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`) split
//! tensors across numbered shards (`per_layer_token_embd.weight` in shard 2).
//! This module provides the reusable discovery + index surface and
//! [`super::qwen4_split_reader::Qwen4SplitReader::open_from_shard`]; wiring
//! into the production `apr run` dense GGUF loader follows with Qwen4 forward
//! pass support in `#8079`.

use super::model::MappedGGUFModel;
use super::types::{GGUFModel, GGUFValue};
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
    /// GGUF `split.count` metadata disagrees with the discovered shard count.
    SplitCountMismatch {
        /// Shard path whose metadata disagreed.
        path: PathBuf,
        /// Value declared by GGUF `split.count` metadata.
        metadata_split_count: usize,
        /// Number of shards resolved from the filename pattern.
        discovered_shards: usize,
    },
    /// Failed to open or parse a GGUF shard file.
    ShardLoadFailed {
        /// Path to the shard that failed to load.
        path: PathBuf,
        /// Underlying loader error description.
        detail: String,
    },
    /// Two sibling shard files in the same directory collide on the same shard index.
    DuplicateShard {
        /// 1-based colliding shard index.
        shard_index: usize,
        /// First colliding sibling path.
        first_path: PathBuf,
        /// Second colliding sibling path.
        second_path: PathBuf,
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
            Self::SplitCountMismatch {
                path,
                metadata_split_count,
                discovered_shards,
            } => write!(
                f,
                "GGUF split.count metadata ({metadata_split_count}) mismatches discovered shard count ({discovered_shards}) for {}",
                path.display()
            ),
            Self::ShardLoadFailed { path, detail } => {
                write!(f, "failed to load GGUF shard {}: {detail}", path.display())
            }
            Self::DuplicateShard {
                shard_index,
                first_path,
                second_path,
            } => write!(
                f,
                "duplicate GGUF shard index {shard_index}: {} conflicts with {}",
                first_path.display(),
                second_path.display()
            ),
        }
    }
}

impl std::error::Error for ShardDiscoveryError {}

fn parse_raw_shard_suffix(path: &Path) -> Result<Option<GgufShardSpec>, ShardDiscoveryError> {
    if !path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return Ok(None);
    }
    let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
        return Ok(None);
    };
    let base_len = fname.len() - ".gguf".len();
    let base = &fname[..base_len];
    let lower_base = base.to_ascii_lowercase();
    let Some(of_pos) = lower_base.rfind("-of-") else {
        return Ok(None);
    };
    let left = &base[..of_pos];
    let total_str = &base[of_pos + 4..];
    let Some((stem, idx_str)) = left.rsplit_once('-') else {
        return Ok(None);
    };
    if stem.is_empty() || idx_str.is_empty() || total_str.is_empty() {
        return Ok(None);
    }
    if !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Ok(None);
    }
    let (Ok(index_u32), Ok(total_u32)) = (idx_str.parse::<u32>(), total_str.parse::<u32>()) else {
        return Err(ShardDiscoveryError::InvalidShardNumbering {
            path: path.to_path_buf(),
            index: idx_str.parse::<u32>().map_or(usize::MAX, |v| v as usize),
            total: total_str.parse::<u32>().map_or(usize::MAX, |v| v as usize),
        });
    };
    Ok(Some(GgufShardSpec {
        stem: stem.to_string(),
        index: index_u32 as usize,
        total: total_u32 as usize,
        width: idx_str.len().max(total_str.len()),
    }))
}

/// Parse `<stem>-NNNNN-of-MMMMM.gguf` (case-insensitive `-of-` / `.gguf`) from a file path,
/// returning `None` for single-file GGUFs or invalid shard bounds.
#[must_use]
pub fn parse_gguf_shard_name(path: &Path) -> Option<GgufShardSpec> {
    let spec = parse_raw_shard_suffix(path).ok()??;
    if spec.total < 2 || spec.index == 0 || spec.index > spec.total {
        return None;
    }
    Some(spec)
}

fn scan_sibling_shards(
    parent: &Path,
    spec: &GgufShardSpec,
) -> Result<BTreeMap<usize, PathBuf>, ShardDiscoveryError> {
    let mut by_index: BTreeMap<usize, PathBuf> = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Ok(by_index);
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    for p in paths {
        if let Some(other) = parse_gguf_shard_name(&p) {
            if other.stem.eq_ignore_ascii_case(&spec.stem) && other.total == spec.total {
                if let Some(first_path) = by_index.insert(other.index, p.clone()) {
                    return Err(ShardDiscoveryError::DuplicateShard {
                        shard_index: other.index,
                        first_path,
                        second_path: p,
                    });
                }
            }
        }
    }
    Ok(by_index)
}

/// Discover all sibling GGUF shards in order `1..=M`.
///
/// For a non-sharded `.gguf` path, returns `Ok(vec![path.to_path_buf()])`.
/// For a sharded path, matches siblings by `(stem, index, total)` across both
/// canonical zero-padded names and mixed-padding / case-variant filenames,
/// failing closed naming the expected missing shard if any is absent or
/// colliding sibling paths if duplicate indices exist.
pub fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>, ShardDiscoveryError> {
    let Some(raw) = parse_raw_shard_suffix(path)? else {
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
    let mut by_index = scan_sibling_shards(parent, &spec)?;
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

/// Extract `split.count` metadata from a parsed [`GGUFModel`], if present.
#[must_use]
pub fn extract_split_count(model: &GGUFModel) -> Option<usize> {
    match model.metadata.get("split.count")? {
        GGUFValue::UInt8(v) => Some(usize::from(*v)),
        GGUFValue::UInt16(v) => Some(usize::from(*v)),
        GGUFValue::UInt32(v) => usize::try_from(*v).ok(),
        GGUFValue::UInt64(v) => usize::try_from(*v).ok(),
        GGUFValue::Int32(v) => usize::try_from(*v).ok().or(Some(0)),
        GGUFValue::Int64(v) => usize::try_from(*v).ok().or(Some(0)),
        _ => Some(0),
    }
}

/// Discover sibling GGUF shards and validate against optional `split.count` metadata.
pub fn discover_gguf_shards_checked(
    path: &Path,
    metadata_split_count: Option<usize>,
) -> Result<Vec<PathBuf>, ShardDiscoveryError> {
    let shards = discover_gguf_shards(path)?;
    if let Some(meta_count) = metadata_split_count {
        if meta_count != shards.len() {
            return Err(ShardDiscoveryError::SplitCountMismatch {
                path: path.to_path_buf(),
                metadata_split_count: meta_count,
                discovered_shards: shards.len(),
            });
        }
    }
    Ok(shards)
}

/// Resolved location of a tensor inside a multi-shard GGUF set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardTensorLocation {
    /// 0-based index into [`ShardedGgufSet::shards`].
    pub shard_index: usize,
    /// Path to the owning shard file.
    pub shard_path: PathBuf,
    /// Absolute byte offset in the owning shard (`tensor_data_start + tensor.offset`).
    pub file_offset: u64,
}

/// Validated multi-shard GGUF set with cross-shard tensor offset index (#8079).
#[derive(Debug, Clone)]
pub struct ShardedGgufSet {
    /// Ordered shard paths (`1..=N`).
    pub shards: Vec<PathBuf>,
    /// Map of tensor name -> owning shard path and byte offset.
    pub locations: BTreeMap<String, ShardTensorLocation>,
}

impl ShardedGgufSet {
    /// Open `entry_path` (shard 1, any sibling shard, or a single-file GGUF),
    /// validate `split.count` metadata against discovered sibling shards, and
    /// index all tensors across the complete shard set.
    pub fn open(entry_path: &Path) -> Result<Self, ShardDiscoveryError> {
        let entry = MappedGGUFModel::from_path(entry_path).map_err(|e| {
            ShardDiscoveryError::ShardLoadFailed {
                path: entry_path.to_path_buf(),
                detail: e.to_string(),
            }
        })?;
        let shards = discover_gguf_shards_checked(entry_path, extract_split_count(&entry.model))?;
        let mut locations = BTreeMap::new();
        for (shard_idx, shard_path) in shards.iter().enumerate() {
            let mapped = MappedGGUFModel::from_path(shard_path).map_err(|e| {
                ShardDiscoveryError::ShardLoadFailed {
                    path: shard_path.clone(),
                    detail: e.to_string(),
                }
            })?;
            if let Some(meta_count) = extract_split_count(&mapped.model) {
                if meta_count != shards.len() {
                    return Err(ShardDiscoveryError::SplitCountMismatch {
                        path: shard_path.clone(),
                        metadata_split_count: meta_count,
                        discovered_shards: shards.len(),
                    });
                }
            }
            let base = mapped.model.tensor_data_start as u64;
            for tensor in &mapped.model.tensors {
                if let Some(existing) = locations.get(&tensor.name) {
                    let prev: &ShardTensorLocation = existing;
                    return Err(ShardDiscoveryError::DuplicateTensor {
                        name: tensor.name.clone(),
                        first_shard: prev.shard_index,
                        second_shard: shard_idx,
                    });
                }
                locations.insert(
                    tensor.name.clone(),
                    ShardTensorLocation {
                        shard_index: shard_idx,
                        shard_path: shard_path.clone(),
                        file_offset: base.saturating_add(tensor.offset),
                    },
                );
            }
        }
        Ok(Self { shards, locations })
    }

    /// Locate a tensor across all discovered shards.
    pub fn locate_tensor(&self, name: &str) -> Result<&ShardTensorLocation, ShardDiscoveryError> {
        self.locations
            .get(name)
            .ok_or_else(|| ShardDiscoveryError::MissingTensor {
                name: name.to_string(),
                shards_searched: self.shards.len(),
            })
    }
}

#[cfg(test)]
#[path = "shard_discovery_tests.rs"]
mod tests;
