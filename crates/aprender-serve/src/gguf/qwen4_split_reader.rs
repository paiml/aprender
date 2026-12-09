//! #8307 (QWEN4-001 P5): streaming multi-shard GGUF header index and tensor slice reader.
//!
//! A Qwen4-35B-A3B GGUF ships as a `gguf-split` set of two shards, each 33–56 GiB. This
//! module opens such a set without holding any payload in memory:
//!
//! - **Opening reads headers only.** Each shard's header is parsed from a bounded prefix
//!   of the file (grown on demand up to [`MAX_HEADER_BYTES`]). No mapping is created, so
//!   nothing is faulted in or `mlock`ed at open, and the tensor payload is never read.
//! - **The index is built from the header alone.** Every tensor gets an exact
//!   [`SplitTensorLocation`]: its shard, its absolute byte offset in that shard, and its
//!   exact quantized byte length from [`tensor_byte_len`]. Each tensor is checked to lie
//!   wholly inside its shard file, so a truncated shard is refused by tensor name.
//! - **Reads touch only what is asked for.** [`Qwen4SplitReader::read_tensor_bytes`] opens
//!   the one shard that holds the tensor and reads exactly its bytes;
//!   [`Qwen4SplitReader::read_tensor_range`] reads a sub-slice of one tensor, so one row of
//!   the 11–22 GiB engram table can be read without reading the table.
//!
//! [`Qwen4SplitReader::open`] checks the generic `gguf-split` framing (`split.no`,
//! `split.count`, `split.tensors.count`, no tensor name in two shards). It does not need a
//! qwen4exp header, so it works on any split set. [`Qwen4SplitReader::open_qwen4_a3b`] adds
//! the QWEN4-001 gates: the 32K context bound, the canonical Qwen4-35B-A3B header, and the
//! LAYOUT-001 shape contract over the whole set, via [`validate_split_set`].
//!
//! The reader is safe Rust throughout. It makes no GPU, forward-pass or MTP claim: MTP
//! tensors are refused by the qwen4exp validators on the `open_qwen4_a3b` path only.

use super::ggml_type_table;
use super::qwen4exp_load::{
    refuse_non_text_file, validate_split_set, verify_qwen4_a3b_gguf, Qwen4ExpGgufMeta, SplitSet,
};
use super::types::{
    GGUFModel, GGUFValue, TensorInfo, GGUF_MAGIC, GGUF_VERSION_V2, GGUF_VERSION_V3,
};
use crate::error::{RealizarError, Result};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The `operation` name every refusal from this module carries.
const OP: &str = "qwen4_split_reader";

/// Bytes read first when parsing a shard header. Typical Qwen headers fit in this.
const HEADER_PROBE_BYTES: u64 = 1 << 20;

/// The largest header this reader will read to find the end of the metadata and tensor
/// table. A larger one is refused rather than read to the end of a 56 GiB shard.
const MAX_HEADER_BYTES: u64 = 256 << 20;

fn refuse(reason: impl Into<String>) -> RealizarError {
    RealizarError::UnsupportedOperation {
        operation: OP.to_string(),
        reason: reason.into(),
    }
}

fn io_refuse(what: &str, path: &Path, err: &std::io::Error) -> RealizarError {
    refuse(format!("{what} {}: {err}", path.display()))
}

/// Where one tensor lives in a split set: the shard, its exact byte range, and its type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitTensorLocation {
    /// The tensor name as written in the shard's tensor table.
    pub name: String,
    /// Index into the ordered shard paths (equal to the shard's `split.no`).
    pub shard_index: usize,
    /// Absolute byte offset of the tensor's first byte in its shard file
    /// (`tensor_data_start + tensor.offset`).
    pub file_offset: u64,
    /// Exact quantized byte length of the tensor (see [`tensor_byte_len`]).
    pub byte_len: u64,
    /// The ggml type id.
    pub qtype: u32,
    /// The dims in row-major order, as [`TensorInfo::dims`] stores them: the outermost dim
    /// first, and `ne0` (the innermost dim) last.
    pub dims: Vec<u64>,
}

/// Exact byte length of a tensor of ggml type `qtype` with row-major dims `dims`.
///
/// `dims` is in the order [`TensorInfo::dims`] stores them. The parser reverses GGUF's on-disk
/// order, which is `ne0` first, so the outermost dim comes first and `ne0`, the innermost dim
/// that quantized blocks run along, is the LAST entry. The block rule is ggml's
/// `ne0 % block_size == 0`, applied to `ne0` itself: a total element count that is a whole
/// number of blocks is not enough, because each row of `ne0` elements must be too.
///
/// The element count is the checked product of the dims. The byte length is
/// `(elements / block_size) * bytes_per_block`, with both figures taken from
/// [`ggml_type_table`].
///
/// # Errors
///
/// Refuses, by name, an empty dim list, a zero dimension, an element count that overflows
/// `u64`, an unknown ggml type id, an `ne0` that is not a whole number of blocks of that type,
/// and a byte count that overflows `u64`.
pub fn tensor_byte_len(qtype: u32, dims: &[u64]) -> Result<u64> {
    let Some(&ne0) = dims.last() else {
        return Err(refuse("tensor has no dimensions"));
    };
    let mut elements: u64 = 1;
    for &d in dims {
        if d == 0 {
            return Err(refuse(format!("tensor has a zero dimension in {dims:?}")));
        }
        elements = elements
            .checked_mul(d)
            .ok_or_else(|| refuse(format!("element count of dims {dims:?} overflows u64")))?;
    }
    let traits = ggml_type_table::traits(qtype)
        .ok_or_else(|| refuse(format!("unknown ggml type id {qtype}")))?;
    let block = u64::try_from(traits.blck_size)
        .map_err(|_| refuse(format!("block size of {} overflows u64", traits.name)))?;
    let type_size = u64::try_from(traits.type_size)
        .map_err(|_| refuse(format!("type size of {} overflows u64", traits.name)))?;
    if ne0 % block != 0 {
        return Err(refuse(format!(
            "ne0 {ne0} of dims {dims:?} is not a whole number of {block}-element {} blocks \
             (ggml requires ne0 % block_size == 0)",
            traits.name
        )));
    }
    (elements / block).checked_mul(type_size).ok_or_else(|| {
        refuse(format!(
            "byte length of {} tensor overflows u64",
            traits.name
        ))
    })
}

/// One shard after its header has been read: its path, its file length, and its header.
struct Shard {
    path: PathBuf,
    file_len: u64,
    model: GGUFModel,
}

/// A validated, header-indexed multi-shard GGUF set.
///
/// Holds the ordered shard paths, each shard's file length, the tensor index, and, when
/// opened through [`Qwen4SplitReader::open_qwen4_a3b`], the validated qwen4exp [`SplitSet`].
/// No tensor payload is held in memory.
#[derive(Debug)]
pub struct Qwen4SplitReader {
    shard_paths: Vec<PathBuf>,
    shard_file_lens: Vec<u64>,
    split: Option<SplitSet>,
    tensors: BTreeMap<String, SplitTensorLocation>,
}

impl Qwen4SplitReader {
    /// Open a split set from its shard paths, given in `split.no` order.
    ///
    /// Reads each shard's header only, then checks the framing and indexes every tensor.
    ///
    /// # Errors
    ///
    /// Refuses an empty path list, a file that is not GGUF v2/v3 or whose header does not
    /// parse, a vision or MTP file (see [`refuse_non_text_file`]), a shard whose `split.count`
    /// is not the number of paths given, a shard at position `i` whose `split.no` is not `i`,
    /// a tensor name that appears in two shards, a `split.tensors.count` that disagrees with
    /// the shards, a tensor whose byte length cannot be computed, and a tensor that runs past
    /// the end of its shard file (truncated payload), named by tensor.
    pub fn open(shard_paths: &[impl AsRef<Path>]) -> Result<Self> {
        let (paths, lens, models) = unzip_shards(read_shards(shard_paths)?);
        check_framing(&models)?;
        let tensors = index_tensors(&lens, &models)?;
        Ok(Self {
            shard_paths: paths,
            shard_file_lens: lens,
            split: None,
            tensors,
        })
    }

    /// Open a canonical Qwen4-35B-A3B split set at `requested_ctx`.
    ///
    /// **Returns `Err` for every input until ticket 8324 lands.** [`validate_split_set`] refuses
    /// the canonical profile's MTP tensor, so no set, canonical or not, reaches `Ok` on this path.
    /// The tests cover the refusals, not a success.
    ///
    /// Runs the QWEN4-001 gates first: the 32K context bound and the canonical header
    /// profile, verified on shard 0 by [`verify_qwen4_a3b_gguf`]. It then runs the qwen4exp
    /// split validation ([`validate_split_set`]: numbering, tensor count, duplicates, MTP
    /// refusal, LAYOUT-001 shapes) and indexes the tensors as [`Qwen4SplitReader::open`] does.
    ///
    /// # Errors
    ///
    /// Everything [`Qwen4SplitReader::open`] refuses, plus a `requested_ctx` outside
    /// `1..=32768` or above the trained context, a shard 0 that is not the canonical
    /// Qwen4-35B-A3B header, and any qwen4exp split or shape-contract failure. The canonical
    /// profile has one MTP layer, and [`validate_split_set`] refuses MTP tensors, so no
    /// canonical set opens on this path yet: the MTP refusal is the last gate reached.
    pub fn open_qwen4_a3b(shard_paths: &[impl AsRef<Path>], requested_ctx: u64) -> Result<Self> {
        let (paths, lens, models) = unzip_shards(read_shards(shard_paths)?);
        let shard0 = models
            .first()
            .ok_or_else(|| refuse("no shard paths given"))?;
        verify_qwen4_a3b_gguf(shard0, requested_ctx)?;
        check_framing(&models)?;
        let split = validate_split_set(&models)?;
        let tensors = index_tensors(&lens, &models)?;
        Ok(Self {
            shard_paths: paths,
            shard_file_lens: lens,
            split: Some(split),
            tensors,
        })
    }

    /// Number of shards in the set.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    /// Number of tensors across the set.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// The file length of shard `shard_index`, as measured when it was opened.
    #[must_use]
    pub fn shard_file_len(&self, shard_index: usize) -> Option<u64> {
        self.shard_file_lens.get(shard_index).copied()
    }

    /// The location of tensor `name`, or `None` when the set has no such tensor.
    #[must_use]
    pub fn locate(&self, name: &str) -> Option<&SplitTensorLocation> {
        self.tensors.get(name)
    }

    /// Every tensor name, in sorted order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.tensors.keys().map(String::as_str)
    }

    /// The validated qwen4exp split set, present only when opened by
    /// [`Qwen4SplitReader::open_qwen4_a3b`].
    #[must_use]
    pub fn split_set(&self) -> Option<&SplitSet> {
        self.split.as_ref()
    }

    /// The validated qwen4exp hyperparameters, present only when opened by
    /// [`Qwen4SplitReader::open_qwen4_a3b`].
    #[must_use]
    pub fn qwen4_meta(&self) -> Option<&Qwen4ExpGgufMeta> {
        self.split.as_ref().map(|s| &s.meta)
    }

    /// Read the whole of tensor `name` into memory, from its shard file only.
    ///
    /// # Errors
    ///
    /// Refuses an unknown tensor name, a byte length that does not fit `usize`, an I/O error
    /// opening or seeking the shard, and a short read.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let loc = self.require(name)?;
        let len = usize::try_from(loc.byte_len).map_err(|_| {
            refuse(format!(
                "tensor {name} is {} bytes, too large for this platform",
                loc.byte_len
            ))
        })?;
        self.read_at(loc.shard_index, loc.file_offset, len)
    }

    /// Read `len` bytes of tensor `name` starting `byte_offset` bytes into it.
    ///
    /// # Errors
    ///
    /// Refuses an unknown tensor name, a range that runs past the tensor's `byte_len` (or whose
    /// end overflows `u64`), and any I/O error or short read from its shard.
    pub fn read_tensor_range(&self, name: &str, byte_offset: u64, len: usize) -> Result<Vec<u8>> {
        let loc = self.require(name)?;
        let len_u64 = u64::try_from(len).map_err(|_| refuse("range length overflows u64"))?;
        let end = byte_offset
            .checked_add(len_u64)
            .ok_or_else(|| refuse(format!("range of tensor {name} overflows u64")))?;
        if end > loc.byte_len {
            return Err(refuse(format!(
                "range {byte_offset}+{len} is outside tensor {name} of {} bytes",
                loc.byte_len
            )));
        }
        let start = loc
            .file_offset
            .checked_add(byte_offset)
            .ok_or_else(|| refuse(format!("file offset of tensor {name} overflows u64")))?;
        self.read_at(loc.shard_index, start, len)
    }

    fn require(&self, name: &str) -> Result<&SplitTensorLocation> {
        self.locate(name)
            .ok_or_else(|| refuse(format!("no tensor named {name} in the split set")))
    }

    /// Read exactly `len` bytes at `offset` of shard `shard_index`, opening that shard only.
    fn read_at(&self, shard_index: usize, offset: u64, len: usize) -> Result<Vec<u8>> {
        let path = self
            .shard_paths
            .get(shard_index)
            .ok_or_else(|| refuse(format!("shard index {shard_index} is out of range")))?;
        let mut file = File::open(path).map_err(|e| io_refuse("open", path, &e))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| io_refuse("seek in", path, &e))?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf)
            .map_err(|e| io_refuse("short or failed read from", path, &e))?;
        Ok(buf)
    }
}

/// Read the header of every shard, in the order given.
fn read_shards(shard_paths: &[impl AsRef<Path>]) -> Result<Vec<Shard>> {
    if shard_paths.is_empty() {
        return Err(refuse("no shard paths given"));
    }
    shard_paths
        .iter()
        .map(|p| {
            let path = p.as_ref();
            let (file_len, model) = read_shard_header(path)?;
            refuse_non_text_file(path, &model)?;
            Ok(Shard {
                path: path.to_path_buf(),
                file_len,
                model,
            })
        })
        .collect()
}

/// Split the shards into their paths, file lengths and headers, keeping the order.
fn unzip_shards(shards: Vec<Shard>) -> (Vec<PathBuf>, Vec<u64>, Vec<GGUFModel>) {
    let mut paths = Vec::with_capacity(shards.len());
    let mut lens = Vec::with_capacity(shards.len());
    let mut models = Vec::with_capacity(shards.len());
    for s in shards {
        paths.push(s.path);
        lens.push(s.file_len);
        models.push(s.model);
    }
    (paths, lens, models)
}

/// Parse one shard's header from a prefix of the file, never its payload.
///
/// Checks the magic and version first, so a file that is not GGUF is refused at once. The
/// prefix then doubles until the header parses, up to [`MAX_HEADER_BYTES`].
fn read_shard_header(path: &Path) -> Result<(u64, GGUFModel)> {
    read_shard_header_with(path, HEADER_PROBE_BYTES, MAX_HEADER_BYTES)
        .map(|(file_len, model, _)| (file_len, model))
}

/// [`read_shard_header`] with the first probe and the ceiling as parameters, so the growth and
/// the over-ceiling refusal can be tested at small sizes. Also returns the length of the prefix
/// that finally parsed, which is the number of bytes read from the file for the header.
fn read_shard_header_with(
    path: &Path,
    first_probe: u64,
    max_header: u64,
) -> Result<(u64, GGUFModel, u64)> {
    let mut file = File::open(path).map_err(|e| io_refuse("open", path, &e))?;
    let file_len = file
        .metadata()
        .map_err(|e| io_refuse("stat", path, &e))?
        .len();
    let mut head = [0u8; 8];
    file.read_exact(&mut head)
        .map_err(|_| refuse(format!("{} is shorter than a GGUF header", path.display())))?;
    let [m0, m1, m2, m3, v0, v1, v2, v3] = head;
    let magic = u32::from_le_bytes([m0, m1, m2, m3]);
    let version = u32::from_le_bytes([v0, v1, v2, v3]);
    if magic != GGUF_MAGIC {
        return Err(refuse(format!(
            "{} is not a GGUF file (magic 0x{magic:08X})",
            path.display()
        )));
    }
    if version != GGUF_VERSION_V2 && version != GGUF_VERSION_V3 {
        return Err(refuse(format!(
            "{} has unsupported GGUF version {version}",
            path.display()
        )));
    }
    let ceiling = file_len.min(max_header);
    let mut probe = first_probe.min(ceiling);
    loop {
        let bytes = read_prefix(&mut file, path, probe)?;
        match GGUFModel::from_bytes(&bytes) {
            Ok(model) => return Ok((file_len, model, probe)),
            Err(_) if probe < ceiling => probe = probe.saturating_mul(2).clamp(1, ceiling),
            Err(e) => {
                return Err(refuse(format!(
                    "{} header does not parse within {probe} bytes: {e}",
                    path.display()
                )))
            },
        }
    }
}

/// The first `len` bytes of `file`, read from offset 0.
fn read_prefix(file: &mut File, path: &Path, len: u64) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| io_refuse("seek in", path, &e))?;
    let mut bytes = Vec::new();
    (&mut *file)
        .take(len)
        .read_to_end(&mut bytes)
        .map_err(|e| io_refuse("read header of", path, &e))?;
    Ok(bytes)
}

/// A metadata value as an unsigned integer, for the `split.*` keys.
fn metadata_u64(v: &GGUFValue) -> Option<u64> {
    match v {
        GGUFValue::UInt8(x) => Some(u64::from(*x)),
        GGUFValue::UInt16(x) => Some(u64::from(*x)),
        GGUFValue::UInt32(x) => Some(u64::from(*x)),
        GGUFValue::UInt64(x) => Some(*x),
        GGUFValue::Int32(x) => u64::try_from(*x).ok(),
        GGUFValue::Int64(x) => u64::try_from(*x).ok(),
        _ => None,
    }
}

fn split_u64(model: &GGUFModel, key: &str) -> Result<u64> {
    model
        .metadata
        .get(key)
        .and_then(metadata_u64)
        .ok_or_else(|| refuse(format!("shard is missing split key {key}")))
}

/// Check one shard's split keys and register its tensor names into `seen`.
fn check_one_shard<'a>(
    idx: usize,
    m: &'a GGUFModel,
    shard_count: u64,
    declared: u64,
    seen: &mut HashSet<&'a str>,
) -> Result<u64> {
    let count = split_u64(m, "split.count")?;
    if count != shard_count {
        return Err(refuse(format!(
            "split.count is {count} but {shard_count} shard path(s) were given"
        )));
    }
    let no = split_u64(m, "split.no")?;
    let expected = u64::try_from(idx).map_err(|_| refuse("shard index overflows u64"))?;
    if no != expected {
        return Err(refuse(format!(
            "shard at position {idx} declares split.no {no}; shards must be given in split.no order"
        )));
    }
    let tensors_declared = split_u64(m, "split.tensors.count")?;
    if tensors_declared != declared {
        return Err(refuse(format!(
            "split.tensors.count disagrees: shard 0 declares {declared} but shard {idx} declares {tensors_declared}"
        )));
    }
    let mut this_shard: HashSet<&'a str> = HashSet::new();
    for t in &m.tensors {
        if !this_shard.insert(t.name.as_str()) {
            return Err(refuse(format!(
                "tensor {} appears twice in shard {idx}",
                t.name
            )));
        }
    }
    for t in &m.tensors {
        if !seen.insert(t.name.as_str()) {
            return Err(refuse(format!(
                "tensor {} appears in more than one shard",
                t.name
            )));
        }
    }
    u64::try_from(m.tensors.len()).map_err(|_| refuse("tensor count overflows u64"))
}

/// Check the split framing: shard `i` declares `split.no == i`, every shard declares the
/// number of paths given as `split.count` and the same `split.tensors.count`, no tensor name
/// is in two shards, and the shards hold exactly the declared number of tensors.
fn check_framing(models: &[GGUFModel]) -> Result<()> {
    let first = models
        .first()
        .ok_or_else(|| refuse("no shard paths given"))?;
    let declared = split_u64(first, "split.tensors.count")?;
    let shard_count =
        u64::try_from(models.len()).map_err(|_| refuse("shard count overflows u64"))?;
    let mut seen: HashSet<&str> = HashSet::new();
    let mut total: u64 = 0;
    for (idx, m) in models.iter().enumerate() {
        let n = check_one_shard(idx, m, shard_count, declared, &mut seen)?;
        total = total
            .checked_add(n)
            .ok_or_else(|| refuse("tensor total overflows u64"))?;
    }
    if total != declared {
        return Err(refuse(format!(
            "split.tensors.count is {declared} but the shards hold {total}"
        )));
    }
    Ok(())
}

/// Index every tensor of every shard with its exact location.
fn index_tensors(
    lens: &[u64],
    models: &[GGUFModel],
) -> Result<BTreeMap<String, SplitTensorLocation>> {
    let mut map = BTreeMap::new();
    for (shard_index, (shard_len, model)) in lens.iter().zip(models).enumerate() {
        let data_start = u64::try_from(model.tensor_data_start)
            .map_err(|_| refuse("tensor data start overflows u64"))?;
        for t in &model.tensors {
            let loc = locate_tensor(shard_index, *shard_len, data_start, t)?;
            map.insert(t.name.clone(), loc);
        }
    }
    Ok(map)
}

/// The location of one tensor, refusing a range that runs past the end of its shard.
fn locate_tensor(
    shard_index: usize,
    shard_len: u64,
    data_start: u64,
    t: &TensorInfo,
) -> Result<SplitTensorLocation> {
    let byte_len =
        tensor_byte_len(t.qtype, &t.dims).map_err(|e| refuse(format!("tensor {}: {e}", t.name)))?;
    let file_offset = data_start
        .checked_add(t.offset)
        .ok_or_else(|| refuse(format!("tensor {} offset overflows u64", t.name)))?;
    let end = file_offset
        .checked_add(byte_len)
        .ok_or_else(|| refuse(format!("tensor {} end overflows u64", t.name)))?;
    if end > shard_len {
        return Err(refuse(format!(
            "tensor {} ends at byte {end}, past the {shard_len}-byte shard {shard_index} (truncated payload?)",
            t.name
        )));
    }
    Ok(SplitTensorLocation {
        name: t.name.clone(),
        shard_index,
        file_offset,
        byte_len,
        qtype: t.qtype,
        dims: t.dims.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_exp::{CONFIG_MISMATCH_ID, CTX_REFUSAL_ID, MTP_REFUSAL_ID};
    use std::fs;

    /// The tensor data alignment the fixture writer uses (GGUF's default `general.alignment`).
    const TENSOR_ALIGNMENT: usize = 32;

    /// A scratch directory under the system temp dir, removed on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!("qwen4-split-{}-{tag}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).expect("create scratch dir");
            Self(p)
        }

        fn file(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// One tensor to write: name, ggml type id, dims in on-disk (ggml, `ne0`-first) order, and
    /// its raw bytes.
    struct Spec {
        name: &'static str,
        qtype: u32,
        dims: Vec<u64>,
        data: Vec<u8>,
    }

    /// One metadata key to write.
    enum Kv {
        U32(&'static str, u32),
        Str(&'static str, String),
        U32s(&'static str, Vec<u32>),
    }

    /// Deterministic bytes: `seed` plus the index, wrapping.
    fn pattern(seed: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add(u8::try_from(i % 251).expect("fits in u8")))
            .collect()
    }

    fn align_up(n: usize, a: usize) -> usize {
        n.div_ceil(a) * a
    }

    fn put_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&u64::try_from(s.len()).expect("len").to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    /// One metadata key in GGUF encoding: UINT32 (4), STRING (8), or ARRAY (9) of UINT32.
    fn put_kv(buf: &mut Vec<u8>, kv: &Kv) {
        const T_U32: u32 = 4;
        const T_STRING: u32 = 8;
        const T_ARRAY: u32 = 9;
        match kv {
            Kv::U32(k, v) => {
                put_string(buf, k);
                buf.extend_from_slice(&T_U32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            },
            Kv::Str(k, v) => {
                put_string(buf, k);
                buf.extend_from_slice(&T_STRING.to_le_bytes());
                put_string(buf, v);
            },
            Kv::U32s(k, vs) => {
                put_string(buf, k);
                buf.extend_from_slice(&T_ARRAY.to_le_bytes());
                buf.extend_from_slice(&T_U32.to_le_bytes());
                buf.extend_from_slice(&u64::try_from(vs.len()).expect("len").to_le_bytes());
                for v in vs {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            },
        }
    }

    /// Write one GGUF v3 file with the given metadata and tensors. Each tensor's data is
    /// aligned to [`TENSOR_ALIGNMENT`] inside the data region, and no padding follows the last
    /// tensor, so the last tensor ends exactly at end of file. Returns the data start.
    fn write_gguf(path: &Path, kvs: &[Kv], specs: &[Spec]) -> u64 {
        let mut rel = Vec::with_capacity(specs.len());
        let mut cursor = 0usize;
        for s in specs {
            let off = align_up(cursor, TENSOR_ALIGNMENT);
            rel.push(off);
            cursor = off + s.data.len();
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&u64::try_from(specs.len()).expect("count").to_le_bytes());
        buf.extend_from_slice(&u64::try_from(kvs.len()).expect("count").to_le_bytes());
        for kv in kvs {
            put_kv(&mut buf, kv);
        }
        for (s, off) in specs.iter().zip(&rel) {
            put_string(&mut buf, s.name);
            buf.extend_from_slice(&u32::try_from(s.dims.len()).expect("dims").to_le_bytes());
            for d in &s.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&s.qtype.to_le_bytes());
            buf.extend_from_slice(&u64::try_from(*off).expect("offset").to_le_bytes());
        }
        let data_start = align_up(buf.len(), TENSOR_ALIGNMENT);
        buf.resize(data_start, 0);
        for (s, off) in specs.iter().zip(&rel) {
            buf.resize(data_start + off, 0);
            buf.extend_from_slice(&s.data);
        }
        fs::write(path, &buf).expect("write shard");
        u64::try_from(data_start).expect("data start")
    }

    /// The three `split.*` keys of shard `split_no` of `split_count`, declaring `total` tensors.
    fn split_kvs(split_no: u32, split_count: u32, total: u32) -> Vec<Kv> {
        vec![
            Kv::U32("split.no", split_no),
            Kv::U32("split.count", split_count),
            Kv::U32("split.tensors.count", total),
        ]
    }

    fn write_shard(
        path: &Path,
        split_no: u32,
        split_count: u32,
        total: u32,
        specs: &[Spec],
    ) -> u64 {
        write_gguf(path, &split_kvs(split_no, split_count, total), specs)
    }

    /// Two shards: shard 0 = {a.f32, b.q8}, shard 1 = {c.q8}. Returns the two data starts.
    fn write_two_shards(dir: &TempDir) -> (PathBuf, PathBuf, u64, u64) {
        let p0 = dir.file("split-00001-of-00002.gguf");
        let p1 = dir.file("split-00002-of-00002.gguf");
        let d0 = write_shard(
            &p0,
            0,
            2,
            3,
            &[
                Spec {
                    name: "a.f32",
                    qtype: 0,
                    dims: vec![4],
                    data: pattern(1, 16),
                },
                Spec {
                    name: "b.q8",
                    qtype: 8,
                    dims: vec![64],
                    data: pattern(2, 68),
                },
            ],
        );
        let d1 = write_shard(
            &p1,
            1,
            2,
            3,
            &[Spec {
                name: "c.q8",
                qtype: 8,
                dims: vec![64],
                data: pattern(3, 68),
            }],
        );
        (p0, p1, d0, d1)
    }

    /// Shard 0 of a canonical Qwen4-35B-A3B set: the header of `Qwen4Variant::A3b35b` (the
    /// values `qwen4_exp` pins and `qwen4exp_load` reads through the same keys), with the
    /// trained context and the attention head count as the knobs a test changes. `total` is
    /// the declared tensor count.
    fn canonical_shard0_kvs(total: u32, context_length: Option<u32>, heads: u32) -> Vec<Kv> {
        let mut kvs = split_kvs(0, 2, total);
        kvs.extend([
            Kv::Str("general.architecture", "qwen4exp".to_string()),
            Kv::U32("qwen4exp.block_count", 41),
            Kv::U32("qwen4exp.nextn_predict_layers", 1),
            Kv::U32("qwen4exp.embedding_length", 2048),
            Kv::U32("qwen4exp.attention.head_count", heads),
            Kv::U32("qwen4exp.attention.head_count_kv", 2),
            Kv::U32("qwen4exp.attention.key_length", 256),
            Kv::U32("qwen4exp.attention.value_length", 256),
            Kv::U32("qwen4exp.expert_count", 256),
            Kv::U32("qwen4exp.expert_used_count", 8),
            Kv::U32("qwen4exp.expert_feed_forward_length", 512),
            Kv::U32("qwen4exp.expert_shared_feed_forward_length", 512),
            Kv::U32("qwen4exp.ssm.conv_kernel", 4),
            Kv::U32("qwen4exp.ssm.inner_size", 4096),
            Kv::U32("qwen4exp.ssm.state_size", 128),
            Kv::U32("qwen4exp.ssm.time_step_rank", 32),
            Kv::U32("qwen4exp.ssm.group_count", 16),
            Kv::U32("qwen4exp.hyper_connection.count", 4),
            Kv::U32("qwen4exp.hyper_connection.low_rank", 256),
            Kv::U32("qwen4exp.attention.indexer.head_count", 4),
            Kv::U32("qwen4exp.attention.indexer.key_length", 128),
            Kv::U32("qwen4exp.attention.indexer.top_k", 2048),
            Kv::U32("qwen4exp.full_attention_interval", 4),
            Kv::U32s("qwen4exp.ple.layers", vec![1]),
            Kv::U32("qwen4exp.ple.ngram_size", 3),
            Kv::U32("qwen4exp.ple.heads_per_ngram", 4),
            Kv::U32("qwen4exp.ple.conv_kernel", 4),
            Kv::U32("qwen4exp.ple.eos_token_id", 2),
            Kv::U32("qwen4exp.embedding_length_per_layer_input", 256),
            Kv::U32s("qwen4exp.ple.layer_multipliers", vec![3, 5, 7]),
            Kv::U32s("qwen4exp.ple.head_offsets", vec![0, 1, 2, 3, 4, 5, 6, 7]),
            Kv::U32s("qwen4exp.ple.head_vocab_sizes", vec![1; 8]),
        ]);
        if let Some(c) = context_length {
            kvs.push(Kv::U32("qwen4exp.context_length", c));
        }
        kvs
    }

    /// Make `path` exactly long enough for the one tensor `spec` (at offset 0 of the data
    /// region starting at `data_start`), without writing its bytes: the file is sparse, so the
    /// payload reads as zeros and costs no disk. The index needs the bytes to exist, not their
    /// content.
    fn size_payload(path: &Path, data_start: u64, spec: &Spec) {
        let len = data_start + tensor_byte_len(spec.qtype, &spec.dims).expect("fixture byte len");
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open shard for sizing")
            .set_len(len)
            .expect("size sparse payload");
    }

    /// A two-shard canonical A3B set. Shard 0 holds the header and `token_embd.weight`, an F16
    /// `[2048, 248320]` tensor of about 1 GB; shard 1 holds `blk.40.nextn.eh_proj.weight`, the
    /// one MTP layer, when `with_mtp` is set. Each tensor's payload is sized sparsely to its
    /// exact byte length, so the index's truncation check sees a whole payload and no open
    /// writes or reads one.
    fn write_canonical_set(
        dir: &TempDir,
        context_length: Option<u32>,
        heads: u32,
        with_mtp: bool,
    ) -> (PathBuf, PathBuf) {
        let p0 = dir.file("split-00001-of-00002.gguf");
        let p1 = dir.file("split-00002-of-00002.gguf");
        let total: u32 = if with_mtp { 2 } else { 1 };
        let token = Spec {
            name: "token_embd.weight",
            qtype: 1,
            dims: vec![2048, 248_320],
            data: Vec::new(),
        };
        let d0 = write_gguf(
            &p0,
            &canonical_shard0_kvs(total, context_length, heads),
            std::slice::from_ref(&token),
        );
        size_payload(&p0, d0, &token);
        if with_mtp {
            let mtp = Spec {
                name: "blk.40.nextn.eh_proj.weight",
                qtype: 0,
                dims: vec![4096, 2048],
                data: Vec::new(),
            };
            let d1 = write_gguf(&p1, &split_kvs(1, 2, total), std::slice::from_ref(&mtp));
            size_payload(&p1, d1, &mtp);
        } else {
            write_shard(&p1, 1, 2, total, &[]);
        }
        (p0, p1)
    }

    #[test]
    fn open_two_shard_synthetic_gguf_and_read_exact_tensor_bytes() {
        let dir = TempDir::new("two-shard");
        let (p0, p1, d0, d1) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1]).expect("two-shard set opens");
        assert_eq!(r.shard_count(), 2);
        assert_eq!(r.tensor_count(), 3);
        assert_eq!(
            r.locate("a.f32"),
            Some(&SplitTensorLocation {
                name: "a.f32".to_string(),
                shard_index: 0,
                file_offset: d0,
                byte_len: 16,
                qtype: 0,
                dims: vec![4],
            })
        );
        // b.q8 sits at the next 32-byte boundary after a.f32's 16 bytes.
        let b = r.locate("b.q8").expect("b.q8 indexed");
        assert_eq!((b.shard_index, b.file_offset, b.byte_len), (0, d0 + 32, 68));
        let c = r.locate("c.q8").expect("c.q8 indexed");
        assert_eq!((c.shard_index, c.file_offset, c.byte_len), (1, d1, 68));
        assert_eq!(r.read_tensor_bytes("a.f32").expect("a.f32"), pattern(1, 16));
        assert_eq!(r.read_tensor_bytes("b.q8").expect("b.q8"), pattern(2, 68));
        assert_eq!(r.read_tensor_bytes("c.q8").expect("c.q8"), pattern(3, 68));
        let names: Vec<&str> = r.tensor_names().collect();
        assert_eq!(names, vec!["a.f32", "b.q8", "c.q8"]);
        assert!(r.split_set().is_none(), "plain open has no qwen4exp set");
    }

    #[test]
    fn read_tensor_range_reads_exact_subslice_and_refuses_oob() {
        let dir = TempDir::new("range");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1]).expect("opens");
        let full = pattern(2, 68);
        let mid = r.read_tensor_range("b.q8", 34, 34).expect("middle block");
        assert_eq!(mid.len(), 34);
        assert_eq!(mid, full[34..68].to_vec());
        let past = r
            .read_tensor_range("b.q8", 60, 9)
            .expect_err("past byte_len");
        assert!(past.to_string().contains("outside tensor b.q8"), "{past}");
        let overflow = r
            .read_tensor_range("b.q8", u64::MAX, 1)
            .expect_err("u64 overflow");
        assert!(overflow.to_string().contains("overflows u64"), "{overflow}");
        let unknown = r
            .read_tensor_range("no.such", 0, 1)
            .expect_err("unknown name");
        assert!(unknown.to_string().contains("no tensor named no.such"));
    }

    #[test]
    fn tensor_byte_len_matches_f32_f16_q8_0_q4_k_and_refuses_invalid() {
        assert_eq!(tensor_byte_len(0, &[10]).expect("F32"), 40);
        assert_eq!(tensor_byte_len(1, &[10]).expect("F16"), 20);
        assert_eq!(tensor_byte_len(8, &[64]).expect("Q8_0"), 2 * 34);
        assert_eq!(tensor_byte_len(8, &[2, 32]).expect("Q8_0 2-D"), 2 * 34);
        assert_eq!(tensor_byte_len(12, &[512]).expect("Q4_K"), 2 * 144);
        assert!(tensor_byte_len(0, &[]).is_err(), "empty dims");
        assert!(tensor_byte_len(0, &[0]).is_err(), "zero dim");
        assert!(tensor_byte_len(0, &[4, 0]).is_err(), "zero dim later");
        let indiv = tensor_byte_len(8, &[33]).expect_err("33 is not a whole Q8_0 block");
        assert!(indiv.to_string().contains("Q8_0"), "named: {indiv}");
        let unknown = tensor_byte_len(4242, &[32]).expect_err("unknown type");
        assert!(unknown.to_string().contains("4242"), "named: {unknown}");
        assert!(
            tensor_byte_len(0, &[u64::MAX, u64::MAX]).is_err(),
            "overflow"
        );
    }

    /// `ne0` is the LAST row-major dim. Row-major `[32, 33]` has `ne0 = 33`: 1056 elements, a
    /// whole number of Q8_0 blocks, but each 33-element row is not, so it is refused. Row-major
    /// `[33, 32]` has `ne0 = 32` and is accepted as 33 blocks of 34 bytes.
    #[test]
    fn tensor_byte_len_refuses_ne0_that_is_not_whole_blocks() {
        let err = tensor_byte_len(8, &[32, 33]).expect_err("ne0 33 is not a whole Q8_0 block");
        assert!(err.to_string().contains("ne0 33"), "{err}");
        assert!(err.to_string().contains("Q8_0"), "{err}");
        assert_eq!(tensor_byte_len(8, &[33, 32]).expect("ne0 32"), 33 * 34);
    }

    #[test]
    fn refuses_a_q8_0_tensor_whose_ne0_is_not_whole_blocks_by_name() {
        let dir = TempDir::new("ne0-refused");
        let p = dir.file("ne0.gguf");
        // On disk the dims are ne0 first: ne0 = 33, which is not a whole Q8_0 block.
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "w.q8",
                qtype: 8,
                dims: vec![33, 32],
                data: Vec::new(),
            }],
        );
        let err = Qwen4SplitReader::open(&[p]).expect_err("ne0 33 refused");
        assert!(err.to_string().contains("tensor w.q8"), "{err}");
        assert!(err.to_string().contains("ne0 33"), "{err}");
    }

    #[test]
    fn accepts_a_q8_0_tensor_whose_ne0_is_whole_blocks_and_reads_it_back() {
        let dir = TempDir::new("ne0-accepted");
        let p = dir.file("ne0.gguf");
        // On disk ne0 = 32, so 33 rows of one block each: 33 * 34 = 1122 bytes.
        let data = pattern(6, 33 * 34);
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "w.q8",
                qtype: 8,
                dims: vec![32, 33],
                data: data.clone(),
            }],
        );
        let r = Qwen4SplitReader::open(&[p]).expect("ne0 32 is whole blocks");
        assert_eq!(r.locate("w.q8").map(|l| l.byte_len), Some(1122));
        assert_eq!(r.read_tensor_bytes("w.q8").expect("bytes"), data);
    }

    #[test]
    fn refuses_truncated_payload_by_tensor_name() {
        let dir = TempDir::new("truncated");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let len = fs::metadata(&p1).expect("stat").len();
        let f = fs::OpenOptions::new().write(true).open(&p1).expect("open");
        f.set_len(len - 1).expect("truncate shard 1 by one byte");
        let err = Qwen4SplitReader::open(&[p0, p1]).expect_err("truncated shard refused");
        assert!(
            err.to_string().contains("tensor c.q8 ends at byte"),
            "{err}"
        );
        assert!(err.to_string().contains("truncated payload"), "{err}");
    }

    #[test]
    fn refuses_duplicate_tensor_across_shards() {
        let dir = TempDir::new("duplicate");
        let p0 = dir.file("s0.gguf");
        let p1 = dir.file("s1.gguf");
        write_shard(
            &p0,
            0,
            2,
            3,
            &[
                Spec {
                    name: "a.f32",
                    qtype: 0,
                    dims: vec![4],
                    data: pattern(1, 16),
                },
                Spec {
                    name: "b.q8",
                    qtype: 8,
                    dims: vec![64],
                    data: pattern(2, 68),
                },
            ],
        );
        write_shard(
            &p1,
            1,
            2,
            3,
            &[Spec {
                name: "a.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(9, 16),
            }],
        );
        let err = Qwen4SplitReader::open(&[p0, p1]).expect_err("duplicate refused");
        assert!(err.to_string().contains("a.f32"), "named: {err}");
        assert!(err.to_string().contains("more than one shard"), "{err}");
        assert!(!err.to_string().contains("appears twice"), "{err}");
    }

    /// The same name twice in ONE shard is reported as such, not as a cross-shard duplicate.
    #[test]
    fn refuses_a_tensor_name_twice_within_one_shard_as_twice_in_that_shard() {
        let dir = TempDir::new("duplicate-one-shard");
        let p = dir.file("s0.gguf");
        write_shard(
            &p,
            0,
            1,
            2,
            &[
                Spec {
                    name: "a.f32",
                    qtype: 0,
                    dims: vec![4],
                    data: pattern(1, 16),
                },
                Spec {
                    name: "a.f32",
                    qtype: 0,
                    dims: vec![4],
                    data: pattern(2, 16),
                },
            ],
        );
        let err = Qwen4SplitReader::open(&[p]).expect_err("same-shard duplicate refused");
        assert!(err.to_string().contains("a.f32"), "named: {err}");
        assert!(
            err.to_string().contains("appears twice in shard 0"),
            "{err}"
        );
        assert!(!err.to_string().contains("more than one shard"), "{err}");
    }

    #[test]
    fn refuses_a_gguf_version_other_than_v2_or_v3() {
        let dir = TempDir::new("version");
        let p = dir.file("v.gguf");
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "t.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        let good = fs::read(&p).expect("read");
        for bad in [1u32, 4] {
            let mut bytes = good.clone();
            bytes[4..8].copy_from_slice(&bad.to_le_bytes());
            let path = dir.file(&format!("v{bad}.gguf"));
            fs::write(&path, &bytes).expect("write");
            let err = Qwen4SplitReader::open(&[path]).expect_err("version refused");
            assert!(
                err.to_string()
                    .contains(&format!("unsupported GGUF version {bad}")),
                "{err}"
            );
        }
    }

    #[test]
    fn refuses_a_file_shorter_than_a_gguf_header() {
        let dir = TempDir::new("short-file");
        for (tag, bytes) in [("empty", Vec::new()), ("five", b"GGUF\x03".to_vec())] {
            let p = dir.file(&format!("{tag}.gguf"));
            fs::write(&p, &bytes).expect("write");
            let err = Qwen4SplitReader::open(&[p]).expect_err("short file refused");
            assert!(
                err.to_string().contains("shorter than a GGUF header"),
                "{tag}: {err}"
            );
        }
    }

    #[test]
    fn refuses_framing_violations_with_their_specific_reason() {
        let dir = TempDir::new("framing");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let none: Vec<PathBuf> = Vec::new();
        let empty = Qwen4SplitReader::open(&none).expect_err("empty slice");
        assert!(
            empty.to_string().contains("no shard paths given"),
            "{empty}"
        );
        let missing = Qwen4SplitReader::open(std::slice::from_ref(&p0)).expect_err("missing");
        assert!(
            missing
                .to_string()
                .contains("split.count is 2 but 1 shard path(s) were given"),
            "{missing}"
        );
        let swapped = Qwen4SplitReader::open(&[p1.clone(), p0.clone()]).expect_err("swapped order");
        assert!(
            swapped
                .to_string()
                .contains("shard at position 0 declares split.no 1"),
            "{swapped}"
        );
        let blank = Qwen4SplitReader::open(&[PathBuf::new()]).expect_err("empty path");
        assert!(blank.to_string().contains("No such file"), "{blank}");
        let mut bytes = fs::read(&p1).expect("read shard 1");
        if let Some(first) = bytes.first_mut() {
            *first = b'X';
        }
        let corrupt = dir.file("corrupt.gguf");
        fs::write(&corrupt, &bytes).expect("write corrupt");
        let err = Qwen4SplitReader::open(&[p0, corrupt]).expect_err("bad magic refused");
        assert!(err.to_string().contains("not a GGUF file"), "{err}");
    }

    #[test]
    fn refuses_a_vision_tower_tensor_on_open_by_name() {
        let dir = TempDir::new("vision");
        let p = dir.file("model.gguf");
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "v.blk.0.attn_q.weight",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        let err = Qwen4SplitReader::open(&[p]).expect_err("vision tensor refused");
        assert!(
            err.to_string()
                .contains("carries vision tower tensor v.blk.0.attn_q.weight"),
            "{err}"
        );
    }

    #[test]
    fn refuses_a_file_under_the_mtp_directory_on_open() {
        let dir = TempDir::new("mtp-dir");
        let mtp = dir.file("MTP");
        fs::create_dir_all(&mtp).expect("create MTP dir");
        let p = mtp.join("head.gguf");
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "t.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        let err = Qwen4SplitReader::open(&[p]).expect_err("MTP directory refused");
        assert!(err.to_string().contains(MTP_REFUSAL_ID), "{err}");
        assert!(err.to_string().contains("under the MTP directory"), "{err}");
    }

    #[test]
    fn refuses_split_tensors_count_that_disagrees_between_shards() {
        let dir = TempDir::new("count-disagree");
        let p0 = dir.file("s0.gguf");
        let p1 = dir.file("s1.gguf");
        write_shard(
            &p0,
            0,
            2,
            3,
            &[Spec {
                name: "a.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        write_shard(
            &p1,
            1,
            2,
            2,
            &[Spec {
                name: "b.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(2, 16),
            }],
        );
        let err = Qwen4SplitReader::open(&[p0, p1]).expect_err("disagreeing counts refused");
        assert!(
            err.to_string().contains(
                "split.tensors.count disagrees: shard 0 declares 3 but shard 1 declares 2"
            ),
            "{err}"
        );
    }

    #[test]
    fn refuses_total_tensor_count_that_differs_from_the_declared_count() {
        let dir = TempDir::new("total-differs");
        let (p0, p1, _, _) = write_two_shards(&dir);
        // Both shards declare 4, but the set holds 3 tensors.
        let q0 = dir.file("q0.gguf");
        let q1 = dir.file("q1.gguf");
        let _ = (p0, p1);
        write_shard(
            &q0,
            0,
            2,
            4,
            &[
                Spec {
                    name: "a.f32",
                    qtype: 0,
                    dims: vec![4],
                    data: pattern(1, 16),
                },
                Spec {
                    name: "b.q8",
                    qtype: 8,
                    dims: vec![64],
                    data: pattern(2, 68),
                },
            ],
        );
        write_shard(
            &q1,
            1,
            2,
            4,
            &[Spec {
                name: "c.q8",
                qtype: 8,
                dims: vec![64],
                data: pattern(3, 68),
            }],
        );
        let err = Qwen4SplitReader::open(&[q0, q1]).expect_err("count mismatch refused");
        assert!(
            err.to_string()
                .contains("split.tensors.count is 4 but the shards hold 3"),
            "{err}"
        );
    }

    #[test]
    fn refuses_a_missing_split_key_by_name() {
        let dir = TempDir::new("missing-split-key");
        let p = dir.file("nokey.gguf");
        write_gguf(
            &p,
            &[Kv::U32("split.count", 1), Kv::U32("split.tensors.count", 1)],
            &[Spec {
                name: "t.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        let err = Qwen4SplitReader::open(&[p]).expect_err("missing split.no refused");
        assert!(
            err.to_string()
                .contains("shard is missing split key split.no"),
            "{err}"
        );
    }

    #[test]
    fn open_reads_a_header_larger_than_the_first_probe() {
        // 1.5 MiB of metadata: the 1 MiB first probe cannot parse it, so the prefix must double.
        let dir = TempDir::new("big-header");
        let p = dir.file("big.gguf");
        let mut kvs = split_kvs(0, 1, 1);
        kvs.push(Kv::Str(
            "general.description",
            "x".repeat((1 << 20) + (1 << 19)),
        ));
        write_gguf(
            &p,
            &kvs,
            &[Spec {
                name: "t.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(5, 16),
            }],
        );
        let r = Qwen4SplitReader::open(std::slice::from_ref(&p))
            .expect("a 1.5 MiB header parses after the prefix doubles");
        assert_eq!(r.tensor_count(), 1);
        assert_eq!(
            r.read_tensor_bytes("t.f32").expect("payload"),
            pattern(5, 16)
        );
    }

    #[test]
    fn header_probe_doubles_from_a_small_start_until_the_header_parses() {
        let dir = TempDir::new("small-probe");
        let p = dir.file("s.gguf");
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "t.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        let (len, model, _) =
            read_shard_header_with(&p, 16, 1 << 20).expect("doubling reaches the header");
        assert_eq!(len, fs::metadata(&p).expect("stat").len());
        assert_eq!(model.tensors.len(), 1);
    }

    /// The central bound: the header of a shard whose payload is far larger than the probe is
    /// parsed from a prefix. The file is 1 GiB (sparse), the probe starts at 64 bytes, and the
    /// header is a few hundred bytes. The parse must succeed and the prefix that parsed must be
    /// a small fraction of the file, so no payload byte was needed.
    #[test]
    fn header_parses_from_a_prefix_when_the_payload_dwarfs_the_probe() {
        const ONE_GIB: u64 = 1 << 30;
        let dir = TempDir::new("prefix-only");
        let p = dir.file("big-payload.gguf");
        let spec = Spec {
            name: "t.f32",
            qtype: 0,
            dims: vec![4],
            data: pattern(1, 16),
        };
        let data_start = write_gguf(&p, &split_kvs(0, 1, 1), std::slice::from_ref(&spec));
        fs::OpenOptions::new()
            .write(true)
            .open(&p)
            .expect("open")
            .set_len(ONE_GIB)
            .expect("extend payload sparsely");
        let (len, model, prefix) =
            read_shard_header_with(&p, 64, MAX_HEADER_BYTES).expect("header parses from a prefix");
        assert_eq!(len, ONE_GIB);
        assert_eq!(model.tensors.len(), 1);
        assert!(
            data_start <= 1024 && prefix <= 1024,
            "header parsed from a {prefix}-byte prefix; the payload starts at {data_start}"
        );
        assert!(
            prefix < len / 1024,
            "prefix {prefix} is not a small fraction of {len}"
        );
    }

    /// The same bound through the generic `open` path, which uses the real 1 MiB first probe:
    /// a 1 GiB sparse shard opens, its one tensor is indexed at its exact offset, and the tensor
    /// is still readable from its bytes.
    #[test]
    fn open_indexes_a_one_gib_shard_without_reading_its_payload() {
        const ONE_GIB: u64 = 1 << 30;
        let dir = TempDir::new("open-one-gib");
        let p = dir.file("big-payload.gguf");
        let spec = Spec {
            name: "t.f32",
            qtype: 0,
            dims: vec![4],
            data: pattern(7, 16),
        };
        let data_start = write_gguf(&p, &split_kvs(0, 1, 1), std::slice::from_ref(&spec));
        fs::OpenOptions::new()
            .write(true)
            .open(&p)
            .expect("open")
            .set_len(ONE_GIB)
            .expect("extend payload sparsely");
        let r = Qwen4SplitReader::open(std::slice::from_ref(&p)).expect("1 GiB shard opens");
        assert_eq!(r.shard_file_len(0), Some(ONE_GIB));
        let loc = r.locate("t.f32").expect("indexed");
        assert_eq!(
            (loc.shard_index, loc.file_offset, loc.byte_len),
            (0, data_start, 16)
        );
        assert_eq!(r.read_tensor_bytes("t.f32").expect("bytes"), pattern(7, 16));
    }

    #[test]
    fn header_past_the_ceiling_is_refused_with_the_probe_size() {
        let dir = TempDir::new("ceiling");
        let p = dir.file("s.gguf");
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "t.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        let Err(err) = read_shard_header_with(&p, 16, 64) else {
            panic!("a 64-byte ceiling is below the header");
        };
        assert!(
            err.to_string().contains("does not parse within 64 bytes"),
            "{err}"
        );
    }

    #[test]
    fn read_unknown_tensor_is_refused() {
        let dir = TempDir::new("unknown");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1]).expect("opens");
        assert!(r.read_tensor_bytes("no.such.tensor").is_err());
        assert!(r.locate("no.such.tensor").is_none());
    }

    #[test]
    fn read_at_refuses_an_out_of_range_shard_index() {
        let dir = TempDir::new("read-at-index");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1]).expect("opens");
        let err = r.read_at(2, 0, 1).expect_err("only shards 0 and 1 exist");
        assert!(
            err.to_string().contains("shard index 2 is out of range"),
            "{err}"
        );
    }

    /// A shard that shrinks after it was opened: the read runs past the end and is refused by
    /// name, not returned short.
    #[test]
    fn read_at_refuses_a_short_read_when_the_shard_shrank_after_open() {
        let dir = TempDir::new("read-at-short");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1.clone()]).expect("opens");
        let len = fs::metadata(&p1).expect("stat").len();
        fs::OpenOptions::new()
            .write(true)
            .open(&p1)
            .expect("open")
            .set_len(len - 1)
            .expect("truncate after open");
        let err = r.read_tensor_bytes("c.q8").expect_err("short read refused");
        assert!(
            err.to_string().contains("short or failed read from"),
            "{err}"
        );
    }

    #[test]
    fn read_at_refuses_a_shard_that_is_gone_after_open_and_an_unseekable_offset() {
        let dir = TempDir::new("read-at-gone");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1.clone()]).expect("opens");
        fs::remove_file(&p1).expect("remove shard 1");
        let gone = r
            .read_tensor_bytes("c.q8")
            .expect_err("missing shard refused");
        assert!(gone.to_string().contains("open "), "{gone}");
        assert!(gone.to_string().contains("qwen4-split"), "{gone}");
        let unseekable = r.read_at(0, u64::MAX, 1).expect_err("offset past i64::MAX");
        assert!(unseekable.to_string().contains("seek in"), "{unseekable}");
    }

    /// The element count fits in `u64` but the byte count does not: `2^62` F32 elements are
    /// `2^64` bytes. This reaches the byte-count refusal, not the element-count one.
    #[test]
    fn tensor_byte_len_refuses_a_byte_count_that_overflows_when_the_element_count_fits() {
        let elements = 1u64 << 62;
        let err = tensor_byte_len(0, &[elements]).expect_err("bytes overflow");
        assert!(
            err.to_string()
                .contains("byte length of F32 tensor overflows u64"),
            "{err}"
        );
        assert!(!err.to_string().contains("element count"), "{err}");
    }

    /// `locate_tensor` refuses an offset that overflows and an end that overflows, by name.
    #[test]
    fn locate_tensor_refuses_an_offset_overflow_and_an_end_overflow() {
        let dir = TempDir::new("locate-overflow");
        let p = dir.file("s.gguf");
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "t.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        let mut model = read_shard_header(&p).expect("header").1;
        let mut t = model.tensors.remove(0);
        t.offset = u64::MAX;
        let err = locate_tensor(0, u64::MAX, 1, &t).expect_err("offset overflows");
        assert!(
            err.to_string().contains("t.f32 offset overflows u64"),
            "{err}"
        );
        t.offset = 0;
        let err = locate_tensor(0, u64::MAX, u64::MAX - 8, &t).expect_err("end overflows");
        assert!(err.to_string().contains("t.f32 end overflows u64"), "{err}");
    }

    /// The canonical set's tensors are indexed on the generic `open` path, which does not check
    /// the qwen4exp header. The 1 GB token table and the MTP tensor are indexed at their exact
    /// byte lengths.
    #[test]
    fn open_indexes_the_canonical_set_on_the_generic_path() {
        let dir = TempDir::new("canonical-generic");
        let (p0, p1) = write_canonical_set(&dir, Some(4096), 16, true);
        let r = Qwen4SplitReader::open(&[p0.clone(), p1.clone()]).expect("canonical set opens");
        assert!(
            r.split_set().is_none(),
            "generic open carries no qwen4exp set"
        );
        let token_len = tensor_byte_len(1, &[2048, 248_320]).expect("F16 token table");
        let token = r.locate("token_embd.weight").expect("token table indexed");
        assert_eq!((token.shard_index, token.byte_len), (0, token_len));
        assert_eq!(
            r.shard_file_len(0),
            Some(fs::metadata(&p0).expect("stat").len())
        );
        let mtp = r
            .locate("blk.40.nextn.eh_proj.weight")
            .expect("MTP tensor indexed");
        assert_eq!((mtp.shard_index, mtp.byte_len), (1, 4096 * 2048 * 4));
    }

    /// Truncating the canonical token table by one byte is refused by tensor name on the
    /// generic `open` path, so the truncation check is exercised on the real fixture size.
    #[test]
    fn open_refuses_a_canonical_shard_truncated_inside_the_token_table() {
        let dir = TempDir::new("canonical-truncated");
        let (p0, p1) = write_canonical_set(&dir, Some(4096), 16, true);
        let len = fs::metadata(&p0).expect("stat").len();
        fs::OpenOptions::new()
            .write(true)
            .open(&p0)
            .expect("open")
            .set_len(len - 1)
            .expect("truncate by one byte");
        let err = Qwen4SplitReader::open(&[p0, p1]).expect_err("truncated token table refused");
        assert!(
            err.to_string()
                .contains("tensor token_embd.weight ends at byte"),
            "{err}"
        );
        assert!(err.to_string().contains("truncated payload"), "{err}");
    }

    /// Every `open_qwen4_a3b` test shares this rule: `open_qwen4_a3b` cannot return `Ok` for any
    /// header. The canonical profile needs `mtp_num_hidden_layers = 1`, the shape contract then
    /// requires `blk.40.nextn.*` tensors, and `validate_split_set` refuses any MTP tensor. The
    /// deepest reachable success layer is therefore the context gate: a request that passes it
    /// reaches the MTP refusal, and a request that fails it is refused by name first.
    #[test]
    fn open_qwen4_a3b_refuses_a_non_qwen4exp_set_by_reason() {
        let dir = TempDir::new("qwen4-gate");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let err = Qwen4SplitReader::open_qwen4_a3b(&[p0, p1], 1024).expect_err("not qwen4exp");
        assert!(err.to_string().contains("expected \"qwen4exp\""), "{err}");
        let none: Vec<PathBuf> = Vec::new();
        let empty = Qwen4SplitReader::open_qwen4_a3b(&none, 1024).expect_err("empty");
        assert!(
            empty.to_string().contains("no shard paths given"),
            "{empty}"
        );
    }

    /// With the same canonical set, only the requested context changes. Requests outside
    /// `1..=32768` or above the trained 4096 are refused by the context gate, named. Requests
    /// that pass it reach the MTP refusal, which names the MTP tensor: proof the gate passed.
    #[test]
    fn open_qwen4_a3b_context_gate_refuses_by_name_and_only_the_context_decides() {
        let dir = TempDir::new("qwen4-ctx");
        let (p0, p1) = write_canonical_set(&dir, Some(4096), 16, true);
        let paths = [p0, p1];
        for ctx in [0u64, 32_769, 4097] {
            let err = Qwen4SplitReader::open_qwen4_a3b(&paths, ctx)
                .expect_err("context outside the gate refused");
            assert!(err.to_string().contains(CTX_REFUSAL_ID), "ctx {ctx}: {err}");
            assert!(
                !err.to_string().contains(MTP_REFUSAL_ID),
                "ctx {ctx}: {err}"
            );
        }
        let trained = Qwen4SplitReader::open_qwen4_a3b(&paths, 4097).expect_err("above trained");
        assert!(
            trained
                .to_string()
                .contains("exceeds the trained context 4096"),
            "{trained}"
        );
        for ctx in [1u64, 1024, 4096] {
            let err = Qwen4SplitReader::open_qwen4_a3b(&paths, ctx).expect_err("MTP refused");
            assert!(err.to_string().contains(MTP_REFUSAL_ID), "ctx {ctx}: {err}");
            assert!(
                err.to_string().contains("blk.40.nextn.eh_proj.weight"),
                "ctx {ctx}: {err}"
            );
        }
    }

    #[test]
    fn open_qwen4_a3b_refuses_a_missing_trained_context_by_name() {
        let dir = TempDir::new("qwen4-no-trained");
        let (p0, p1) = write_canonical_set(&dir, None, 16, true);
        let err = Qwen4SplitReader::open_qwen4_a3b(&[p0, p1], 1024)
            .expect_err("no trained context refused");
        assert!(err.to_string().contains(CTX_REFUSAL_ID), "{err}");
        assert!(err.to_string().contains("qwen4exp.context_length"), "{err}");
    }

    #[test]
    fn open_qwen4_a3b_refuses_a_non_canonical_header_by_key() {
        let dir = TempDir::new("qwen4-heads");
        let (p0, p1) = write_canonical_set(&dir, Some(4096), 8, true);
        let err = Qwen4SplitReader::open_qwen4_a3b(&[p0, p1], 1024)
            .expect_err("8 heads is not the canonical A3B");
        assert!(err.to_string().contains(CONFIG_MISMATCH_ID), "{err}");
        assert!(err.to_string().contains("num_attention_heads"), "{err}");
    }

    #[test]
    fn open_qwen4_a3b_without_mtp_tensors_refuses_the_missing_shape() {
        let dir = TempDir::new("qwen4-no-mtp");
        let (p0, p1) = write_canonical_set(&dir, Some(4096), 16, false);
        let err = Qwen4SplitReader::open_qwen4_a3b(&[p0, p1], 1024)
            .expect_err("the canonical profile needs its tensors");
        // The set also lacks per_layer_token_embd.weight, which the PLE check reaches first.
        // The refusal names the absent tensor; it is not the MTP gate, and the test says so.
        assert!(
            err.to_string()
                .contains("no shard holds per_layer_token_embd.weight"),
            "{err}"
        );
    }
}
