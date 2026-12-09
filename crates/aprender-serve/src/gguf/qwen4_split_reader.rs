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
    /// The GGUF dims, as stored in the tensor table (`ne0` first).
    pub dims: Vec<u64>,
}

/// Exact byte length of a tensor of ggml type `qtype` with GGUF dims `dims`.
///
/// The element count is the checked product of the dims. The byte length is
/// `(elements / block_size) * bytes_per_block`, with both figures taken from
/// [`ggml_type_table`].
///
/// # Errors
///
/// Refuses, by name, an empty dim list, a zero dimension, an element count that overflows
/// `u64`, an unknown ggml type id, and an element count that is not a whole number of
/// blocks of that type. A byte count that overflows `u64` is also refused.
pub fn tensor_byte_len(qtype: u32, dims: &[u64]) -> Result<u64> {
    if dims.is_empty() {
        return Err(refuse("tensor has no dimensions"));
    }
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
    if elements % block != 0 {
        return Err(refuse(format!(
            "{elements} elements is not a whole number of {}-element {} blocks",
            block, traits.name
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
    /// Runs the QWEN4-001 gates first: the 32K context bound and the canonical header
    /// profile, verified on shard 0 by [`verify_qwen4_a3b_gguf`]. It then runs the qwen4exp
    /// split validation ([`validate_split_set`]: numbering, tensor count, duplicates, MTP
    /// refusal, LAYOUT-001 shapes) and indexes the tensors as [`Qwen4SplitReader::open`] does.
    ///
    /// # Errors
    ///
    /// Everything [`Qwen4SplitReader::open`] refuses, plus a `requested_ctx` outside
    /// `1..=32768` or above the trained context, a shard 0 that is not the canonical
    /// Qwen4-35B-A3B header, and any qwen4exp split or shape-contract failure.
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
    let ceiling = file_len.min(MAX_HEADER_BYTES);
    let mut probe = HEADER_PROBE_BYTES.min(ceiling);
    loop {
        let bytes = read_prefix(&mut file, path, probe)?;
        match GGUFModel::from_bytes(&bytes) {
            Ok(model) => return Ok((file_len, model)),
            Err(_) if probe < ceiling => probe = probe.saturating_mul(2).min(ceiling),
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
    const TENSOR_ALIGNMENT: u64 = 32;
    use super::*;
    use std::fs;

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

    /// One tensor to write: name, ggml type id, GGUF dims, and its raw bytes.
    struct Spec {
        name: &'static str,
        qtype: u32,
        dims: Vec<u64>,
        data: Vec<u8>,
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

    fn put_kv_u32(buf: &mut Vec<u8>, key: &str, value: u32) {
        put_string(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE UINT32
        buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Write one GGUF v3 shard with the given split keys and tensors. Each tensor's data
    /// is aligned to 32 bytes inside the data region, and no padding follows the last
    /// tensor, so the last tensor ends exactly at end of file. Returns the data start.
    fn write_shard(
        path: &Path,
        split_no: u32,
        split_count: u32,
        total: u32,
        specs: &[Spec],
    ) -> u64 {
        let mut rel = Vec::with_capacity(specs.len());
        let mut cursor = 0usize;
        for s in specs {
            let off = align_up(cursor, 32);
            rel.push(off);
            cursor = off + s.data.len();
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&u64::try_from(specs.len()).expect("count").to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes()); // three metadata keys
        put_kv_u32(&mut buf, "split.no", split_no);
        put_kv_u32(&mut buf, "split.count", split_count);
        put_kv_u32(&mut buf, "split.tensors.count", total);
        for (s, off) in specs.iter().zip(&rel) {
            put_string(&mut buf, s.name);
            buf.extend_from_slice(&u32::try_from(s.dims.len()).expect("dims").to_le_bytes());
            for d in &s.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&s.qtype.to_le_bytes());
            buf.extend_from_slice(&u64::try_from(*off).expect("offset").to_le_bytes());
        }
        let data_start = align_up(buf.len(), 32);
        buf.resize(data_start, 0);
        for (s, off) in specs.iter().zip(&rel) {
            buf.resize(data_start + off, 0);
            buf.extend_from_slice(&s.data);
        }
        fs::write(path, &buf).expect("write shard");
        u64::try_from(data_start).expect("data start")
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
        assert!(r.read_tensor_range("b.q8", 60, 9).is_err(), "past byte_len");
        assert!(
            r.read_tensor_range("b.q8", u64::MAX, 1).is_err(),
            "u64 overflow"
        );
        assert!(
            r.read_tensor_range("no.such", 0, 1).is_err(),
            "unknown name"
        );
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

    #[test]
    fn refuses_truncated_payload_by_tensor_name() {
        let dir = TempDir::new("truncated");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let len = fs::metadata(&p1).expect("stat").len();
        let f = fs::OpenOptions::new().write(true).open(&p1).expect("open");
        f.set_len(len - 1).expect("truncate shard 1 by one byte");
        let err = Qwen4SplitReader::open(&[p0, p1]).expect_err("truncated shard refused");
        assert!(err.to_string().contains("c.q8"), "named: {err}");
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
    }

    #[test]
    fn refuses_missing_or_out_of_order_shards_and_empty_paths() {
        let dir = TempDir::new("framing");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let none: Vec<PathBuf> = Vec::new();
        assert!(Qwen4SplitReader::open(&none).is_err(), "empty slice");
        assert!(
            Qwen4SplitReader::open(std::slice::from_ref(&p0)).is_err(),
            "missing shard 1"
        );
        assert!(
            Qwen4SplitReader::open(&[p1.clone(), p0.clone()]).is_err(),
            "swapped order"
        );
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
    fn read_unknown_tensor_is_refused() {
        let dir = TempDir::new("unknown");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1]).expect("opens");
        assert!(r.read_tensor_bytes("no.such.tensor").is_err());
        assert!(r.locate("no.such.tensor").is_none());
    }

    #[test]
    fn open_qwen4_a3b_refuses_context_and_non_qwen4_shards() {
        let dir = TempDir::new("qwen4-gate");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let paths = [p0, p1];
        // The 32K context gate runs before any shard is judged.
        assert!(
            Qwen4SplitReader::open_qwen4_a3b(&paths, 0).is_err(),
            "ctx 0"
        );
        assert!(
            Qwen4SplitReader::open_qwen4_a3b(&paths, 32_769).is_err(),
            "ctx over 32K"
        );
        // A synthetic set is not the canonical qwen4exp header.
        assert!(
            Qwen4SplitReader::open_qwen4_a3b(&paths, 1024).is_err(),
            "not qwen4exp"
        );
        let none: Vec<PathBuf> = Vec::new();
        assert!(
            Qwen4SplitReader::open_qwen4_a3b(&none, 1024).is_err(),
            "empty"
        );
    }
}
