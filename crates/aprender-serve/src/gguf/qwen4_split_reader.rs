//! #8307 (QWEN4-001 P5): streaming multi-shard GGUF header index and tensor slice reader.
//!
//! A large GGUF can ship as a `gguf-split` set of several shard files. This module opens
//! such a set without holding any payload in memory:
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
//!   a large table can be read without reading the table.
//!
//! [`Qwen4SplitReader::open`] checks the generic `gguf-split` framing (`split.no`,
//! `split.count`, `split.tensors.count`, no tensor name in two shards). It does not need a
//! qwen4exp header, so it works on any split set, and it makes no claim about the canonical
//! Qwen4-35B-A3B profile. [`open_qwen4_a3b`] is the Qwen4 entry point: it adds the split-set
//! validator, the A3B profile gate and the 32K context bound, and leaves the MTP tensors out
//! of the index.
//!
//! The reader is safe Rust throughout. It makes no GPU or forward-pass claim, and it does not
//! enable MTP.

use super::ggml_type_table;
use super::qwen4exp_load::{plan_qwen4exp_split_load, refuse_non_text_file, verify_qwen4_a3b_gguf};
use super::types::{
    GGUFModel, GGUFValue, TensorInfo, GGUF_MAGIC, GGUF_VERSION_V2, GGUF_VERSION_V3,
};
use crate::error::{RealizarError, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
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
/// Holds the ordered shard paths, each shard's file length, and the tensor index. No tensor
/// payload is held in memory.
#[derive(Debug)]
pub struct Qwen4SplitReader {
    shard_paths: Vec<PathBuf>,
    shard_file_lens: Vec<u64>,
    #[cfg(unix)]
    shard_files: Vec<std::sync::OnceLock<File>>,
    tensors: BTreeMap<String, SplitTensorLocation>,
    metadata: HashMap<String, GGUFValue>,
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
        #[cfg(unix)]
        let shard_files = (0..paths.len())
            .map(|_| std::sync::OnceLock::new())
            .collect();
        Ok(Self {
            shard_paths: paths,
            shard_file_lens: lens,
            #[cfg(unix)]
            shard_files,
            tensors,
            metadata: models[0].metadata.clone(),
        })
    }

    /// Discover all sibling shards from any single shard path (e.g. `*-00001-of-00002.gguf`)
    /// via [`super::shard_discovery::discover_gguf_shards`] and open the complete split set.
    pub fn open_from_shard(path: &Path) -> Result<Self> {
        let shards = super::shard_discovery::discover_gguf_shards(path)
            .map_err(|e| refuse(e.to_string()))?;
        Self::open(&shards)
    }

    /// Shard 0's parsed GGUF header metadata.
    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, GGUFValue> {
        &self.metadata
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
        let (shard_index, start) = self.locate_range(name, byte_offset, len)?;
        self.read_at(shard_index, start, len)
    }

    /// [`Self::read_tensor_range`] of `buf.len()` bytes into the caller's `buf`, so a repeated
    /// read does not allocate.
    ///
    /// # Errors
    ///
    /// As [`Self::read_tensor_range`]; `buf` is then left in an unspecified state.
    pub fn read_tensor_range_into(
        &self,
        name: &str,
        byte_offset: u64,
        buf: &mut [u8],
    ) -> Result<()> {
        let (shard_index, start) = self.locate_range(name, byte_offset, buf.len())?;
        self.read_at_into(shard_index, start, buf)
    }

    /// The shard and absolute file offset of `len` bytes of tensor `name` from `byte_offset`.
    fn locate_range(&self, name: &str, byte_offset: u64, len: usize) -> Result<(usize, u64)> {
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
        Ok((loc.shard_index, start))
    }

    fn require(&self, name: &str) -> Result<&SplitTensorLocation> {
        self.locate(name)
            .ok_or_else(|| refuse(format!("no tensor named {name} in the split set")))
    }

    /// Lazily open shard `shard_index` once and cache its FD for lock-free `pread` reads.
    #[cfg(unix)]
    fn shard_file(&self, shard_index: usize) -> Result<(&File, &Path)> {
        let path = self
            .shard_paths
            .get(shard_index)
            .ok_or_else(|| refuse(format!("shard index {shard_index} is out of range")))?;
        let slot = &self.shard_files[shard_index];
        if let Some(f) = slot.get() {
            return Ok((f, path));
        }
        let opened = File::open(path).map_err(|e| io_refuse("open", path, &e))?;
        let _ = slot.set(opened);
        let f = slot
            .get()
            .ok_or_else(|| refuse(format!("shard {shard_index} handle missing")))?;
        Ok((f, path))
    }

    /// Read exactly `len` bytes at `offset` of shard `shard_index`, opening that shard once.
    fn read_at(&self, shard_index: usize, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.read_at_into(shard_index, offset, &mut buf)?;
        Ok(buf)
    }

    /// Fill `buf` from `offset` of shard `shard_index`, opening that shard once.
    fn read_at_into(&self, shard_index: usize, offset: u64, buf: &mut [u8]) -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let (file, path) = self.shard_file(shard_index)?;
            if i64::try_from(offset).is_err() {
                let err = std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "offset exceeds i64::MAX",
                );
                return Err(io_refuse("seek in", path, &err));
            }
            file.read_exact_at(buf, offset)
                .map_err(|e| io_refuse("short or failed read from", path, &e))
        }
        #[cfg(not(unix))]
        {
            let path = self
                .shard_paths
                .get(shard_index)
                .ok_or_else(|| refuse(format!("shard index {shard_index} is out of range")))?;
            let mut file = File::open(path).map_err(|e| io_refuse("open", path, &e))?;
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| io_refuse("seek in", path, &e))?;
            file.read_exact(buf)
                .map_err(|e| io_refuse("short or failed read from", path, &e))
        }
    }
}

/// Open a split set as the canonical Qwen4-35B-A3B model at `ctx` tokens, from headers only.
///
/// Refusals, in order: a `ctx` outside the validator's bound (`QWEN4-CTX-REFUSED`, checked
/// before any shard is read), then everything [`Qwen4SplitReader::open`] refuses, then the
/// load plan ([`plan_qwen4exp_split_load`], which runs the split-set validator and checks
/// every tensor's alignment and bounds), then the A3B header gate
/// ([`verify_qwen4_a3b_gguf`]) over shard 0's metadata with every shard's tensors.
///
/// MTP tensors are validated and skipped, not refused: the plan checks each one, and the
/// returned reader does not index them, so their payload cannot be read through it. A set
/// with no MTP tensor is not the canonical A3B profile and is refused by the header gate.
///
/// # Errors
///
/// Every refusal of [`Qwen4SplitReader::open`], plus `QWEN4-CTX-REFUSED` for a `ctx` outside
/// `1..=32768`, a split set the validator rejects, a tensor (MTP included) at a misaligned
/// offset, and a header that is not the canonical A3B profile (`QWEN4-CONFIG-MISMATCH`).
pub fn open_qwen4_a3b(shard_paths: &[impl AsRef<Path>], ctx: usize) -> Result<Qwen4SplitReader> {
    crate::qwen4_exp::check_context(ctx).map_err(refuse)?;
    let (paths, lens, models) = unzip_shards(read_shards(shard_paths)?);
    check_framing(&models)?;
    let mut tensors = index_tensors(&lens, &models)?;
    let plan = plan_qwen4exp_split_load(&models, &lens)?;
    for planned in plan.loaded.iter().chain(&plan.skipped_mtp) {
        let indexed = tensors.get(&planned.name).ok_or_else(|| {
            refuse(format!(
                "tensor {} is in the load plan but not the index",
                planned.name
            ))
        })?;
        agree_byte_len(&planned.name, indexed.byte_len, planned.bytes)?;
    }
    let merged = merged_header(&models)?;
    verify_qwen4_a3b_gguf(&merged, u64::try_from(ctx).unwrap_or(u64::MAX))?;
    for skipped in &plan.skipped_mtp {
        tensors.remove(&skipped.name);
    }
    #[cfg(unix)]
    let shard_files = (0..paths.len())
        .map(|_| std::sync::OnceLock::new())
        .collect();
    Ok(Qwen4SplitReader {
        shard_paths: paths,
        shard_file_lens: lens,
        #[cfg(unix)]
        shard_files,
        tensors,
        metadata: merged.metadata,
    })
}

/// Refuses a tensor whose byte length from the header index differs from the load plan's, so
/// a later edit to either sizing function cannot diverge silently.
fn agree_byte_len(name: &str, indexed: u64, planned: u64) -> Result<()> {
    if indexed == planned {
        return Ok(());
    }
    Err(refuse(format!(
        "tensor {name} is {indexed} bytes by its header and {planned} bytes by the load plan"
    )))
}

/// Shard 0's header with the tensors of every shard, for the whole-model header gate.
fn merged_header(models: &[GGUFModel]) -> Result<GGUFModel> {
    let mut merged = models
        .first()
        .ok_or_else(|| refuse("no shard paths given"))?
        .clone();
    merged.tensors = models
        .iter()
        .flat_map(|m| m.tensors.iter().cloned())
        .collect();
    Ok(merged)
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
            Err(e) if probe < ceiling && ran_out_of_bytes(&e) => {
                probe = probe.saturating_mul(2).clamp(1, ceiling);
            },
            Err(e) => {
                return Err(refuse(format!(
                    "{} header does not parse within {probe} bytes: {e}",
                    path.display()
                )))
            },
        }
    }
}

/// Whether a header parse failed because the prefix ended mid-header, so a longer prefix can
/// help. The parser reads a `Cursor` over the prefix with `read_exact`, and every short read
/// carries std's `UnexpectedEof` text in its reason. Any other failure (a bad value type, a count
/// over the parser's limit, bad UTF-8, too many dims) is corruption that more bytes cannot fix,
/// so it is refused at the current prefix without growing.
///
/// One corruption still looks like a short prefix: a string length that points past the end of
/// the prefix. It is retried up to the ceiling, which bounds the cost at about twice
/// [`MAX_HEADER_BYTES`].
fn ran_out_of_bytes(err: &RealizarError) -> bool {
    err.to_string().contains(UNEXPECTED_EOF_TEXT)
}

/// `std::io::ErrorKind::UnexpectedEof`'s message, as `Read::read_exact` reports a short read.
const UNEXPECTED_EOF_TEXT: &str = "failed to fill whole buffer";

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

/// The one integer-metadata accessor: a header value as an unsigned integer, for every integer
/// width a GGUF header can carry. A negative signed value is refused by name; a value that is
/// not an integer is refused as not an unsigned integer. `key` names the value in both.
pub(crate) fn metadata_u64(key: &str, v: &GGUFValue) -> Result<u64> {
    let signed = match v {
        GGUFValue::UInt8(x) => return Ok(u64::from(*x)),
        GGUFValue::UInt16(x) => return Ok(u64::from(*x)),
        GGUFValue::UInt32(x) => return Ok(u64::from(*x)),
        GGUFValue::UInt64(x) => return Ok(*x),
        GGUFValue::Int8(x) => i64::from(*x),
        GGUFValue::Int16(x) => i64::from(*x),
        GGUFValue::Int32(x) => i64::from(*x),
        GGUFValue::Int64(x) => *x,
        _ => {
            return Err(refuse(format!(
                "{key} is present but is not an unsigned integer"
            )))
        },
    };
    u64::try_from(signed).map_err(|_| refuse(format!("{key} is negative ({signed})")))
}

fn split_u64(model: &GGUFModel, key: &str) -> Result<u64> {
    let v = model
        .metadata
        .get(key)
        .ok_or_else(|| refuse(format!("shard is missing split key {key}")))?;
    metadata_u64(key, v)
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
        let alignment = tensor_alignment(model)?;
        for t in &model.tensors {
            let loc = locate_tensor(shard_index, *shard_len, data_start, alignment, t)?;
            map.insert(t.name.clone(), loc);
        }
    }
    Ok(map)
}

/// The alignment every tensor's data offset must honour: the shard's `general.alignment`
/// when the key is present, 32 when it is absent. A present value that is not an unsigned
/// integer, or not a power of two of at least 8, is refused rather than replaced by 32.
fn tensor_alignment(model: &GGUFModel) -> Result<u64> {
    GGUFModel::general_alignment_with_op(OP, &model.metadata)
}

/// The location of one tensor, refusing a range that runs past the end of its shard, or a
/// data offset that is not a multiple of the shard's `alignment`.
fn locate_tensor(
    shard_index: usize,
    shard_len: u64,
    data_start: u64,
    alignment: u64,
    t: &TensorInfo,
) -> Result<SplitTensorLocation> {
    let byte_len =
        tensor_byte_len(t.qtype, &t.dims).map_err(|e| refuse(format!("tensor {}: {e}", t.name)))?;
    let file_offset = data_start
        .checked_add(t.offset)
        .ok_or_else(|| refuse(format!("tensor {} offset overflows u64", t.name)))?;
    if t.offset % alignment != 0 {
        return Err(refuse(format!(
            "tensor {} has data offset {} in shard {shard_index}, which is not aligned to {alignment} bytes",
            t.name, t.offset
        )));
    }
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
    use crate::qwen4_exp::MTP_REFUSAL_ID;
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
        Raw(&'static str, u32, Vec<u8>),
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

    /// One metadata key in GGUF encoding: UINT32 (4), STRING (8), or raw typed bytes.
    fn put_kv(buf: &mut Vec<u8>, kv: &Kv) {
        const T_U32: u32 = 4;
        const T_STRING: u32 = 8;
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
            Kv::Raw(k, ty, bytes) => {
                put_string(buf, k);
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(bytes);
            },
        }
    }

    /// Write one GGUF v3 file with the given metadata, tensors, and explicit alignment.
    /// Each tensor's data is aligned to `align` inside the data region, and no padding
    /// follows the last tensor, so the last tensor ends exactly at end of file.
    fn write_gguf_aligned(path: &Path, kvs: &[Kv], specs: &[Spec], align: usize) -> u64 {
        let mut rel = Vec::with_capacity(specs.len());
        let mut cursor = 0usize;
        for s in specs {
            let off = align_up(cursor, align);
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
        let data_start = align_up(buf.len(), align);
        buf.resize(data_start, 0);
        for (s, off) in specs.iter().zip(&rel) {
            buf.resize(data_start + off, 0);
            buf.extend_from_slice(&s.data);
        }
        fs::write(path, &buf).expect("write shard");
        u64::try_from(data_start).expect("data start")
    }

    fn write_gguf(path: &Path, kvs: &[Kv], specs: &[Spec]) -> u64 {
        write_gguf_aligned(path, kvs, specs, TENSOR_ALIGNMENT)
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

    #[test]
    fn open_qwen4_a3b_refuses_ctx_outside_the_bound_before_reading_a_shard() {
        // The path does not exist: a context refusal must come before any shard is opened.
        let missing = [PathBuf::from("/nonexistent/qwen4-split-ctx.gguf")];
        for bad in [0usize, 32_769] {
            let msg = open_qwen4_a3b(&missing, bad)
                .expect_err("ctx outside 1..=32768 refused")
                .to_string();
            assert!(msg.contains("QWEN4-CTX-REFUSED"), "{msg}");
            assert!(!msg.contains("nonexistent"), "{msg}");
        }
    }

    #[test]
    fn open_qwen4_a3b_refuses_a_missing_shard_by_path() {
        let dir = TempDir::new("a3b-missing");
        let (p0, _, _, _) = write_two_shards(&dir);
        let gone = dir.file("never-written.gguf");
        let msg = open_qwen4_a3b(&[p0, gone], 2048)
            .expect_err("missing shard refused")
            .to_string();
        assert!(msg.contains("never-written.gguf"), "{msg}");
        assert!(msg.contains("No such file"), "{msg}");
    }

    #[test]
    fn open_qwen4_a3b_refuses_shards_given_out_of_split_order() {
        let dir = TempDir::new("a3b-order");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let msg = open_qwen4_a3b(&[p1, p0], 2048)
            .expect_err("out-of-order refused")
            .to_string();
        assert!(
            msg.contains("shard at position 0 declares split.no 1"),
            "{msg}"
        );
    }

    #[test]
    fn open_qwen4_a3b_refuses_a_tensor_present_in_two_shards_by_name() {
        let dir = TempDir::new("a3b-dup");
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
                    name: "b.f32",
                    qtype: 0,
                    dims: vec![4],
                    data: pattern(2, 16),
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
        let msg = open_qwen4_a3b(&[p0, p1], 2048)
            .expect_err("cross-shard duplicate refused")
            .to_string();
        assert!(msg.contains("a.f32"), "{msg}");
        assert!(msg.contains("more than one shard"), "{msg}");
    }

    /// Write one fixture shard: its header bytes, then a sparse extension (`File::set_len`) to
    /// the end of its last tensor. The payload is sparse and never read; the length check in
    /// `locate_tensor` only needs the file to be long enough.
    fn write_sparse_shard(path: &Path, fixture: &crate::gguf::qwen4exp_load::tests::Fixture) {
        let bytes = fixture.bytes();
        let model = GGUFModel::from_bytes(&bytes).expect("fixture header parses");
        let data_start = u64::try_from(model.tensor_data_start).expect("data start");
        let end = model
            .tensors
            .iter()
            .map(|t| {
                let len = tensor_byte_len(t.qtype, &t.dims).expect("fixture tensor length");
                data_start + t.offset + len
            })
            .max()
            .expect("fixture has tensors");
        fs::write(path, &bytes).expect("write shard header");
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open shard")
            .set_len(end)
            .expect("extend payload sparsely");
    }

    /// The canonical synthetic A3B two-shard layout (with MTP) opens through `open_qwen4_a3b`
    /// at 4096 tokens. The index places a trunk tensor in shard 0 and the engram tensor in
    /// shard 1, and holds none of the 30 MTP tensors (`blk.40.*`) that the generic open does
    /// index from the same files. The payload is sparse and never read.
    #[test]
    fn open_qwen4_a3b_happy_path_indexes_the_canonical_synthetic_split() {
        let (s0, s1) = crate::gguf::qwen4exp_load::tests::synthetic_a3b_two_shard_layout(true);
        let dir = TempDir::new("a3b-happy");
        let p0 = dir.file("split-00001-of-00002.gguf");
        let p1 = dir.file("split-00002-of-00002.gguf");
        write_sparse_shard(&p0, &s0);
        write_sparse_shard(&p1, &s1);
        let engram_name = GGUFModel::from_bytes(&s1.bytes())
            .expect("shard 1 parses")
            .tensors
            .first()
            .expect("shard 1 holds the engram tensor")
            .name
            .clone();
        let is_mtp = |n: &&str| n.starts_with("blk.40.");
        let generic = Qwen4SplitReader::open(&[&p0, &p1]).expect("generic open");
        assert_eq!(generic.tensor_count(), 912);
        assert_eq!(generic.tensor_names().filter(is_mtp).count(), 30);

        let r = open_qwen4_a3b(&[p0, p1], 4096).expect("canonical A3B split opens");
        assert_eq!(r.shard_count(), 2);
        assert_eq!(r.tensor_count(), 912 - 30);
        let mtp: Vec<&str> = r.tensor_names().filter(is_mtp).collect();
        assert!(mtp.is_empty(), "MTP tensors indexed: {mtp:?}");
        let msg = r
            .read_tensor_bytes("blk.40.nextn.eh_proj.weight")
            .expect_err("a skipped MTP tensor is not readable")
            .to_string();
        assert!(
            msg.contains("no tensor named blk.40.nextn.eh_proj.weight"),
            "{msg}"
        );
        let trunk = r.locate("token_embd.weight").expect("trunk tensor indexed");
        assert_eq!(trunk.shard_index, 0);
        let engram = r.locate(&engram_name).expect("engram tensor indexed");
        assert_eq!(engram.shard_index, 1);
    }

    /// Write the synthetic A3B split (sparse payload) into `dir` and return its shard paths.
    fn write_a3b_split(dir: &TempDir, include_mtp: bool) -> [PathBuf; 2] {
        let (s0, s1) =
            crate::gguf::qwen4exp_load::tests::synthetic_a3b_two_shard_layout(include_mtp);
        let p0 = dir.file("split-00001-of-00002.gguf");
        let p1 = dir.file("split-00002-of-00002.gguf");
        write_sparse_shard(&p0, &s0);
        write_sparse_shard(&p1, &s1);
        [p0, p1]
    }

    /// Overwrite `new.len()` bytes of `path` at `skip` bytes past the end of the first
    /// occurrence of `name` in its first 1 MiB (a negative `skip` edits the name itself).
    fn patch_after_name(path: &Path, name: &str, skip: i64, new: &[u8]) {
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .expect("open shard");
        let head = read_prefix(&mut file, path, 1 << 20).expect("read header");
        let at = head
            .windows(name.len())
            .position(|w| w == name.as_bytes())
            .expect("name is in the header");
        let end = i64::try_from(at + name.len()).expect("fits");
        file.seek(SeekFrom::Start(u64::try_from(end + skip).expect("in file")))
            .expect("seek");
        std::io::Write::write_all(&mut file, new).expect("patch");
    }

    #[test]
    fn open_qwen4_a3b_accepts_both_ends_of_the_ctx_bound() {
        let dir = TempDir::new("a3b-ctx-ends");
        let paths = write_a3b_split(&dir, true);
        for ctx in [1usize, 32_768] {
            let r = open_qwen4_a3b(&paths, ctx).expect("ctx in 1..=32768 opens");
            assert_eq!(r.shard_count(), 2, "ctx {ctx}");
        }
    }

    #[test]
    fn open_qwen4_a3b_refuses_a_non_canonical_header_by_key() {
        // Without its MTP layer the set is a valid split but not the A3B profile.
        let dir = TempDir::new("a3b-noncanon");
        let msg = open_qwen4_a3b(&write_a3b_split(&dir, false), 4096)
            .expect_err("non-canonical header refused")
            .to_string();
        assert!(msg.contains("QWEN4-CONFIG-MISMATCH"), "{msg}");
        assert!(msg.contains("mtp_num_hidden_layers"), "{msg}");
    }

    /// Skipped is not unchecked: a bad MTP tensor still refuses the open, by name.
    #[test]
    fn open_qwen4_a3b_refuses_a_bad_mtp_tensor_by_name() {
        const MTP: &str = "blk.40.nextn.enorm.weight";
        const RENAMED: &str = "blk.40.nextn.xnorm.weight";
        // After the name: n_dims u32, one u64 dim, type u32, then the u64 data offset.
        const OFFSET_FIELD: i64 = 4 + 8 + 4;
        let dir = TempDir::new("a3b-bad-mtp");
        let misaligned = 33u64.to_le_bytes();
        let past_end = (1u64 << 50).to_le_bytes();
        let name_start = -i64::try_from(MTP.len()).expect("fits");
        let cases: [(i64, &[u8], &str, &str); 3] = [
            (OFFSET_FIELD, &misaligned, MTP, "not aligned"),
            (OFFSET_FIELD, &past_end, MTP, "truncated payload"),
            (name_start, RENAMED.as_bytes(), RENAMED, "nextn allowlist"),
        ];
        let mut wrong = Vec::new();
        for (skip, bytes, named, reason) in cases {
            let paths = write_a3b_split(&dir, true);
            patch_after_name(&paths[0], MTP, skip, bytes);
            let got = match open_qwen4_a3b(&paths, 4096) {
                Ok(_) => "opened".to_string(),
                Err(e) => e.to_string(),
            };
            if !(got.contains(named) && got.contains(reason)) {
                wrong.push(format!("want {named} {reason}, got: {got}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Bytes this thread has passed through `read` calls so far, as the kernel counts them.
    #[cfg(target_os = "linux")]
    fn thread_bytes_read() -> u64 {
        fs::read_to_string("/proc/thread-self/io")
            .expect("thread io counters")
            .lines()
            .find_map(|l| l.strip_prefix("rchar: ")?.parse().ok())
            .expect("rchar line")
    }

    /// The open reads at most the 1 MiB header probe of each shard, measured by the kernel's
    /// per-thread read counter rather than by the reader's own count. Each shard is over a
    /// hundred times longer than the whole budget, so an open that reads payloads cannot pass.
    #[cfg(target_os = "linux")]
    #[test]
    fn open_qwen4_a3b_reads_no_payload_beyond_the_header_probe() {
        const BUDGET: u64 = 2 * (1 << 20) + (1 << 16);
        let dir = TempDir::new("a3b-no-payload");
        let paths = write_a3b_split(&dir, true);
        let before = thread_bytes_read();
        let r = open_qwen4_a3b(&paths, 4096).expect("opens");
        let read = thread_bytes_read() - before;
        assert!(read > 0, "the counter must see the header reads");
        assert!(read <= BUDGET, "open read {read} bytes, budget {BUDGET}");
        for shard in 0..2 {
            let len = r.shard_file_len(shard).expect("shard length");
            assert!(len > 100 * BUDGET, "shard {shard} is only {len} bytes");
        }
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

    /// `b.q8` sits at relative offset 32, which is 32-aligned but not 64-aligned. The file
    /// declares 64, so the generic open path must refuse it by name.
    #[test]
    fn open_refuses_a_tensor_offset_misaligned_to_the_declared_alignment() {
        let dir = TempDir::new("misaligned-offset");
        let p = dir.file("m.gguf");
        let mut kvs = split_kvs(0, 1, 2);
        kvs.push(Kv::U32("general.alignment", 64));
        write_gguf(
            &p,
            &kvs,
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
        let err = Qwen4SplitReader::open(&[p]).expect_err("offset 32 is not 64-aligned");
        assert!(err.to_string().contains("tensor b.q8"), "{err}");
        assert!(err.to_string().contains("not aligned to 64 bytes"), "{err}");
    }

    /// The alignment is read from the header value, the default 32 when the key is absent,
    /// and a present value that is not a power of two of at least 8 or not an unsigned
    /// integer (including any signed integer, positive or negative) is refused rather than
    /// replaced.
    #[test]
    fn tensor_alignment_reads_the_header_and_refuses_a_bad_value() {
        let dir = TempDir::new("alignment-direct");
        let p = dir.file("a.gguf");
        write_shard(
            &p,
            0,
            1,
            1,
            &[Spec {
                name: "a.f32",
                qtype: 0,
                dims: vec![4],
                data: pattern(1, 16),
            }],
        );
        let mut model = read_shard_header(&p).expect("header").1;
        assert_eq!(tensor_alignment(&model).expect("absent"), 32);
        for (val, expected) in [
            (GGUFValue::UInt8(8), 8u64),
            (GGUFValue::UInt16(64), 64),
            (GGUFValue::UInt32(64), 64),
            (GGUFValue::UInt64(128), 128),
        ] {
            model.metadata.insert("general.alignment".to_string(), val);
            assert_eq!(
                tensor_alignment(&model).expect("unsigned pow2 >= 8"),
                expected
            );
        }
        for bad in [
            GGUFValue::Int8(-32),
            GGUFValue::Int8(32),
            GGUFValue::Int16(64),
            GGUFValue::Int32(32),
            GGUFValue::Int64(64),
            GGUFValue::String("32".to_string()),
        ] {
            model.metadata.insert("general.alignment".to_string(), bad);
            let err = tensor_alignment(&model).expect_err("non-unsigned refused");
            assert!(
                err.to_string()
                    .contains("general.alignment is present but is not an unsigned integer"),
                "{err}"
            );
        }
        for bad in [
            GGUFValue::UInt32(0),
            GGUFValue::UInt32(1),
            GGUFValue::UInt32(2),
            GGUFValue::UInt32(4),
            GGUFValue::UInt32(48),
        ] {
            model.metadata.insert("general.alignment".to_string(), bad);
            let err = tensor_alignment(&model).expect_err("not a power of two >= 8");
            assert!(err.to_string().contains("is not a power of two"), "{err}");
        }
    }

    /// Each shard's tensor data start rounds up to its own `general.alignment` across
    /// unsigned widths (`UInt8`..`UInt64`) or defaults to 32 when absent.
    #[test]
    fn open_honours_per_shard_general_alignment_and_reads_exact_bytes() {
        let dir = TempDir::new("per-shard-align");
        let f32s = |name, seed| Spec {
            name,
            qtype: 0,
            dims: vec![4],
            data: pattern(seed, 16),
        };
        // Shard 0: UInt8(64) with header end 200 (224 at 32 vs 256 at 64);
        // Shard 1: UInt64(128) with header end 220 (224 at 32 vs 256 at 128).
        let (p0, p1) = (dir.file("s0.gguf"), dir.file("s1.gguf"));
        let mut kvs0 = split_kvs(0, 2, 3);
        kvs0.push(Kv::Raw("general.alignment", 0, vec![64u8]));
        let a_name = "a_pad_to_miss_32_boundary.f32";
        assert_eq!(write_gguf_aligned(&p0, &kvs0, &[f32s(a_name, 11)], 64), 256);
        let mut kvs1 = split_kvs(1, 2, 3);
        kvs1.push(Kv::Raw(
            "general.alignment",
            10,
            128u64.to_le_bytes().to_vec(),
        ));
        let s1 = [
            f32s("b.f32", 22),
            Spec {
                name: "c.q8",
                qtype: 8,
                dims: vec![64],
                data: pattern(33, 68),
            },
        ];
        assert_eq!(write_gguf_aligned(&p1, &kvs1, &s1, 128), 256);
        let r = Qwen4SplitReader::open(&[p0, p1]).expect("disagreeing unsigned alignments open");
        assert_eq!(r.locate(a_name).map(|l| l.file_offset), Some(256));
        assert_eq!(r.locate("b.f32").map(|l| l.file_offset), Some(256));
        assert_eq!(r.locate("c.q8").map(|l| l.file_offset), Some(384));
        assert_eq!(r.read_tensor_bytes(a_name).expect("a"), pattern(11, 16));
        assert_eq!(r.read_tensor_bytes("b.f32").expect("b"), pattern(22, 16));
        assert_eq!(r.read_tensor_bytes("c.q8").expect("c"), pattern(33, 68));
    }

    /// Invalid `general.alignment` values (signed integers, non-integers, 0, < 8, non-powers
    /// of two, and huge alignments landing past EOF) are refused by name on `open`.
    #[test]
    fn open_refuses_each_invalid_general_alignment_by_name() {
        let dir = TempDir::new("bad-align-open");
        let spec = [Spec {
            name: "t.f32",
            qtype: 0,
            dims: vec![4],
            data: pattern(1, 16),
        }];
        let mut cases: Vec<(u32, Vec<u8>, &str)> = vec![
            (1, vec![32i8 as u8], "not an unsigned integer"),
            (1, vec![(-32i8) as u8], "not an unsigned integer"),
            (3, 64i16.to_le_bytes().to_vec(), "not an unsigned integer"),
            (5, 32i32.to_le_bytes().to_vec(), "not an unsigned integer"),
            (
                5,
                (-32i32).to_le_bytes().to_vec(),
                "not an unsigned integer",
            ),
            (11, 64i64.to_le_bytes().to_vec(), "not an unsigned integer"),
            (6, 32.0f32.to_le_bytes().to_vec(), "not an unsigned integer"),
            (
                8,
                [2u64.to_le_bytes().as_slice(), b"32"].concat(),
                "not an unsigned integer",
            ),
            (10, u64::MAX.to_le_bytes().to_vec(), "not a power of two"),
            (10, (1u64 << 63).to_le_bytes().to_vec(), "truncated payload"),
        ];
        for bad in [0u32, 1, 2, 4, 12, 24, 33, 48, u32::MAX] {
            cases.push((4, bad.to_le_bytes().to_vec(), "not a power of two"));
        }
        for (idx, (ty, raw, expected)) in cases.into_iter().enumerate() {
            let p = dir.file(&format!("bad-{idx}.gguf"));
            let mut kvs = split_kvs(0, 1, 1);
            kvs.push(Kv::Raw("general.alignment", ty, raw));
            write_gguf(&p, &kvs, &spec);
            let err = Qwen4SplitReader::open(&[p])
                .expect_err("invalid alignment refused")
                .to_string();
            assert!(
                err.contains(expected)
                    && (err.contains("general.alignment") || err.contains("tensor t.f32")),
                "case {idx} (type {ty}): expected {expected:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn metadata_u64_reads_every_integer_width_and_refuses_negatives_by_name() {
        let widths = [
            GGUFValue::UInt8(2),
            GGUFValue::UInt16(2),
            GGUFValue::UInt32(2),
            GGUFValue::UInt64(2),
            GGUFValue::Int8(2),
            GGUFValue::Int16(2),
            GGUFValue::Int32(2),
            GGUFValue::Int64(2),
        ];
        for v in &widths {
            assert_eq!(metadata_u64("split.count", v).expect("2"), 2);
        }
        for v in [
            GGUFValue::Int8(-1),
            GGUFValue::Int16(-1),
            GGUFValue::Int32(-1),
            GGUFValue::Int64(-1),
        ] {
            let err = metadata_u64("split.count", &v).expect_err("negative refused");
            assert!(
                err.to_string().contains("split.count is negative (-1)"),
                "{err}"
            );
        }
        let err = metadata_u64("split.count", &GGUFValue::String("2".to_string()))
            .expect_err("a string is not an integer");
        assert!(
            err.to_string()
                .contains("split.count is present but is not an unsigned integer"),
            "{err}"
        );
    }

    #[test]
    fn agree_byte_len_refuses_a_disagreement_by_name() {
        agree_byte_len("t.f32", 16, 16).expect("equal lengths agree");
        let err = agree_byte_len("t.f32", 16, 17).expect_err("different lengths refused");
        assert!(err.to_string().contains("tensor t.f32"), "{err}");
        assert!(
            err.to_string()
                .contains("16 bytes by its header and 17 bytes"),
            "{err}"
        );
    }

    /// The index's byte length (`tensor_byte_len`) and the load plan's (`byte_size`) agree for
    /// every ggml type and for 1-D and 2-D shapes whose `ne0` is a whole number of blocks.
    #[test]
    fn indexed_and_planned_byte_len_agree_for_every_ggml_type() {
        for t in ggml_type_table::GGML_TYPES {
            let block = u64::try_from(t.blck_size).expect("block size fits");
            for k in [1u64, 2, 7] {
                let ne0 = k * block;
                for dims in [vec![ne0], vec![3, ne0]] {
                    let indexed = tensor_byte_len(t.id, &dims).expect("whole blocks");
                    let planned =
                        u64::try_from(ggml_type_table::byte_size(t.id, &dims).expect("sized"))
                            .expect("fits");
                    assert_eq!(indexed, planned, "{} dims {dims:?}", t.name);
                }
            }
        }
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

    /// The generic `open` path on a 1 GiB sparse shard: it opens, its one tensor is indexed at
    /// its exact offset, and the tensor is readable from its bytes. This asserts the index and
    /// the bytes only; the bounded-prefix property is asserted by the test above, through
    /// `read_shard_header_with`, which returns the prefix length.
    #[test]
    fn open_indexes_a_one_gib_sparse_shard_and_reads_its_tensor() {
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

    /// A header that is corrupt, not short, is refused at the first probe that shows it. The
    /// metadata count is patched to 20000, over the parser's limit of 10000. The first probe of
    /// 64 bytes holds the whole fixed header, so the refusal names 64 bytes: the prefix did not
    /// grow towards the ceiling (here the file's length, over 64) to reread it.
    #[test]
    fn corrupt_header_is_refused_at_the_first_probe_without_growing() {
        let dir = TempDir::new("corrupt-header");
        let p = dir.file("c.gguf");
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
        let mut bytes = fs::read(&p).expect("read");
        assert!(
            bytes.len() > 64,
            "the fixture must be longer than the probe"
        );
        bytes[16..24].copy_from_slice(&20_000u64.to_le_bytes());
        fs::write(&p, &bytes).expect("write");
        let Err(err) = read_shard_header_with(&p, 64, 1 << 20) else {
            panic!("a metadata count of 20000 must be refused");
        };
        let msg = err.to_string();
        assert!(msg.contains("does not parse within 64 bytes"), "{msg}");
        assert!(msg.contains("metadata_count 20000 exceeds"), "{msg}");
    }

    /// A short prefix is told from a corrupt one by the parser's end-of-input text: a prefix
    /// that stops mid-header is a short read, and a corrupt count is not.
    #[test]
    fn ran_out_of_bytes_tells_a_short_prefix_from_a_corrupt_header() {
        let dir = TempDir::new("classify");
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
        let bytes = fs::read(&p).expect("read");
        let Err(short) = GGUFModel::from_bytes(&bytes[..40]) else {
            panic!("a 40-byte prefix is mid-header");
        };
        assert!(ran_out_of_bytes(&short), "{short}");
        let mut corrupt = bytes;
        corrupt[16..24].copy_from_slice(&20_000u64.to_le_bytes());
        let Err(bad) = GGUFModel::from_bytes(&corrupt) else {
            panic!("a metadata count of 20000 is refused");
        };
        assert!(!ran_out_of_bytes(&bad), "{bad}");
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
        let err = locate_tensor(0, u64::MAX, 1, 32, &t).expect_err("offset overflows");
        assert!(
            err.to_string().contains("t.f32 offset overflows u64"),
            "{err}"
        );
        t.offset = 0;
        let err = locate_tensor(0, u64::MAX, u64::MAX - 8, 32, &t).expect_err("end overflows");
        assert!(err.to_string().contains("t.f32 end overflows u64"), "{err}");
    }

    #[test]
    fn open_exposes_shard_zero_metadata() {
        let dir = TempDir::new("meta");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1]).expect("open");
        assert_eq!(r.metadata().get("split.count"), Some(&GGUFValue::UInt32(2)));
    }

    #[cfg(unix)]
    #[test]
    fn read_at_reuses_cached_shard_fd_via_pread_after_first_read() {
        let dir = TempDir::new("cached-fd-pread");
        let (p0, p1, _, _) = write_two_shards(&dir);
        let r = Qwen4SplitReader::open(&[p0, p1.clone()]).expect("open");
        // First read lazily opens shard 1 and caches its FD.
        let want_c = r.read_tensor_bytes("c.q8").expect("first read of c.q8");
        assert!(!want_c.is_empty());
        // Unlinking shard 1 proves subsequent reads reuse the cached FD via pread (no re-open).
        fs::remove_file(&p1).expect("unlink shard 1 after FD cached");
        let got_second = r.read_tensor_bytes("c.q8").expect("cached FD pread");
        assert_eq!(got_second, want_c);
        let got_slice = r
            .read_tensor_range("c.q8", 4, 8)
            .expect("cached FD ranged pread");
        assert_eq!(got_slice, want_c[4..12]);
        // Shard 0 was NOT opened yet; reading a.f32 opens shard 0 independently.
        let got_a = r.read_tensor_bytes("a.f32").expect("shard 0 read");
        assert!(!got_a.is_empty());
    }
}
