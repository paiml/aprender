//! `APRNB1` named-entry bundle: a notebook YAML, its hash-chained record log and its
//! content-addressed blobs in one deterministic byte stream, with a `manifest.json` that
//! pins every entry.
//!
//! Framing (all integers little-endian):
//!
//! ```text
//! BUNDLE_MAGIC (8) | u32 entry_count | [u32 name_len | name | u64 data_len | data]... | sha256(manifest.json) (32)
//! ```
//!
//! Entries are strictly sorted by name, so identical inputs give byte-identical archives.
//! Entry names are `notebook.yaml`, `record.jsonl`, `manifest.json` or `blobs/<id>`. The
//! manifest is RFC 8785 canonical JSON. Packing and unpacking touch no filesystem and no
//! clock.

#![forbid(unsafe_code)]

use crate::hash::{is_sha256_hex, sha256_hex, to_hex};
use crate::jcs::to_canonical_string;
use crate::record::{parse_log, verify_chain};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use thiserror::Error;

/// The 8-byte magic that opens every bundle: `APRNB1` with its version digits and a NUL.
pub const BUNDLE_MAGIC: &[u8; 8] = b"APRNB01\0";

/// The manifest schema version this code writes and accepts.
pub const FORMAT_VERSION: u32 = 1;

const NOTEBOOK_ENTRY: &str = "notebook.yaml";
const RECORD_ENTRY: &str = "record.jsonl";
const MANIFEST_ENTRY: &str = "manifest.json";
const BLOB_PREFIX: &str = "blobs/";
const TRAILER_LEN: usize = 32;

/// Why a bundle cannot be packed, or why an archive is refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BundleError {
    /// The input does not start with `BUNDLE_MAGIC`.
    #[error("not an APRNB bundle: bad magic")]
    InvalidMagic,
    /// The input ends before its framing says it should.
    #[error("bundle is truncated")]
    Truncated,
    /// Two entries carry the same name.
    #[error("duplicate entry {0:?}")]
    DuplicateEntry(String),
    /// Entries are not in strictly ascending name order.
    #[error("entries are not sorted by name")]
    UnsortedEntries,
    /// A name is not `notebook.yaml`, `record.jsonl`, `manifest.json` or `blobs/<id>`.
    #[error("invalid entry name {0:?}")]
    InvalidEntryName(String),
    /// A required entry is absent.
    #[error("required entry {0} is missing")]
    MissingRequiredEntry(&'static str),
    /// An entry's bytes do not match the digest the manifest records for it.
    #[error("entry {name:?}: expected {expected}, found {actual}")]
    DigestMismatch {
        /// The entry name.
        name: String,
        /// What the manifest records.
        expected: String,
        /// What the bytes are.
        actual: String,
    },
    /// The manifest does not match the trailer that pins it, or the entry set.
    #[error("manifest mismatch: expected {expected}, found {actual}")]
    ManifestMismatch {
        /// What the bundle claims.
        expected: String,
        /// What was found.
        actual: String,
    },
    /// Bytes that must be UTF-8 are not.
    #[error("{0} is not valid UTF-8")]
    InvalidUtf8(String),
    /// The manifest, or the record it describes, cannot be read or does not verify.
    #[error("invalid manifest: {0}")]
    InvalidManifest(String),
    /// Bytes remain after the trailer.
    #[error("{0} trailing bytes after the trailer")]
    TrailingBytes(usize),
}

/// One named byte string in a bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleEntry {
    /// The entry name.
    pub name: String,
    /// SHA-256 of `bytes`, 64 lowercase hex digits.
    pub sha256: String,
    /// The entry's bytes.
    pub bytes: Vec<u8>,
}

/// The digest a manifest records for one entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryDigest {
    /// SHA-256 of the entry, 64 lowercase hex digits.
    pub sha256: String,
    /// The entry's length in bytes.
    pub byte_len: u64,
}

/// The `manifest.json` of a bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleManifest {
    /// Always `FORMAT_VERSION` for bundles this code writes.
    pub format_version: u32,
    /// The notebook name; it also seeds the record's genesis hash.
    pub notebook_name: String,
    /// `entry_hash` of the last record line, or `None` for an empty record.
    pub record_head: Option<String>,
    /// One digest per entry, `manifest.json` excluded.
    pub entries: BTreeMap<String, EntryDigest>,
}

/// A verified bundle: its manifest and every entry, `manifest.json` included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleView {
    /// The verified manifest.
    pub manifest: BundleManifest,
    /// Every archive entry by name, `manifest.json` included.
    pub entries: BTreeMap<String, Vec<u8>>,
}

impl BundleManifest {
    fn to_value(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("format_version".into(), Value::from(self.format_version));
        obj.insert(
            "notebook_name".into(),
            Value::String(self.notebook_name.clone()),
        );
        if let Some(head) = &self.record_head {
            obj.insert("record_head".into(), Value::String(head.clone()));
        }
        let entries: Map<String, Value> = self
            .entries
            .iter()
            .map(|(name, digest)| (name.clone(), digest_value(digest)))
            .collect();
        obj.insert("entries".into(), Value::Object(entries));
        Value::Object(obj)
    }

    fn canonical_bytes(&self) -> Result<Vec<u8>, BundleError> {
        to_canonical_string(&self.to_value())
            .map(String::into_bytes)
            .map_err(|e| bad(e.to_string()))
    }
}

fn digest_value(digest: &EntryDigest) -> Value {
    let mut obj = Map::new();
    obj.insert("sha256".into(), Value::String(digest.sha256.clone()));
    obj.insert("byte_len".into(), Value::from(digest.byte_len));
    Value::Object(obj)
}

fn bad(msg: impl Into<String>) -> BundleError {
    BundleError::InvalidManifest(msg.into())
}

/// A blob id: non-empty printable ASCII, no `..`, not absolute.
fn valid_blob_id(id: &str) -> bool {
    !id.is_empty()
        && !id.contains("..")
        && !id.starts_with('/')
        && id.bytes().all(|b| (b' '..=b'~').contains(&b))
}

/// Accepts exactly the three fixed names and `blobs/<valid id>`.
fn check_entry_name(name: &str) -> Result<(), BundleError> {
    let fixed = matches!(name, NOTEBOOK_ENTRY | RECORD_ENTRY | MANIFEST_ENTRY);
    let blob = name.strip_prefix(BLOB_PREFIX).is_some_and(valid_blob_id);
    if fixed || blob {
        Ok(())
    } else {
        Err(BundleError::InvalidEntryName(name.to_string()))
    }
}

fn entry(name: &str, bytes: &[u8]) -> Result<BundleEntry, BundleError> {
    check_entry_name(name)?;
    Ok(BundleEntry {
        name: name.to_string(),
        sha256: sha256_hex(bytes),
        bytes: bytes.to_vec(),
    })
}

fn digest_of(bytes: &[u8]) -> Result<EntryDigest, BundleError> {
    Ok(EntryDigest {
        sha256: sha256_hex(bytes),
        byte_len: u64::try_from(bytes.len()).map_err(|_| bad("entry longer than u64"))?,
    })
}

/// `entry_hash` of the last record line, after the whole chain verifies against
/// `notebook_name`. An empty record has no head.
fn record_head(notebook_name: &str, record: &[u8]) -> Result<Option<String>, BundleError> {
    if record.is_empty() {
        return Ok(None);
    }
    let text = std::str::from_utf8(record)
        .map_err(|_| BundleError::InvalidUtf8(RECORD_ENTRY.to_string()))?;
    let lines = parse_log(text).map_err(|e| bad(format!("{RECORD_ENTRY}: {e}")))?;
    if lines.is_empty() {
        return Ok(None);
    }
    verify_chain(notebook_name, &lines, None)
        .map(Some)
        .map_err(|e| bad(format!("{RECORD_ENTRY}: {e}")))
}

fn len_u32(n: usize) -> Result<u32, BundleError> {
    u32::try_from(n).map_err(|_| bad("length exceeds u32"))
}

/// Write `entries` in the given order behind `trailer`.
fn frame(entries: &[BundleEntry], trailer: &[u8; TRAILER_LEN]) -> Result<Vec<u8>, BundleError> {
    let mut out = Vec::new();
    out.extend_from_slice(BUNDLE_MAGIC);
    out.extend_from_slice(&len_u32(entries.len())?.to_le_bytes());
    for e in entries {
        out.extend_from_slice(&len_u32(e.name.len())?.to_le_bytes());
        out.extend_from_slice(e.name.as_bytes());
        let data_len = u64::try_from(e.bytes.len()).map_err(|_| bad("entry longer than u64"))?;
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&e.bytes);
    }
    out.extend_from_slice(trailer);
    Ok(out)
}

/// Pack a notebook, its record and its blobs into one deterministic bundle.
///
/// `blobs` maps each id to its bytes; the entry is `blobs/<id>`. The record must verify as a
/// hash chain against `notebook_name`, and its head is written into the manifest.
///
/// # Errors
///
/// [`BundleError::InvalidManifest`] for an empty notebook name or a record that does not
/// verify; [`BundleError::InvalidEntryName`] for a blob id that is empty, absolute, contains
/// `..`, or is not printable ASCII.
pub fn pack_bundle(
    notebook_name: &str,
    notebook_yaml: &[u8],
    record_jsonl: &[u8],
    blobs: &BTreeMap<String, Vec<u8>>,
) -> Result<Vec<u8>, BundleError> {
    if notebook_name.is_empty() {
        return Err(bad("notebook_name is empty"));
    }
    let mut entries = vec![
        entry(NOTEBOOK_ENTRY, notebook_yaml)?,
        entry(RECORD_ENTRY, record_jsonl)?,
    ];
    for (id, bytes) in blobs {
        if !valid_blob_id(id) {
            return Err(BundleError::InvalidEntryName(id.clone()));
        }
        entries.push(entry(&format!("{BLOB_PREFIX}{id}"), bytes)?);
    }
    let mut digests = BTreeMap::new();
    for e in &entries {
        digests.insert(e.name.clone(), digest_of(&e.bytes)?);
    }
    let manifest = BundleManifest {
        format_version: FORMAT_VERSION,
        notebook_name: notebook_name.to_string(),
        record_head: record_head(notebook_name, record_jsonl)?,
        entries: digests,
    };
    let manifest_bytes = manifest.canonical_bytes()?;
    entries.push(entry(MANIFEST_ENTRY, &manifest_bytes)?);
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let trailer: [u8; TRAILER_LEN] = Sha256::digest(&manifest_bytes).into();
    frame(&entries, &trailer)
}

/// A cursor over the archive that never reads past its end.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], BundleError> {
        let end = self.pos.checked_add(n).ok_or(BundleError::Truncated)?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(BundleError::Truncated)?;
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, BundleError> {
        let raw: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| BundleError::Truncated)?;
        Ok(u32::from_le_bytes(raw))
    }

    fn u64(&mut self) -> Result<u64, BundleError> {
        let raw: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| BundleError::Truncated)?;
        Ok(u64::from_le_bytes(raw))
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
}

/// Read one framed entry. Names must be valid and strictly greater than `prev`.
fn read_entry(
    reader: &mut Reader<'_>,
    prev: Option<&str>,
) -> Result<(String, Vec<u8>), BundleError> {
    let name_len = usize::try_from(reader.u32()?).map_err(|_| BundleError::Truncated)?;
    let name_bytes = reader.take(name_len)?;
    let name = std::str::from_utf8(name_bytes)
        .map_err(|_| BundleError::InvalidUtf8(String::from_utf8_lossy(name_bytes).into_owned()))?
        .to_string();
    check_entry_name(&name)?;
    match prev {
        Some(p) if p == name => return Err(BundleError::DuplicateEntry(name)),
        Some(p) if name.as_str() < p => return Err(BundleError::UnsortedEntries),
        _ => {}
    }
    let data_len = usize::try_from(reader.u64()?).map_err(|_| BundleError::Truncated)?;
    let data = reader.take(data_len)?.to_vec();
    Ok((name, data))
}

/// Read the magic, the entry table and the trailer, and refuse trailing bytes.
fn read_archive(bytes: &[u8]) -> Result<(BTreeMap<String, Vec<u8>>, &[u8]), BundleError> {
    let mut reader = Reader::new(bytes);
    if reader.take(BUNDLE_MAGIC.len())? != BUNDLE_MAGIC.as_slice() {
        return Err(BundleError::InvalidMagic);
    }
    let count = reader.u32()?;
    let mut entries = BTreeMap::new();
    let mut prev: Option<String> = None;
    for _ in 0..count {
        let (name, data) = read_entry(&mut reader, prev.as_deref())?;
        prev = Some(name.clone());
        entries.insert(name, data);
    }
    let trailer = reader.take(TRAILER_LEN)?;
    match reader.remaining() {
        0 => Ok((entries, trailer)),
        rest => Err(BundleError::TrailingBytes(rest)),
    }
}

fn digest_from_value(entry: &Value) -> Result<EntryDigest, BundleError> {
    let obj = entry
        .as_object()
        .ok_or_else(|| bad("entry digest is not an object"))?;
    let sha256 = match obj.get("sha256") {
        Some(Value::String(h)) if is_sha256_hex(h) => h.clone(),
        _ => return Err(bad("entry sha256 is not 64 lowercase hex digits")),
    };
    let byte_len = obj
        .get("byte_len")
        .and_then(Value::as_u64)
        .ok_or_else(|| bad("entry byte_len is not an unsigned integer"))?;
    Ok(EntryDigest { sha256, byte_len })
}

fn manifest_from_value(value: &Value) -> Result<BundleManifest, BundleError> {
    let obj = value
        .as_object()
        .ok_or_else(|| bad("manifest is not a JSON object"))?;
    let format_version = obj
        .get("format_version")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|v| *v == FORMAT_VERSION)
        .ok_or_else(|| bad("unsupported format_version"))?;
    let notebook_name = obj
        .get("notebook_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad("notebook_name is missing or empty"))?
        .to_string();
    let record_head = match obj.get("record_head") {
        None => None,
        Some(Value::String(h)) if is_sha256_hex(h) => Some(h.clone()),
        Some(_) => return Err(bad("record_head is not 64 lowercase hex digits")),
    };
    let raw = obj
        .get("entries")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("entries is missing or not an object"))?;
    let mut entries = BTreeMap::new();
    for (name, digest) in raw {
        if name.as_str() == MANIFEST_ENTRY {
            return Err(bad("manifest.json lists itself"));
        }
        check_entry_name(name).map_err(|_| bad(format!("manifest lists invalid name {name:?}")))?;
        entries.insert(name.clone(), digest_from_value(digest)?);
    }
    Ok(BundleManifest {
        format_version,
        notebook_name,
        record_head,
        entries,
    })
}

/// Parse `manifest.json`, and refuse it unless it is the canonical form of what it says.
fn parse_manifest(bytes: &[u8]) -> Result<BundleManifest, BundleError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| BundleError::InvalidUtf8(MANIFEST_ENTRY.to_string()))?;
    let value: Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
    let manifest = manifest_from_value(&value)?;
    if manifest.canonical_bytes()? != bytes {
        return Err(bad("manifest.json is not in canonical form"));
    }
    Ok(manifest)
}

fn check_digest(name: &str, digest: &EntryDigest, data: &[u8]) -> Result<(), BundleError> {
    let actual_len = u64::try_from(data.len()).unwrap_or(u64::MAX);
    if digest.byte_len != actual_len {
        return Err(BundleError::DigestMismatch {
            name: name.to_string(),
            expected: format!("{} bytes", digest.byte_len),
            actual: format!("{actual_len} bytes"),
        });
    }
    let actual = sha256_hex(data);
    if digest.sha256 != actual {
        return Err(BundleError::DigestMismatch {
            name: name.to_string(),
            expected: digest.sha256.clone(),
            actual,
        });
    }
    Ok(())
}

/// Every archive entry (bar the manifest) must be listed with matching bytes, and every
/// listed entry must be present.
fn verify_entries(
    manifest: &BundleManifest,
    entries: &BTreeMap<String, Vec<u8>>,
) -> Result<(), BundleError> {
    for (name, data) in entries {
        if name.as_str() == MANIFEST_ENTRY {
            continue;
        }
        let digest = manifest
            .entries
            .get(name)
            .ok_or_else(|| BundleError::ManifestMismatch {
                expected: format!("no entry {name}"),
                actual: "present".to_string(),
            })?;
        check_digest(name, digest, data)?;
    }
    for name in manifest.entries.keys() {
        if !entries.contains_key(name) {
            return Err(BundleError::ManifestMismatch {
                expected: format!("entry {name}"),
                actual: "absent".to_string(),
            });
        }
    }
    Ok(())
}

/// Parse, pin and verify an archive whose entries are already read.
fn verify(entries: BTreeMap<String, Vec<u8>>, trailer: &[u8]) -> Result<BundleView, BundleError> {
    let manifest_bytes = entries
        .get(MANIFEST_ENTRY)
        .ok_or(BundleError::MissingRequiredEntry(MANIFEST_ENTRY))?;
    if !entries.contains_key(NOTEBOOK_ENTRY) {
        return Err(BundleError::MissingRequiredEntry(NOTEBOOK_ENTRY));
    }
    let pinned = to_hex(trailer);
    let actual = sha256_hex(manifest_bytes);
    if pinned != actual {
        return Err(BundleError::ManifestMismatch {
            expected: pinned,
            actual,
        });
    }
    let manifest = parse_manifest(manifest_bytes)?;
    verify_entries(&manifest, &entries)?;
    let record = entries.get(RECORD_ENTRY).map_or(&[][..], Vec::as_slice);
    let head = record_head(&manifest.notebook_name, record)?;
    if head != manifest.record_head {
        return Err(BundleError::ManifestMismatch {
            expected: manifest
                .record_head
                .clone()
                .unwrap_or_else(|| "none".into()),
            actual: head.unwrap_or_else(|| "none".into()),
        });
    }
    Ok(BundleView { manifest, entries })
}

/// Unpack a bundle and verify every byte against its manifest.
///
/// Checks, in order: magic, framing (no truncation, no trailing bytes), name validity and
/// strictly ascending unique names, the required `notebook.yaml` and `manifest.json`, the
/// trailer against the SHA-256 of `manifest.json`, the manifest's canonical form, every
/// entry's length and SHA-256 (no missing, extra or altered entry), and the record head.
///
/// # Errors
///
/// Returns the first [`BundleError`] that applies.
pub fn unpack_and_verify(bytes: &[u8]) -> Result<BundleView, BundleError> {
    let (entries, trailer) = read_archive(bytes)?;
    verify(entries, trailer)
}

/// Deterministic human-readable summary of a verified bundle. Entry lines follow the
/// manifest's name order.
#[must_use]
pub fn render_view_summary(view: &BundleView) -> String {
    let m = &view.manifest;
    let mut out = String::new();
    let _ = writeln!(out, "notebook: {}", m.notebook_name);
    let _ = writeln!(out, "format_version: {}", m.format_version);
    let _ = writeln!(
        out,
        "record_head: {}",
        m.record_head.as_deref().unwrap_or("none")
    );
    let _ = writeln!(out, "entries: {}", m.entries.len());
    for (name, digest) in &m.entries {
        let _ = writeln!(out, "{name} {} sha256:{}", digest.byte_len, digest.sha256);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::ChainWriter;

    const NOTEBOOK: &[u8] = b"notebook: cohort\nversion: 1\nstate: draft\nsteps: []\n";

    fn record() -> Vec<u8> {
        let mut w = ChainWriter::new("cohort");
        for step in ["prep", "fit"] {
            let mut fields = Map::new();
            fields.insert("step_id".into(), Value::String(step.into()));
            fields.insert("step_kind".into(), Value::String("prose".into()));
            fields.insert(
                "step_decl_sha256".into(),
                Value::String(sha256_hex(step.as_bytes())),
            );
            w.append(fields, Map::new()).expect("append");
        }
        w.to_jsonl().expect("jsonl").into_bytes()
    }

    fn blobs() -> BTreeMap<String, Vec<u8>> {
        BTreeMap::from([
            ("alpha".to_string(), b"alpha-payload".to_vec()),
            ("beta".to_string(), b"beta".to_vec()),
        ])
    }

    fn pack() -> Vec<u8> {
        pack_bundle("cohort", NOTEBOOK, &record(), &blobs()).expect("pack")
    }

    fn view() -> BundleView {
        unpack_and_verify(&pack()).expect("verify")
    }

    fn unpack_err(bytes: &[u8]) -> BundleError {
        unpack_and_verify(bytes).expect_err("refused")
    }

    fn ent(name: &str, bytes: &[u8]) -> BundleEntry {
        BundleEntry {
            name: name.to_string(),
            sha256: sha256_hex(bytes),
            bytes: bytes.to_vec(),
        }
    }

    /// Every entry of `v`, in name order, `manifest.json` included.
    fn entries_of(v: &BundleView) -> Vec<BundleEntry> {
        v.entries
            .iter()
            .map(|(name, bytes)| ent(name, bytes))
            .collect()
    }

    /// Frame `entries` in the order given; the trailer pins `manifest.json` when present.
    fn archive_of(entries: &[BundleEntry]) -> Vec<u8> {
        let trailer: [u8; TRAILER_LEN] = entries
            .iter()
            .find(|e| e.name.as_str() == MANIFEST_ENTRY)
            .map_or([0u8; TRAILER_LEN], |m| Sha256::digest(&m.bytes).into());
        frame(entries, &trailer).expect("frame")
    }

    /// Swap the `manifest.json` entry for `bytes`, keeping the list sorted.
    fn with_manifest(mut list: Vec<BundleEntry>, bytes: &[u8]) -> Vec<BundleEntry> {
        list.retain(|e| e.name.as_str() != MANIFEST_ENTRY);
        list.push(ent(MANIFEST_ENTRY, bytes));
        list.sort_by(|a, b| a.name.cmp(&b.name));
        list
    }

    fn find(haystack: &[u8], needle: &[u8]) -> usize {
        haystack
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("needle present")
    }

    fn flipped(bytes: &[u8], at: usize) -> Vec<u8> {
        let mut out = bytes.to_vec();
        out[at] ^= 1;
        out
    }

    #[test]
    fn round_trip_recovers_every_entry_and_manifest_field() {
        let v = view();
        assert_eq!(v.manifest.format_version, FORMAT_VERSION);
        assert_eq!(v.manifest.notebook_name, "cohort");
        assert_eq!(v.entries["notebook.yaml"], NOTEBOOK);
        assert_eq!(v.entries["record.jsonl"], record());
        assert_eq!(v.entries["blobs/alpha"], b"alpha-payload");
        assert_eq!(v.entries["blobs/beta"], b"beta");
        assert_eq!(v.entries.len(), 5, "four entries plus manifest.json");
        assert_eq!(v.manifest.entries.len(), 4);
        assert!(!v.manifest.entries.contains_key(MANIFEST_ENTRY));
    }

    #[test]
    fn pack_is_byte_identical_on_repeated_calls() {
        let first = pack();
        assert_eq!(first, pack());
        let reversed: BTreeMap<String, Vec<u8>> = blobs().into_iter().rev().collect();
        assert_eq!(
            first,
            pack_bundle("cohort", NOTEBOOK, &record(), &reversed).expect("pack")
        );
    }

    #[test]
    fn record_head_is_the_last_entry_hash() {
        let text = std::str::from_utf8(&record()).expect("utf8").to_string();
        let lines = parse_log(&text).expect("parse");
        let last = lines.last().expect("line").entry_hash.clone();
        assert_eq!(view().manifest.record_head, Some(last));
    }

    #[test]
    fn empty_record_has_no_head() {
        let bytes = pack_bundle("cohort", NOTEBOOK, b"", &BTreeMap::new()).expect("pack");
        let v = unpack_and_verify(&bytes).expect("verify");
        assert_eq!(v.manifest.record_head, None);
        assert!(render_view_summary(&v).contains("record_head: none\n"));
    }

    #[test]
    fn one_bit_flip_in_each_data_entry_is_a_digest_mismatch() {
        let good = pack();
        let v = view();
        for name in ["notebook.yaml", "record.jsonl", "blobs/alpha"] {
            let data = &v.entries[name];
            let at = find(&good, data) + data.len() / 2;
            let err = unpack_err(&flipped(&good, at));
            assert!(
                matches!(&err, BundleError::DigestMismatch { name: n, .. } if n.as_str() == name),
                "{name}: {err:?}"
            );
        }
    }

    #[test]
    fn one_bit_flip_in_the_manifest_or_trailer_is_a_manifest_mismatch() {
        let good = pack();
        let manifest = view().entries[MANIFEST_ENTRY].clone();
        let in_manifest = find(&good, &manifest) + 3;
        assert!(matches!(
            unpack_err(&flipped(&good, in_manifest)),
            BundleError::ManifestMismatch { .. }
        ));
        assert!(matches!(
            unpack_err(&flipped(&good, good.len() - 1)),
            BundleError::ManifestMismatch { .. }
        ));
    }

    #[test]
    fn every_single_bit_flip_anywhere_is_refused() {
        let good = pack();
        for i in 0..good.len() {
            for bit in 0..8 {
                let mut bad_bytes = good.clone();
                bad_bytes[i] ^= 1 << bit;
                assert!(
                    unpack_and_verify(&bad_bytes).is_err(),
                    "bit {bit} of byte {i} went unnoticed"
                );
            }
        }
    }

    #[test]
    fn bad_magic_is_refused() {
        let mut bytes = pack();
        bytes[0] = b'X';
        assert_eq!(unpack_err(&bytes), BundleError::InvalidMagic);
    }

    #[test]
    fn every_proper_prefix_is_truncated() {
        let good = pack();
        for len in 0..good.len() {
            assert_eq!(
                unpack_err(&good[..len]),
                BundleError::Truncated,
                "prefix of {len} bytes"
            );
        }
    }

    #[test]
    fn trailing_garbage_is_refused() {
        let mut bytes = pack();
        bytes.extend_from_slice(&[0, 0, 7]);
        assert_eq!(unpack_err(&bytes), BundleError::TrailingBytes(3));
    }

    #[test]
    fn duplicate_entry_names_are_refused() {
        let mut list = entries_of(&view());
        list.insert(1, list[0].clone());
        assert_eq!(
            unpack_err(&archive_of(&list)),
            BundleError::DuplicateEntry("blobs/alpha".into())
        );
    }

    #[test]
    fn unsorted_entry_names_are_refused() {
        let list = entries_of(&view());
        let mut reordered = vec![list[4].clone(), list[3].clone()];
        reordered.extend_from_slice(&list[..3]);
        assert_eq!(
            unpack_err(&archive_of(&reordered)),
            BundleError::UnsortedEntries
        );
    }

    #[test]
    fn invalid_entry_names_are_refused() {
        for name in ["../escape", "blobs/../escape", "blobs/", "evil.txt"] {
            let list = vec![ent(name, b"x"), ent(MANIFEST_ENTRY, b"{}")];
            assert_eq!(
                unpack_err(&archive_of(&list)),
                BundleError::InvalidEntryName(name.into()),
                "{name}"
            );
        }
    }

    #[test]
    fn non_utf8_entry_name_is_refused() {
        let mut bytes = BUNDLE_MAGIC.to_vec();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&[0xff, 0xfe]);
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&[0u8; TRAILER_LEN]);
        assert!(matches!(unpack_err(&bytes), BundleError::InvalidUtf8(_)));
    }

    #[test]
    fn missing_required_entries_are_refused() {
        let v = view();
        let manifest = ent(MANIFEST_ENTRY, &v.entries[MANIFEST_ENTRY]);
        assert_eq!(
            unpack_err(&archive_of(&[ent(NOTEBOOK_ENTRY, NOTEBOOK)])),
            BundleError::MissingRequiredEntry(MANIFEST_ENTRY)
        );
        assert_eq!(
            unpack_err(&archive_of(&[manifest])),
            BundleError::MissingRequiredEntry(NOTEBOOK_ENTRY)
        );
    }

    #[test]
    fn extra_and_missing_entries_are_manifest_mismatches() {
        let mut extra = entries_of(&view());
        extra.insert(2, ent("blobs/extra", b"x"));
        assert_eq!(
            unpack_err(&archive_of(&extra)),
            BundleError::ManifestMismatch {
                expected: "no entry blobs/extra".into(),
                actual: "present".into(),
            }
        );
        let mut missing = entries_of(&view());
        missing.retain(|e| e.name.as_str() != "blobs/beta");
        assert_eq!(
            unpack_err(&archive_of(&missing)),
            BundleError::ManifestMismatch {
                expected: "entry blobs/beta".into(),
                actual: "absent".into(),
            }
        );
    }

    #[test]
    fn forged_record_head_is_a_manifest_mismatch() {
        let mut m = view().manifest;
        m.record_head = Some(sha256_hex(b"forged"));
        let list = with_manifest(entries_of(&view()), &m.canonical_bytes().expect("canon"));
        assert!(matches!(
            unpack_err(&archive_of(&list)),
            BundleError::ManifestMismatch { .. }
        ));
    }

    #[test]
    fn non_canonical_manifest_is_refused_even_with_a_valid_trailer() {
        let mut text = view().manifest.canonical_bytes().expect("canon");
        text.insert(1, b' ');
        let list = with_manifest(entries_of(&view()), &text);
        assert!(matches!(
            unpack_err(&archive_of(&list)),
            BundleError::InvalidManifest(_)
        ));
    }

    #[test]
    fn unparseable_manifest_is_refused() {
        let list = with_manifest(entries_of(&view()), b"{");
        assert!(matches!(
            unpack_err(&archive_of(&list)),
            BundleError::InvalidManifest(_)
        ));
    }

    #[test]
    fn pack_refuses_invalid_blob_ids_and_empty_notebook_name() {
        for id in ["../escape", "/abs", "", "a\u{7f}b", "x/../y"] {
            let blobs = BTreeMap::from([(id.to_string(), b"x".to_vec())]);
            assert_eq!(
                pack_bundle("cohort", NOTEBOOK, &record(), &blobs),
                Err(BundleError::InvalidEntryName(id.to_string())),
                "{id:?}"
            );
        }
        assert!(matches!(
            pack_bundle("", NOTEBOOK, &record(), &blobs()),
            Err(BundleError::InvalidManifest(_))
        ));
    }

    #[test]
    fn pack_refuses_a_record_that_does_not_verify() {
        assert!(matches!(
            pack_bundle("cohort", NOTEBOOK, b"not json\n", &blobs()),
            Err(BundleError::InvalidManifest(_))
        ));
    }

    #[test]
    fn view_summary_is_deterministic_and_lists_every_entry() {
        let summary = render_view_summary(&view());
        assert_eq!(summary, render_view_summary(&view()));
        assert!(summary.starts_with("notebook: cohort\nformat_version: 1\nrecord_head: "));
        assert!(summary.contains("\nentries: 4\n"));
        let alpha = format!(
            "blobs/alpha {} sha256:{}\n",
            b"alpha-payload".len(),
            sha256_hex(b"alpha-payload")
        );
        assert!(summary.contains(&alpha));
        let lines: Vec<&str> = summary.lines().skip(4).collect();
        let names: Vec<&str> = lines.iter().filter_map(|l| l.split(' ').next()).collect();
        assert_eq!(
            names,
            ["blobs/alpha", "blobs/beta", "notebook.yaml", "record.jsonl"]
        );
    }
}
