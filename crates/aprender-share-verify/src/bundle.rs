use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use tar::Archive;

use crate::badge::{
    check_svg_active_markup, compact_lowercase_entities, extract_tag_name,
    has_inline_event_or_srcdoc, next_tag_attribute, AttrValue,
};
use crate::manifest::{has_ext, is_safe_rel_path, sha256_hex, BundleLayout, VerifyManifest};

const MAX_ARCHIVE_COMPRESSED_BYTES: u64 = 256 * 1024 * 1024;
const MAX_BUNDLE_UNCOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;
const MAX_TAR_ENTRIES: usize = 4096;

/// Verified inspection summary for a `.wasm` binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmInspection {
    pub section_count: usize,
    pub import_count: usize,
}

/// Verified inspection summary for an `.apr` model container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AprInspection {
    pub format_label: &'static str,
    pub payload_len: usize,
}

/// Loaded asset bytes (from disk or in-memory `bundle.tar.gz`) plus extra dir-level policy findings.
#[derive(Debug, Clone)]
pub struct BundleAssets {
    pub files: BTreeMap<String, Vec<u8>>,
    pub measured_gzip_bytes: u64,
    pub extra_paths: BTreeSet<String>,
}

/// Compute standard gzip-compressed size of `bytes`.
#[must_use]
pub fn gzip_compressed_len(bytes: &[u8]) -> u64 {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    let _ = enc.write_all(bytes);
    enc.finish().unwrap_or_default().len() as u64
}

fn read_u32_leb(bytes: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        let Some(&byte) = bytes.get(*pos) else {
            return Err("unexpected EOF reading WASM LEB128".to_string());
        };
        *pos += 1;
        let low = u32::from(byte & 0x7f);
        result |= low << shift;
        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err("WASM LEB128 exceeded 5 bytes".to_string())
}

fn read_wasm_name<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a str, String> {
    let len = read_u32_leb(bytes, pos)? as usize;
    let end = match pos.checked_add(len) {
        Some(e) if e <= bytes.len() => e,
        _ => return Err("WASM import name exceeds section bounds".to_string()),
    };
    let s = std::str::from_utf8(&bytes[*pos..end])
        .map_err(|_| "WASM import name is not valid UTF-8".to_string())?;
    *pos = end;
    Ok(s)
}

fn skip_wasm_limits(bytes: &[u8], pos: &mut usize) -> Result<(), String> {
    let Some(&flags) = bytes.get(*pos) else {
        return Err("unexpected EOF in WASM limits".to_string());
    };
    *pos += 1;
    let _initial = read_u32_leb(bytes, pos)?;
    if flags & 0x01 != 0 {
        let _max = read_u32_leb(bytes, pos)?;
    }
    Ok(())
}

fn skip_import_desc(bytes: &[u8], pos: &mut usize) -> Result<(), String> {
    let Some(&kind) = bytes.get(*pos) else {
        return Err("unexpected EOF reading WASM import descriptor".to_string());
    };
    *pos += 1;
    match kind {
        0 => {
            let _type_idx = read_u32_leb(bytes, pos)?;
            Ok(())
        }
        1 => {
            if *pos >= bytes.len() {
                return Err("unexpected EOF in WASM table import".to_string());
            }
            *pos += 1;
            skip_wasm_limits(bytes, pos)
        }
        2 => skip_wasm_limits(bytes, pos),
        3 => {
            if pos.checked_add(2).is_none_or(|e| e > bytes.len()) {
                return Err("unexpected EOF in WASM global import".to_string());
            }
            *pos += 2;
            Ok(())
        }
        4 => {
            if *pos >= bytes.len() {
                return Err("unexpected EOF in WASM tag import".to_string());
            }
            *pos += 1;
            let _type_idx = read_u32_leb(bytes, pos)?;
            Ok(())
        }
        other => Err(format!("unsupported WASM import descriptor kind {other}")),
    }
}

fn is_forbidden_panic_import(module: &str, field: &str) -> bool {
    let m = module.to_ascii_lowercase();
    let f = field.to_ascii_lowercase();
    f.contains("panic")
        || f.contains("rust_begin_unwind")
        || f.contains("begin_unwind")
        || f.contains("proc_exit")
        || f.contains("assert_fail")
        || f == "abort"
        || m == "abort"
        || m.contains("panic")
}

fn scan_wasm_import_section(sec: &[u8], no_panic: bool) -> Result<usize, String> {
    let mut sp = 0usize;
    let count = read_u32_leb(sec, &mut sp)? as usize;
    for _ in 0..count {
        let module = read_wasm_name(sec, &mut sp)?;
        let field = read_wasm_name(sec, &mut sp)?;
        skip_import_desc(sec, &mut sp)?;
        if no_panic && is_forbidden_panic_import(module, field) {
            return Err(format!(
                "WASM module violates no_panic via import `{module}.{field}`"
            ));
        }
    }
    Ok(count)
}

/// Validate WASM magic/version, section framing, and `no_panic` import constraints.
///
/// # Errors
///
/// Returns `Err` if magic/version is wrong, sections are truncated/malformed, or
/// forbidden panic/abort/`proc_exit` imports appear when `no_panic == true`.
pub fn check_wasm_bytes(bytes: &[u8], no_panic: bool) -> Result<WasmInspection, String> {
    const WASM_HEADER: &[u8; 8] = b"\0asm\x01\0\0\0";
    if bytes.len() < 8 || &bytes[..8] != WASM_HEADER {
        return Err("invalid WASM header (expected \\0asm v1)".to_string());
    }

    let mut pos = 8usize;
    let mut section_count = 0usize;
    let mut import_count = 0usize;

    while pos < bytes.len() {
        let section_id = bytes[pos];
        pos += 1;
        if section_id > 12 {
            return Err(format!("invalid WASM section id {section_id}"));
        }
        let section_len = read_u32_leb(bytes, &mut pos)? as usize;
        let Some(end) = pos.checked_add(section_len).filter(|&e| e <= bytes.len()) else {
            return Err(format!("WASM section {section_id} overflows module bounds"));
        };
        if section_id == 2 {
            import_count += scan_wasm_import_section(&bytes[pos..end], no_panic)?;
        }
        pos = end;
        section_count += 1;
    }

    Ok(WasmInspection {
        section_count,
        import_count,
    })
}

fn check_apr_v2_len(bytes: &[u8]) -> Result<u64, String> {
    apr_format::v2::required_file_len(bytes)
        .map_err(|e| format!("invalid APR\\0 v2 tensor layout: {e}"))
}

/// Inspect `.apr` container bytes (`APR\0` v2, `APRN` v1 via `apr-format`, or 44-byte `APR1`).
///
/// # Errors
///
/// Returns `Err` on unknown magic or corrupted header/payload/digest.
pub fn check_apr_bytes(bytes: &[u8]) -> Result<AprInspection, String> {
    if bytes.len() < 4 {
        return Err(".apr artifact truncated (< 4 bytes)".to_string());
    }
    match &bytes[..4] {
        b"APR\0" => {
            let _reader = apr_format::v2::AprV2Reader::from_bytes(bytes)
                .map_err(|e| format!("invalid APR\\0 v2 container: {e}"))?;
            let required = check_apr_v2_len(bytes)?;
            if (bytes.len() as u64) < required {
                return Err(format!(
                    "APR\\0 v2 container truncated: need {required} bytes, got {}",
                    bytes.len()
                ));
            }
            Ok(AprInspection {
                format_label: "APR0",
                payload_len: bytes.len(),
            })
        }
        b"APRN" => check_aprn_v1_bytes(bytes),
        b"APR1" => check_apr1_bytes(bytes),
        _ => Err("unrecognized .apr magic bytes (expected APR\\0, APRN, or APR1)".to_string()),
    }
}

fn check_aprn_v1_bytes(bytes: &[u8]) -> Result<AprInspection, String> {
    if bytes.len() < apr_format::HEADER_SIZE + 4 {
        return Err("APRN v1 container truncated (< 36 bytes)".to_string());
    }
    if !apr_format::validate_structure(bytes) {
        return Err("invalid APRN v1 header structure".to_string());
    }
    let info =
        apr_format::inspect_bytes(bytes).map_err(|e| format!("invalid APRN v1 metadata: {e}"))?;
    let meta_size = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let needed = apr_format::HEADER_SIZE
        .saturating_add(meta_size)
        .saturating_add(info.payload_size)
        .saturating_add(4);
    if bytes.len() < needed {
        return Err(format!(
            "APRN v1 container truncated: need {needed} bytes, got {}",
            bytes.len()
        ));
    }
    let crc_off = bytes.len() - 4;
    let stored = u32::from_le_bytes([
        bytes[crc_off],
        bytes[crc_off + 1],
        bytes[crc_off + 2],
        bytes[crc_off + 3],
    ]);
    let actual = apr_format::crc32(&bytes[..crc_off]);
    if stored != actual {
        return Err(format!(
            "APRN v1 checksum mismatch: stored {stored:#010x}, computed {actual:#010x}"
        ));
    }
    Ok(AprInspection {
        format_label: "APRN",
        payload_len: bytes.len(),
    })
}

fn check_apr1_bytes(bytes: &[u8]) -> Result<AprInspection, String> {
    if bytes.len() < 44 {
        return Err("APR1 container truncated (< 44 bytes)".to_string());
    }
    if bytes[4] != 1 {
        return Err(format!("unsupported APR1 format version {}", bytes[4]));
    }
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if 44usize.saturating_add(payload_len) != bytes.len() {
        return Err(format!(
            "APR1 payload length mismatch: header={payload_len}, actual={}",
            bytes.len().saturating_sub(44)
        ));
    }
    let actual_digest = sha256_hex(&bytes[44..]);
    let mut expected_hex = String::with_capacity(64);
    for b in &bytes[12..44] {
        let _ = write!(expected_hex, "{b:02x}");
    }
    if actual_digest != expected_hex {
        return Err("APR1 payload SHA-256 mismatch".to_string());
    }
    Ok(AprInspection {
        format_label: "APR1",
        payload_len,
    })
}

fn normalize_tar_entry_path(raw: &str) -> Result<String, String> {
    let trimmed = raw.strip_prefix("./").unwrap_or(raw);
    if !is_safe_rel_path(trimmed) {
        return Err(format!("unsafe archive entry path `{raw}`"));
    }
    Ok(trimmed.to_string())
}

/// Verify every path component under `root` for `rel` exists without any intermediate or leaf symlink,
/// returning the resolved path and its `symlink_metadata`.
///
/// # Errors
///
/// Returns `Err` on unsafe path, missing component, or symlink along the path.
pub fn ensure_no_symlink_components(
    root: &Path,
    rel: &str,
) -> Result<(PathBuf, std::fs::Metadata), String> {
    if !rel.is_empty() && !is_safe_rel_path(rel) {
        return Err(format!("unsafe relative path `{rel}`"));
    }
    let mut cur = root.to_path_buf();
    let mut last_meta = None;
    for comp in Path::new(rel).components() {
        cur.push(comp);
        let meta = std::fs::symlink_metadata(&cur)
            .map_err(|e| format!("missing path `{}`: {e}", cur.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("symlink forbidden along bundle path `{rel}`"));
        }
        last_meta = Some(meta);
    }
    match last_meta {
        Some(m) => Ok((cur, m)),
        None => Err(format!("empty relative path `{rel}`")),
    }
}

fn is_js_ext(path: &str) -> bool {
    has_ext(path, "js") || has_ext(path, "mjs") || has_ext(path, "cjs")
}

fn is_html_ext(path: &str) -> bool {
    has_ext(path, "html") || has_ext(path, "htm") || has_ext(path, "xhtml")
}

fn collect_dir_extras(
    rel_prefix: &str,
    dir: &Path,
    assets: &BTreeMap<String, String>,
    out: &mut BTreeSet<String>,
) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("unreadable bundle directory `{}`: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| {
            format!(
                "unreadable entry in bundle directory `{}`: {e}",
                dir.display()
            )
        })?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let rel_str = if rel_prefix.is_empty() {
            name
        } else {
            format!("{rel_prefix}/{name}")
        };
        if path.is_symlink() {
            return Err(format!("symlink `{rel_str}` forbidden inside bundle"));
        }
        if path.is_dir() {
            collect_dir_extras(&rel_str, &path, assets, out)?;
        } else if (is_js_ext(&rel_str)
            || has_ext(&rel_str, "sh")
            || is_html_ext(&rel_str)
            || has_ext(&rel_str, "svg"))
            && !assets.contains_key(&rel_str)
        {
            out.insert(rel_str);
        }
    }
    Ok(())
}

fn iter_tar_entries<'a, R: Read>(
    tar: &'a mut Archive<R>,
    archive_rel: &str,
) -> Result<tar::Entries<'a, R>, String> {
    tar.entries()
        .map_err(|e| format!("corrupt tar stream in `{archive_rel}`: {e}"))
}

fn read_bounded_tar_entry<R: Read>(
    entry: &mut tar::Entry<'_, R>,
    norm: &str,
    remaining_budget: u64,
) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let n = entry
        .take(remaining_budget.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|_| format!("failed reading tar entry `{norm}`"))?;
    if n as u64 > remaining_budget {
        return Err(format!(
            "decompressed bundle archive exceeds uncompressed byte cap while reading `{norm}`"
        ));
    }
    Ok(buf)
}

struct BoundedReader<R> {
    inner: R,
    remaining: u64,
}

impl<R> BoundedReader<R> {
    const fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            remaining: limit,
        }
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 {
            let mut probe = [0u8; 1];
            if self.inner.read(&mut probe)? == 0 {
                return Ok(0);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "decompressed tar stream exceeds safety cap",
            ));
        }
        let allowed = usize::try_from(self.remaining).map_or(buf.len(), |rem| buf.len().min(rem));
        let n = self.inner.read(&mut buf[..allowed])?;
        self.remaining = self.remaining.saturating_sub(n as u64);
        Ok(n)
    }
}

fn process_tar_entry<R: Read>(
    entry: &mut tar::Entry<'_, R>,
    archive_rel: &str,
    max_uncompressed: u64,
    total_uncompressed: &mut u64,
    tar_entries: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), String> {
    let entry_type = entry.header().entry_type();
    if entry_type.is_dir() {
        if entry.size() > 0 {
            return Err(format!(
                "directory tar entry in `{archive_rel}` has non-zero size {}",
                entry.size()
            ));
        }
        return Ok(());
    }
    if !entry_type.is_file() {
        return Err(format!(
            "non-regular archive entry type `{entry_type:?}` forbidden in `{archive_rel}`"
        ));
    }
    let path_bytes = entry.path_bytes();
    let Ok(raw_str) = std::str::from_utf8(path_bytes.as_ref()) else {
        return Err("invalid archive entry path".to_string());
    };
    let norm = normalize_tar_entry_path(raw_str)?;
    let remaining = max_uncompressed.saturating_sub(*total_uncompressed);
    let buf = read_bounded_tar_entry(entry, &norm, remaining)?;
    *total_uncompressed = total_uncompressed.saturating_add(buf.len() as u64);
    if tar_entries.insert(norm.clone(), buf).is_some() {
        return Err(format!("duplicate archive entry `{norm}`"));
    }
    Ok(())
}

fn collect_tar_entries(
    archive_bytes: &[u8],
    archive_rel: &str,
    max_uncompressed: u64,
    max_entries: usize,
) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let max_stream_bytes = max_uncompressed
        .saturating_add((max_entries as u64).saturating_mul(4096))
        .saturating_add(4096);
    let gz = BoundedReader::new(GzDecoder::new(archive_bytes), max_stream_bytes);
    let mut tar = Archive::new(gz);
    let mut tar_entries = BTreeMap::new();
    let mut total_uncompressed = 0u64;
    let mut seen_entries = 0usize;
    let entries = iter_tar_entries(&mut tar, archive_rel)?;
    for entry_res in entries {
        seen_entries += 1;
        if seen_entries > max_entries {
            return Err(format!(
                "archive `{archive_rel}` exceeds entry limit ({max_entries})"
            ));
        }
        let Ok(mut entry) = entry_res else {
            return Err(format!("corrupt tar entry in `{archive_rel}`"));
        };
        process_tar_entry(
            &mut entry,
            archive_rel,
            max_uncompressed,
            &mut total_uncompressed,
            &mut tar_entries,
        )?;
    }
    Ok(tar_entries)
}

fn verify_declared_tar_assets(
    manifest: &VerifyManifest,
    archive_rel: &str,
    tar_entries: &mut BTreeMap<String, Vec<u8>>,
) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut files = BTreeMap::new();
    for (rel, expected_sha) in &manifest.assets {
        if !is_safe_rel_path(rel) {
            return Err(format!("unsafe asset path `{rel}`"));
        }
        let Some(bytes) = tar_entries.remove(rel) else {
            return Err(format!(
                "declared asset `{rel}` missing from archive `{archive_rel}`"
            ));
        };
        let actual_sha = sha256_hex(&bytes);
        if actual_sha != *expected_sha {
            return Err(format!(
                "asset SHA-256 mismatch for `{rel}`: expected {expected_sha}, got {actual_sha}"
            ));
        }
        files.insert(rel.clone(), bytes);
    }
    Ok(files)
}

fn read_archive_entries_with_limits(
    layout: &BundleLayout,
    manifest: &VerifyManifest,
    archive_rel: &str,
    max_compressed: u64,
    max_uncompressed: u64,
    max_entries: usize,
) -> Result<BundleAssets, String> {
    let (archive_path, arch_meta) = ensure_no_symlink_components(&layout.root_dir, archive_rel)?;
    if arch_meta.len() > max_compressed {
        return Err(format!(
            "archive `{archive_rel}` size {} B exceeds safety cap {max_compressed} B",
            arch_meta.len()
        ));
    }
    let archive_bytes = std::fs::read(&archive_path)
        .map_err(|e| format!("unreadable archive `{}`: {e}", archive_path.display()))?;
    let measured_gzip_bytes = archive_bytes.len() as u64;
    if let Some(ref expected_sha) = manifest.archive_sha256 {
        let actual_sha = sha256_hex(&archive_bytes);
        if actual_sha != *expected_sha {
            return Err(format!(
                "archive_sha256 mismatch for `{archive_rel}`: expected {expected_sha}, got {actual_sha}"
            ));
        }
    }

    let mut tar_entries = collect_tar_entries(
        archive_bytes.as_slice(),
        archive_rel,
        max_uncompressed,
        max_entries,
    )?;
    let files = verify_declared_tar_assets(manifest, archive_rel, &mut tar_entries)?;
    Ok(BundleAssets {
        files,
        measured_gzip_bytes,
        extra_paths: tar_entries.into_keys().collect(),
    })
}

/// Load declared bundle assets either directly from `manifest.archive` (`bundle.tar.gz`) in memory
/// or from `layout.root_dir`, verifying `SHA-256`, bounds, and symlink-free path safety.
///
/// # Errors
///
/// Returns `Err` on unreadable/missing archive or asset, traversal path, symlink, or `SHA-256` mismatch.
pub fn load_bundle_assets(
    layout: &BundleLayout,
    manifest: &VerifyManifest,
) -> Result<BundleAssets, String> {
    load_bundle_assets_with_limit(layout, manifest, MAX_BUNDLE_UNCOMPRESSED_BYTES)
}

fn load_bundle_assets_with_limit(
    layout: &BundleLayout,
    manifest: &VerifyManifest,
    max_total_bytes: u64,
) -> Result<BundleAssets, String> {
    if let Some(ref archive_rel) = manifest.archive {
        return read_archive_entries_with_limits(
            layout,
            manifest,
            archive_rel,
            MAX_ARCHIVE_COMPRESSED_BYTES,
            max_total_bytes,
            MAX_TAR_ENTRIES,
        );
    }

    let mut files = BTreeMap::new();
    let mut concat = Vec::new();
    let mut total_bytes = 0u64;
    for (rel, expected_sha) in &manifest.assets {
        let (full, meta) = ensure_no_symlink_components(&layout.root_dir, rel)?;
        if !meta.is_file() {
            return Err(format!("asset `{rel}` must be a regular non-symlink file"));
        }
        total_bytes = total_bytes.saturating_add(meta.len());
        if total_bytes > max_total_bytes {
            return Err(format!(
                "disk bundle total bytes ({total_bytes}) exceeds safety cap ({max_total_bytes})"
            ));
        }
        let Ok(bytes) = std::fs::read(&full) else {
            return Err(format!("cannot read asset `{rel}`"));
        };
        let actual_sha = sha256_hex(&bytes);
        if actual_sha != *expected_sha {
            return Err(format!(
                "asset SHA-256 mismatch for `{rel}`: expected {expected_sha}, got {actual_sha}"
            ));
        }
        concat.extend_from_slice(&bytes);
        files.insert(rel.clone(), bytes);
    }

    let mut extra_paths = BTreeSet::new();
    if !layout.is_flat {
        collect_dir_extras("", &layout.root_dir, &manifest.assets, &mut extra_paths)?;
    }
    let measured_gzip_bytes = gzip_compressed_len(&concat);
    Ok(BundleAssets {
        files,
        measured_gzip_bytes,
        extra_paths,
    })
}

/// Check allowed deterministic `wasm-bindgen` / `*_boot.js` JavaScript filenames.
#[must_use]
pub fn is_allowed_wasm_js_name(rel_path: &str) -> bool {
    let base = rel_path.rsplit('/').next().unwrap_or(rel_path);
    base.ends_with("_web.js") || base.ends_with("_web_bg.js") || base.ends_with("_boot.js")
}

fn parse_script_open_tag_src(open_tag: &str) -> Result<Option<String>, String> {
    let bytes = open_tag.as_bytes();
    let mut i = "<script".len();
    let mut found_src: Option<String> = None;
    while let Some((attr, val)) = next_tag_attribute(open_tag, bytes, &mut i) {
        if !attr.eq_ignore_ascii_case("src") {
            continue;
        }
        let v = match val {
            AttrValue::Quoted(s) => s,
            AttrValue::UnclosedQuote => {
                return Err("unclosed quote in `<script>` attribute".to_string())
            }
            AttrValue::Unquoted | AttrValue::Bool => {
                return Err("`<script>` `src` attribute must be quoted".to_string());
            }
        };
        if found_src.is_some() {
            return Err("duplicate `src` attribute on `<script>`".to_string());
        }
        found_src = Some(v.to_string());
    }
    Ok(found_src)
}

fn verify_one_script_element(
    path: &str,
    html: &str,
    lower: &str,
    tag_start: usize,
    declared_assets: &BTreeMap<String, String>,
) -> Result<usize, String> {
    let Some(gt_offset) = lower[tag_start..].find('>') else {
        return Err(format!("HTML `{path}` has unclosed `<script` tag"));
    };
    let tag_close = tag_start + gt_offset;
    let Some(close_offset) = lower[tag_close + 1..].find("</script>") else {
        return Err(format!("HTML `{path}` has unclosed `<script>` element"));
    };
    if !html[tag_close + 1..tag_close + 1 + close_offset]
        .trim()
        .is_empty()
    {
        return Err(format!(
            "HTML `{path}` contains forbidden inline `<script>`"
        ));
    }
    let Some(src_val) = parse_script_open_tag_src(&html[tag_start..tag_close])? else {
        return Err(format!(
            "HTML `{path}` `<script>` tag missing relative declared `src` attribute"
        ));
    };
    let clean_src = src_val.strip_prefix("./").unwrap_or(&src_val);
    if !has_ext(clean_src, "js") || !declared_assets.contains_key(clean_src) {
        return Err(format!(
            "HTML `{path}` `<script src=\"{src_val}\">` must target a declared `.js` asset"
        ));
    }
    Ok(tag_close + 1 + close_offset + "</script>".len())
}

fn check_namespaced_script_tags(path: &str, html: &str) -> Result<(), String> {
    let html_bytes = html.as_bytes();
    for (idx, _) in html.match_indices('<') {
        let Some(raw) = extract_tag_name(html_bytes, idx + 1) else {
            continue;
        };
        if raw.contains(':') && raw.rsplit(':').next() == Some("script") {
            return Err(format!(
                "HTML `{path}` contains forbidden namespaced script element `<{raw}>`"
            ));
        }
    }
    Ok(())
}

/// Enforce Zero-JS HTML rules (forbidding inline `<script>`, external script origins, event handlers, and `javascript:` URIs).
///
/// # Errors
///
/// Returns `Err` if inline `<script>`, unclosed `<script>`, external `<script src>`, event attributes,
/// `srcdoc`, or active URI schemes appear.
pub fn check_html_zero_js(
    path: &str,
    html: &str,
    declared_assets: &BTreeMap<String, String>,
) -> Result<(), String> {
    if has_inline_event_or_srcdoc(html) {
        return Err(format!(
            "HTML `{path}` contains forbidden inline event handler or `srcdoc`"
        ));
    }
    let compacted = compact_lowercase_entities(html);
    for bad_scheme in ["javascript:", "vbscript:", "data:text/javascript"] {
        if compacted.contains(bad_scheme) {
            return Err(format!(
                "HTML `{path}` contains forbidden `{bad_scheme}` URI"
            ));
        }
    }
    check_namespaced_script_tags(path, html)?;

    let lower = html.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel_start) = lower[search_from..].find("<script") {
        let tag_start = search_from + rel_start;
        let next_b = lower.as_bytes().get(tag_start + 7).copied();
        if next_b.is_none_or(|b| b == b'>' || b == b'/' || b.is_ascii_whitespace()) {
            search_from =
                verify_one_script_element(path, html, &lower, tag_start, declared_assets)?;
        } else {
            search_from = tag_start + 7;
        }
    }
    Ok(())
}

fn scan_ident_end(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
    {
        i += 1;
    }
    i
}

fn skip_block_comment(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && !bytes[i..].starts_with(b"*/") {
        i += 1;
    }
    (i + 2).min(bytes.len())
}

fn skip_line_comment(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    i
}

fn skip_js_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes[i..].starts_with(b"/*") {
            i = skip_block_comment(bytes, i + 2);
        } else if bytes[i..].starts_with(b"//") {
            i = skip_line_comment(bytes, i + 2);
        } else {
            return i;
        }
    }
}

fn classify_forbidden_js_ident(tok: &str, bytes: &[u8], end: usize) -> Option<&'static str> {
    if tok.eq_ignore_ascii_case("eval") {
        return Some("eval");
    }
    if tok == "Function" {
        return Some("Function");
    }
    if tok == "import" && bytes.get(skip_js_ws_and_comments(bytes, end)) == Some(&b'(') {
        return Some("import(");
    }
    None
}

fn contains_forbidden_js_construct(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    for bad in ["http://", "https://", "\"//", "'//", "`//", "import("] {
        if lower.contains(bad) {
            return Some(bad);
        }
    }
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let end = scan_ident_end(bytes, i);
        if end == i {
            i += 1;
            continue;
        }
        if let Some(bad) = classify_forbidden_js_ident(&text[i..end], bytes, end) {
            return Some(bad);
        }
        i = end;
    }
    None
}

fn check_extra_bundle_paths(extra_paths: &BTreeSet<String>) -> Result<(), String> {
    for extra in extra_paths {
        if has_ext(extra, "sh") {
            return Err(format!("forbidden shell script `{extra}` in bundle"));
        }
        if is_js_ext(extra) || is_html_ext(extra) || has_ext(extra, "svg") {
            return Err(format!(
                "undeclared script/HTML file `{extra}` not listed in VERIFY.toml assets"
            ));
        }
    }
    Ok(())
}

fn check_declared_script_asset(
    path: &str,
    bytes: &[u8],
    declared_assets: &BTreeMap<String, String>,
) -> Result<(), String> {
    if has_ext(path, "sh") {
        return Err(format!(
            "forbidden shell script `{path}` declared in bundle"
        ));
    }
    if is_js_ext(path) {
        if !is_allowed_wasm_js_name(path) {
            return Err(format!(
                "JavaScript `{path}` must follow deterministic `*_web.js` / `*_web_bg.js` / `*_boot.js` naming"
            ));
        }
        let text = std::str::from_utf8(bytes)
            .map_err(|_| format!("JavaScript `{path}` is not valid UTF-8"))?;
        if let Some(banned) = contains_forbidden_js_construct(text) {
            return Err(format!("JavaScript `{path}` contains forbidden `{banned}`"));
        }
    } else if is_html_ext(path) {
        let text =
            std::str::from_utf8(bytes).map_err(|_| format!("HTML `{path}` is not valid UTF-8"))?;
        check_html_zero_js(path, text, declared_assets)?;
    } else if has_ext(path, "svg") {
        let text =
            std::str::from_utf8(bytes).map_err(|_| format!("SVG `{path}` is not valid UTF-8"))?;
        check_svg_active_markup(text).map_err(|e| format!("SVG `{path}`: {e}"))?;
    }
    Ok(())
}

/// Enforce strict Zero-JS and no-`.sh` rules across all declared assets and directory/archive extras.
///
/// # Errors
///
/// Returns `Err` on any `.sh` script, undeclared `.js`/`.html`, forbidden `.js` pattern, or active HTML `<script>`.
pub fn check_zero_js_and_scripts(
    manifest: &VerifyManifest,
    assets: &BundleAssets,
) -> Result<(), String> {
    if !manifest.zero_js {
        return Err("VERIFY.toml sets `zero_js = false` (forbidden)".to_string());
    }
    if !manifest.no_panic {
        return Err("VERIFY.toml sets `no_panic = false` (forbidden)".to_string());
    }
    check_extra_bundle_paths(&assets.extra_paths)?;
    for (path, bytes) in &assets.files {
        check_declared_script_asset(path, bytes, &manifest.assets)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::BundleKind;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use sha2::Digest as _;
    use tar::Builder;

    fn append_descriptor(sec: &mut Vec<u8>, kind: u8) {
        sec.push(kind);
        match kind {
            0 => sec.push(0),
            1 => sec.extend_from_slice(&[0x70, 1, 1, 2]),
            2 => sec.extend_from_slice(&[0, 1]),
            3 => sec.extend_from_slice(&[0x7f, 0]),
            _ => sec.extend_from_slice(&[0, 0]),
        }
    }

    fn minimal_wasm(imports: &[(&str, &str, u8)]) -> Vec<u8> {
        let mut out = b"\0asm\x01\0\0\0".to_vec();
        if !imports.is_empty() {
            let mut sec = vec![u8::try_from(imports.len()).expect("len")];
            for (m, f, kind) in imports {
                sec.push(u8::try_from(m.len()).expect("mlen"));
                sec.extend_from_slice(m.as_bytes());
                sec.push(u8::try_from(f.len()).expect("flen"));
                sec.extend_from_slice(f.as_bytes());
                append_descriptor(&mut sec, *kind);
            }
            out.push(2);
            out.push(u8::try_from(sec.len()).expect("slen"));
            out.extend_from_slice(&sec);
        }
        out
    }

    fn make_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let enc = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(enc);
        for (name, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(&mut header, *name, *data)
                .expect("append");
        }
        builder
            .into_inner()
            .expect("finish tar")
            .finish()
            .expect("finish gz")
    }

    fn sample_manifest(
        assets: BTreeMap<String, String>,
        archive: Option<String>,
    ) -> VerifyManifest {
        VerifyManifest {
            slug: "s".to_string(),
            kind: BundleKind::Wasm,
            version: "1".to_string(),
            rev: "a".repeat(40),
            archive,
            archive_sha256: None,
            assets,
            max_gzip_bytes: 100,
            replay_seed: 1,
            replay_hash: "b".repeat(64),
            zero_js: true,
            no_panic: true,
            title: "t".to_string(),
            summary: "s".to_string(),
            canonical_url: "https://example.org".to_string(),
            og_image: "https://example.org/og.png".to_string(),
        }
    }

    #[test]
    fn wasm_checker_accepts_wasm_bindgen_throw_and_rejects_panic_or_corrupt() {
        let bare = minimal_wasm(&[]);
        assert_eq!(
            check_wasm_bytes(&bare, true)
                .expect("bare wasm")
                .import_count,
            0
        );
        let ok = minimal_wasm(&[
            ("./demo_web_bg.js", "__wbg___wbindgen_throw_1234", 0),
            ("env", "tbl", 1),
            ("env", "mem", 2),
            ("env", "g", 3),
            ("env", "t", 4),
        ]);
        let insp = check_wasm_bytes(&ok, true).expect("wasm-bindgen throw permitted");
        assert_eq!(insp.section_count, 1);
        assert_eq!(insp.import_count, 5);

        let panic_wasm = minimal_wasm(&[("env", "rust_begin_unwind", 0)]);
        assert!(check_wasm_bytes(&panic_wasm, true).is_err());
        assert!(check_wasm_bytes(&panic_wasm, false).is_ok());

        for bad in [
            b"bad".as_slice(),
            b"\0asm\x01\0\0\0\x63\x00",
            b"\0asm\x01\0\0\0\x01\x05\x00",
            b"\0asm\x01\0\0\0\x02",
            b"\0asm\x01\0\0\0\x01\x80\x80\x80\x80\x80\x01",
            b"\0asm\x01\0\0\0\x01\x80\x80\x80\x80\x80\x00",
            &minimal_wasm(&[("env", "x", 9)]),
            b"\0asm\x01\0\0\0\x02\x06\x01\x01\x61\x01\xff\x00",
            b"\0asm\x01\0\0\0\x02\x06\x01\x01\x61\x01\x62\x01",
            b"\0asm\x01\0\0\0\x02\x07\x01\x01\x61\x01\x62\x01\x70",
            b"\0asm\x01\0\0\0\x02\x06\x01\x01\x61\x01\x62\x03",
            b"\0asm\x01\0\0\0\x02\x06\x01\x01\x61\x01\x62\x04",
            b"\0asm\x01\0\0\0\x02\x05\x01\x01\xff\x01\x62",
            b"\0asm\x01\0\0\0\x02\x06\x01\x01\x61\x01\x62\x02",
        ] {
            assert!(check_wasm_bytes(bad, true).is_err());
        }
    }

    #[test]
    fn apr_checker_handles_apr0_aprn_and_apr1_containers() {
        assert!(check_apr_bytes(b"xx").is_err());
        assert!(check_apr_bytes(b"GGUF").is_err());

        let dir = tempfile::tempdir().expect("tmp");
        let v1_path = dir.path().join("v1.apr");
        apr_format::save(
            &vec![1.0_f32, 2.0],
            apr_format::ModelType::LinearRegression,
            &v1_path,
            apr_format::SaveOptions::default(),
        )
        .expect("save v1");
        let v1_bytes = std::fs::read(&v1_path).expect("read v1");
        assert_eq!(
            check_apr_bytes(&v1_bytes).expect("aprn").format_label,
            "APRN"
        );

        let mut bad_aprn = v1_bytes.clone();
        bad_aprn[4] = 99;
        assert!(check_apr_bytes(&bad_aprn).is_err());

        let mut bad_aprn_meta = v1_bytes;
        bad_aprn_meta[8..12].copy_from_slice(&[0xff, 0xff, 0xff, 0x7f]);
        assert!(check_apr_bytes(&bad_aprn_meta).is_err());

        let payload = b"weights";
        let mut apr1 = Vec::new();
        apr1.extend_from_slice(b"APR1");
        apr1.push(1);
        apr1.extend_from_slice(&[0, 0, 0]);
        apr1.extend_from_slice(&u32::try_from(payload.len()).expect("len").to_le_bytes());
        apr1.extend_from_slice(&sha2::Sha256::digest(payload));
        apr1.extend_from_slice(payload);
        assert_eq!(check_apr_bytes(&apr1).expect("apr1").format_label, "APR1");

        assert!(check_apr_bytes(b"APR1\x01").is_err());
        let mut bad_ver = apr1.clone();
        bad_ver[4] = 2;
        assert!(check_apr_bytes(&bad_ver).is_err());
        let mut bad_len = apr1.clone();
        bad_len[8] = 99;
        assert!(check_apr_bytes(&bad_len).is_err());
        let mut bad_hash = apr1;
        bad_hash[45] ^= 1;
        assert!(check_apr_bytes(&bad_hash).is_err());

        assert!(check_apr_bytes(b"APR\0corrupt").is_err());
        let mut w = apr_format::v2::AprV2Writer::new(apr_format::v2::AprV2Metadata::default());
        w.add_f32_tensor("w", vec![2], &[1.0, 2.0]);
        let v2 = w.write().expect("v2 write");
        assert_eq!(check_apr_bytes(&v2).expect("apr0").format_label, "APR0");
    }

    #[test]
    fn archive_and_disk_asset_loaders_reject_traversal_duplicates_symlinks_and_mismatch() {
        assert!(normalize_tar_entry_path("./dist/ok.wasm").is_ok());
        assert!(normalize_tar_entry_path("../escape.wasm").is_err());

        let tmp = tempfile::tempdir().expect("tmp");
        let layout = BundleLayout {
            root_dir: tmp.path().to_path_buf(),
            manifest_path: tmp.path().join("VERIFY.toml"),
            contract_path: tmp.path().join("contract.yaml"),
            shapes_path: tmp.path().join("shapes.yaml"),
            ontology_path: None,
            is_flat: false,
        };

        let mut m = sample_manifest(
            BTreeMap::from([("a.wasm".to_string(), sha256_hex(b"hi"))]),
            Some("../bad.tar.gz".to_string()),
        );
        assert!(load_bundle_assets(&layout, &m).is_err());
        m.archive = Some("missing.tar.gz".to_string());
        assert!(load_bundle_assets(&layout, &m).is_err());

        let gz = make_tar_gz(&[("a.wasm", b"hi")]);
        let gz_sha = sha256_hex(&gz);
        std::fs::write(tmp.path().join("bundle.tar.gz"), gz).expect("write gz");
        m.archive = Some("bundle.tar.gz".to_string());
        m.archive_sha256 = Some("0".repeat(64));
        assert!(load_bundle_assets(&layout, &m).is_err());
        m.archive_sha256 = Some(gz_sha);
        assert!(load_bundle_assets(&layout, &m).is_ok());

        m.assets = BTreeMap::from([("../bad".to_string(), "0".repeat(64))]);
        assert!(load_bundle_assets(&layout, &m).is_err());
        m.assets = BTreeMap::from([("absent.wasm".to_string(), "0".repeat(64))]);
        assert!(load_bundle_assets(&layout, &m).is_err());
        m.assets = BTreeMap::from([("a.wasm".to_string(), "0".repeat(64))]);
        assert!(load_bundle_assets(&layout, &m).is_err());

        let dup_gz = make_tar_gz(&[("a.wasm", b"1"), ("a.wasm", b"2")]);
        std::fs::write(tmp.path().join("bundle.tar.gz"), dup_gz).expect("dup");
        m.archive_sha256 = None;
        m.assets = BTreeMap::from([("a.wasm".to_string(), sha256_hex(b"1"))]);
        assert!(load_bundle_assets(&layout, &m).is_err());

        let enc = GzEncoder::new(Vec::new(), Compression::default());
        let mut bldr = Builder::new(enc);
        let mut dir_hdr = tar::Header::new_gnu();
        dir_hdr.set_entry_type(tar::EntryType::Directory);
        dir_hdr.set_size(0);
        dir_hdr.set_mode(0o755);
        dir_hdr.set_cksum();
        bldr.append_data(&mut dir_hdr, "sub/", &[][..])
            .expect("dir");
        let mut sym_hdr = tar::Header::new_gnu();
        sym_hdr.set_entry_type(tar::EntryType::Symlink);
        sym_hdr.set_size(0);
        sym_hdr.set_mode(0o777);
        sym_hdr.set_link_name("target").expect("link");
        sym_hdr.set_cksum();
        bldr.append_data(&mut sym_hdr, "sub/sym", &[][..])
            .expect("sym");
        let sym_gz = bldr.into_inner().expect("in").finish().expect("fin");
        std::fs::write(tmp.path().join("bundle.tar.gz"), sym_gz).expect("sym gz");
        assert!(load_bundle_assets(&layout, &m).is_err());

        std::fs::write(tmp.path().join("bundle.tar.gz"), b"not-gzip").expect("bad gz");
        assert!(load_bundle_assets(&layout, &m).is_err());

        m.archive = None;
        assert!(load_bundle_assets(&layout, &m).is_err());
        std::fs::create_dir_all(tmp.path().join("sub")).expect("mkdir");
        std::fs::write(tmp.path().join("sub/run.sh"), "echo x").expect("sh");
        std::fs::write(tmp.path().join("a.wasm"), b"2").expect("a.wasm mismatch");
        assert!(load_bundle_assets(&layout, &m).is_err());
        std::fs::write(tmp.path().join("a.wasm"), b"1").expect("a.wasm");
        let disk_ok = load_bundle_assets(&layout, &m).expect("disk ok");
        assert!(disk_ok.extra_paths.contains("sub/run.sh"));

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(tmp.path().join("a.wasm"), tmp.path().join("link.wasm"))
                .expect("symlink");
            m.assets = BTreeMap::from([("link.wasm".to_string(), sha256_hex(b"1"))]);
            assert!(load_bundle_assets(&layout, &m).is_err());
        }
    }

    #[test]
    fn html_and_zero_js_enforce_all_script_shell_and_utf8_rules() {
        let assets_map = BTreeMap::from([("sim_boot.js".to_string(), "0".repeat(64))]);
        assert!(check_html_zero_js(
            "index.html",
            "<html><script type=\"module\" src=\"./sim_boot.js\"></script></html>",
            &assets_map
        )
        .is_ok());
        for bad_html in [
            "<script>/* wasm */</script>",
            "<a href='javascript:x()'></a>",
            "<script src=sim.js></script>",
            "<script src=\"other.js\"></script>",
            "<script",
            "<script src=\"sim_boot.js\">",
            "<script></script>",
        ] {
            assert!(check_html_zero_js("index.html", bad_html, &assets_map).is_err());
        }

        let mut m = sample_manifest(assets_map, None);
        m.zero_js = false;
        let empty_assets = BundleAssets {
            files: BTreeMap::new(),
            measured_gzip_bytes: 10,
            extra_paths: BTreeSet::new(),
        };
        assert!(check_zero_js_and_scripts(&m, &empty_assets).is_err());
        m.zero_js = true;
        m.no_panic = false;
        assert!(check_zero_js_and_scripts(&m, &empty_assets).is_err());
        m.no_panic = true;

        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::new(),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::from(["run.sh".to_string()]),
            }
        )
        .is_err());
        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::new(),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::from(["stray.js".to_string()]),
            }
        )
        .is_err());
        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::from([("build.sh".to_string(), b"ls".to_vec())]),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::new(),
            }
        )
        .is_err());
    }

    #[test]
    fn zero_js_rejects_bad_js_patterns_non_utf8_and_accepts_boot_js() {
        let assets_map = BTreeMap::from([("sim_boot.js".to_string(), "0".repeat(64))]);
        let m = sample_manifest(assets_map, None);
        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::from([("custom.js".to_string(), b"let x=1;".to_vec())]),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::new(),
            }
        )
        .is_err());
        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::from([("sim_boot.js".to_string(), b"eval('1')".to_vec())]),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::new(),
            }
        )
        .is_err());
        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::from([("sim_boot.js".to_string(), vec![0xff])]),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::new(),
            }
        )
        .is_err());
        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::from([("index.html".to_string(), vec![0xff])]),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::new(),
            }
        )
        .is_err());
        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::new(),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::from(["extra.html".to_string()]),
            }
        )
        .is_err());
        assert!(check_zero_js_and_scripts(
            &m,
            &BundleAssets {
                files: BTreeMap::from([(
                    "sim_boot.js".to_string(),
                    b"export function init() {}".to_vec()
                )]),
                measured_gzip_bytes: 1,
                extra_paths: BTreeSet::from(["README.md".to_string()]),
            }
        )
        .is_ok());
    }

    fn ustar_header_block(name_bytes: &[u8], size: usize) -> [u8; 512] {
        let mut hdr = [0u8; 512];
        let nlen = name_bytes.len().min(100);
        hdr[..nlen].copy_from_slice(&name_bytes[..nlen]);
        hdr[100..108].copy_from_slice(b"0000644\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let sz = format!("{size:011o}\0");
        hdr[124..136].copy_from_slice(sz.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].copy_from_slice(b"        ");
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let sum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        let chk = format!("{sum:06o}\0 ");
        hdr[148..156].copy_from_slice(chk.as_bytes());
        hdr
    }

    #[test]
    fn wasm_and_tar_edge_errors_and_nested_dir_extras() {
        // WASM import name exceeds section bounds + EOF before import descriptor kind
        assert!(check_wasm_bytes(
            &[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 2, 4, 1, 99, b'a', 0],
            true
        )
        .is_err());
        assert!(check_wasm_bytes(
            &[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 2, 5, 1, 1, b'e', 1, b'f'],
            true
        )
        .is_err());

        let tmp = tempfile::tempdir().expect("tmp");
        let layout = BundleLayout {
            root_dir: tmp.path().to_path_buf(),
            manifest_path: tmp.path().join("VERIFY.toml"),
            contract_path: tmp.path().join("contract.yaml"),
            shapes_path: tmp.path().join("shapes.yaml"),
            ontology_path: None,
            is_flat: false,
        };

        // Nested subdir extra JS triggers recursive collect_dir_extras
        std::fs::create_dir_all(tmp.path().join("sub")).expect("mkdir");
        std::fs::write(tmp.path().join("ok.txt"), b"hi").expect("w");
        std::fs::write(tmp.path().join("sub/stray.js"), b"var x=1;").expect("js");
        let dir_m = sample_manifest(
            BTreeMap::from([("ok.txt".to_string(), sha256_hex(b"hi"))]),
            None,
        );
        let dir_assets = load_bundle_assets(&layout, &dir_m).expect("dir assets");
        assert!(dir_assets.extra_paths.contains("sub/stray.js"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let locked = tmp.path().join("locked.txt");
            std::fs::write(&locked, b"secret").expect("w");
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000))
                .expect("chmod0");
            let locked_m = sample_manifest(
                BTreeMap::from([("locked.txt".to_string(), sha256_hex(b"secret"))]),
                None,
            );
            // Mode 0o000 only denies reads to a non-root process. Probe it, so a
            // root runner (CAP_DAC_OVERRIDE) skips the denial check, not fails it.
            let file_denied = std::fs::File::open(&locked).is_err();
            let res = load_bundle_assets(&layout, &locked_m);
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o644))
                .expect("chmod644");
            if file_denied {
                assert!(res.is_err());
            } else {
                eprintln!("skip: process can read mode-0 files (root); denial check skipped");
            }

            let locked_dir = tmp.path().join("locked_sub");
            std::fs::create_dir_all(&locked_dir).expect("mkdir locked_sub");
            std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o000))
                .expect("chmod0 dir");
            let dir_denied = std::fs::read_dir(&locked_dir).is_err();
            let assets_dir_lock = load_bundle_assets(&layout, &dir_m);
            std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o755))
                .expect("chmod755 dir");
            if dir_denied {
                assert!(assets_dir_lock.is_err());
            } else {
                eprintln!("skip: process can read mode-0 dirs (root); denial check skipped");
            }
            std::fs::remove_dir(&locked_dir).expect("rm locked_dir");

            // Symlink inside directory or as intermediate parent dir is forbidden
            std::os::unix::fs::symlink(tmp.path(), tmp.path().join("sub/loop")).expect("sym");
            assert!(load_bundle_assets(&layout, &dir_m).is_err());
            std::fs::remove_file(tmp.path().join("sub/loop")).expect("rm sym");
            std::os::unix::fs::symlink(tmp.path().join("sub"), tmp.path().join("alias"))
                .expect("parent sym");
            let parent_sym_m = sample_manifest(
                BTreeMap::from([("alias/stray.js".to_string(), sha256_hex(b"var x=1;"))]),
                None,
            );
            assert!(load_bundle_assets(&layout, &parent_sym_m).is_err());
        }

        // Non-UTF-8 tar entry path
        let hdr_non_utf8 = ustar_header_block(&[b'b', 0xff, b'.', b'w', b'a', b's', b'm'], 0);
        let mut raw_tar = hdr_non_utf8.to_vec();
        raw_tar.extend_from_slice(&[0u8; 1024]);
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw_tar).expect("w");
        let non_utf8_gz = enc.finish().expect("fin");
        std::fs::write(tmp.path().join("badutf8.tar.gz"), non_utf8_gz).expect("w");
        let m_utf8 = sample_manifest(BTreeMap::new(), Some("badutf8.tar.gz".to_string()));
        assert!(load_bundle_assets(&layout, &m_utf8).is_err());

        // Stored-deflate archive truncated inside entry payload so header succeeds and read_to_end hits UnexpectedEof
        let hdr_trunc = ustar_header_block(b"a.txt", 4096);
        let mut enc2 = GzEncoder::new(Vec::new(), Compression::none());
        enc2.write_all(&hdr_trunc).expect("w");
        enc2.write_all(&[b'x'; 4096]).expect("w");
        let mut trunc_gz = enc2.finish().expect("fin");
        trunc_gz.truncate(700);
        std::fs::write(tmp.path().join("trunc.tar.gz"), trunc_gz).expect("w");
        let m_trunc = sample_manifest(BTreeMap::new(), Some("trunc.tar.gz".to_string()));
        assert!(load_bundle_assets(&layout, &m_trunc).is_err());
    }

    #[test]
    fn apr_v2_aprn_v1_caps_and_html_js_bypasses_fail_closed() {
        let dir = tempfile::tempdir().expect("tmp");
        let v1_path = dir.path().join("v1.apr");
        apr_format::save(
            &vec![1.0_f32, 2.0],
            apr_format::ModelType::LinearRegression,
            &v1_path,
            apr_format::SaveOptions::default(),
        )
        .expect("save v1");
        let v1_bytes = std::fs::read(&v1_path).expect("read v1");
        assert!(check_apr_bytes(b"APRN12").is_err());
        let mut bad_hdr = v1_bytes.clone();
        bad_hdr[6..8].copy_from_slice(&[0xff, 0xff]);
        assert!(check_apr_bytes(&bad_hdr).is_err());
        assert!(check_apr_bytes(&v1_bytes[..v1_bytes.len() - 1]).is_err());
        let mut bad_crc = v1_bytes;
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xff;
        assert!(check_apr_bytes(&bad_crc).is_err());

        let mut w = apr_format::v2::AprV2Writer::new(apr_format::v2::AprV2Metadata::default());
        w.add_f32_tensor("w", vec![4], &[1.0, 2.0, 3.0, 4.0]);
        let v2 = w.write().expect("v2 write");
        assert!(check_apr_v2_len(b"APR\0bad").is_err());
        let v2_req = usize::try_from(check_apr_v2_len(&v2).expect("req")).expect("usize");
        assert!(check_apr_bytes(&v2[..v2_req - 1]).is_err());

        // HTML attribute / entity / event handler / non-JS src bypass hardening
        let assets_map = BTreeMap::from([
            ("sim_boot.js".to_string(), "0".repeat(64)),
            ("sim.wasm".to_string(), "0".repeat(64)),
        ]);
        assert!(check_html_zero_js("index.html", "<scripting/>", &assets_map).is_ok());
        assert!(check_html_zero_js(
            "index.html",
            "<script async src = \"./sim_boot.js\"></script>",
            &assets_map
        )
        .is_ok());
        for evil in [
            "<script data-src=\"sim_boot.js\" src=\"https://evil.example/p.js\"></script>",
            "<script src=\"sim_boot.js\" src=\"sim_boot.js\"></script>",
            "<script src=\"sim_boot.js></script>",
            "<script src=\"sim.wasm\"></script>",
            "<script\x0c>alert(1)</script>",
            "<svg/onload=alert(1)>",
            "<img/src=x/onerror=alert(1)>",
            "<iframe srcdoc=\"<script></script>\"></iframe>",
            "<a href=\"java&#x73;cript:alert(1)\">x</a>",
            "<a href=\"java&NewLine;script&colon;alert(1)\">n</a>",
            "<a href=\"&#106&#000097;vascript:alert(1)\">y</a>",
            "<!-- a=\" --><img src=x onerror=alert(1)><!-- \" -->",
            "<!-- a=' --!><img src=x onerror=alert(1)>",
            "<!--><img src=x onerror=alert(1)>",
            "<!---><img src=x onerror=alert(1)>",
            "<!a=\"><img src=x onerror=alert(1)>",
            "</div a=\"><img src=x onerror=alert(1)>",
            "<svg xmlns:s=\"http://www.w3.org/2000/svg\"><s:script>alert(1)</s:script></svg>",
        ] {
            assert!(
                check_html_zero_js("index.html", evil, &assets_map).is_err(),
                "{evil}"
            );
        }
        assert!(
            compact_lowercase_entities("&#xD800; &#x; &#999999999999999;").contains("&#xd800;")
        );

        for js_bad in [
            "eval (\"1\")",
            "(0,eval)(\"1\")",
            "new  Function(\"x\")",
            "Function(\"alert(1)\")()",
            "const u = \"HTTP://evil\";",
            "const r = \"//evil\";",
            "import(\"./x.js\")",
            "import (\"./evil.js\")",
            "import\t(\"./evil.js\")",
            "import\n(\"./evil.js\")",
            "import/*c*/(\"./evil.js\")",
        ] {
            assert!(
                contains_forbidden_js_construct(js_bad).is_some(),
                "must reject {js_bad}"
            );
        }
        assert!(contains_forbidden_js_construct(
            "// comment\nimport init from './sim_web.js';\nexport default function() { return 1; } export function evaluate() { return 1; }"
        )
        .is_none());
    }

    #[test]
    fn must_refuse_active_svg_assets_mjs_cjs_xhtml_and_forged_dir_tar_size() {
        let assets_map = BTreeMap::from([("sim_boot.js".to_string(), "0".repeat(64))]);
        let m = sample_manifest(assets_map, None);

        // Finding 1.2: bundled .svg assets must reject foreignObject, animate, set, s:script, and script
        for bad_svg in [
            "<svg><foreignObject><div>x</div></foreignObject></svg>",
            "<svg><animate attributeName=\"x\" from=\"0\" to=\"1\"/></svg>",
            "<svg><set attributeName=\"x\" to=\"1\"/></svg>",
            "<svg xmlns:s=\"http://www.w3.org/2000/svg\"><s:script>alert(1)</s:script></svg>",
            "<svg><script src=\"./sim_boot.js\"></script></svg>",
            "<svg><!-- a=\" --><rect onload=alert(1)/></svg>",
        ] {
            assert!(
                check_zero_js_and_scripts(
                    &m,
                    &BundleAssets {
                        files: BTreeMap::from([(
                            "icon.svg".to_string(),
                            bad_svg.as_bytes().to_vec()
                        )]),
                        measured_gzip_bytes: 1,
                        extra_paths: BTreeSet::new(),
                    }
                )
                .is_err(),
                "must refuse bundled svg: {bad_svg}"
            );
        }

        // Finding 1.6b: .mjs, .cjs, .xhtml extras & declared assets must be refused / inspected
        for ext_extra in ["stray.mjs", "stray.cjs", "stray.xhtml"] {
            assert!(
                check_zero_js_and_scripts(
                    &m,
                    &BundleAssets {
                        files: BTreeMap::new(),
                        measured_gzip_bytes: 1,
                        extra_paths: BTreeSet::from([ext_extra.to_string()]),
                    }
                )
                .is_err(),
                "must refuse undeclared extra {ext_extra}"
            );
        }
        for (decl_name, decl_body) in [
            ("sim_boot.mjs", b"export const x = 1;".as_slice()),
            ("sim_boot.cjs", b"module.exports = {};".as_slice()),
            ("page.xhtml", b"<html xmlns=\"http://www.w3.org/1999/xhtml\"><img src=\"x\" onerror=\"alert(1)\"/></html>".as_slice()),
        ] {
            assert!(
                check_zero_js_and_scripts(
                    &m,
                    &BundleAssets {
                        files: BTreeMap::from([(decl_name.to_string(), decl_body.to_vec())]),
                        measured_gzip_bytes: 1,
                        extra_paths: BTreeSet::new(),
                    }
                )
                .is_err(),
                "must refuse declared {decl_name}"
            );
        }

        // Verify collect_dir_extras flags .mjs, .cjs, .xhtml
        let tmp = tempfile::tempdir().expect("tmp");
        let layout = BundleLayout {
            root_dir: tmp.path().to_path_buf(),
            manifest_path: tmp.path().join("VERIFY.toml"),
            contract_path: tmp.path().join("contract.yaml"),
            shapes_path: tmp.path().join("shapes.yaml"),
            ontology_path: None,
            is_flat: false,
        };
        std::fs::write(tmp.path().join("ok.txt"), b"ok").expect("ok");
        std::fs::write(tmp.path().join("sneak.mjs"), b"export {}").expect("mjs");
        std::fs::write(tmp.path().join("sneak.cjs"), b"exports.a=1").expect("cjs");
        std::fs::write(tmp.path().join("sneak.xhtml"), b"<html/>").expect("xhtml");
        let dir_m = sample_manifest(
            BTreeMap::from([("ok.txt".to_string(), sha256_hex(b"ok"))]),
            None,
        );
        let loaded = load_bundle_assets(&layout, &dir_m).expect("load dir");
        assert!(loaded.extra_paths.contains("sneak.mjs"));
        assert!(loaded.extra_paths.contains("sneak.cjs"));
        assert!(loaded.extra_paths.contains("sneak.xhtml"));

        // Finding 1.6c: tar directory entry with forged large size must fail closed without unbounded skip
        let mut dir_hdr = ustar_header_block(b"bomb/", 65_536);
        dir_hdr[156] = b'5'; // Directory entry type
        dir_hdr[148..156].copy_from_slice(b"        ");
        let sum: u32 = dir_hdr.iter().map(|&b| u32::from(b)).sum();
        let chk = format!("{sum:06o}\0 ");
        dir_hdr[148..156].copy_from_slice(chk.as_bytes());
        let mut raw_tar = Vec::new();
        raw_tar.extend_from_slice(&dir_hdr);
        raw_tar.extend(std::iter::repeat_n(0u8, 65_536 + 1024));
        let mut enc = GzEncoder::new(Vec::new(), Compression::best());
        enc.write_all(&raw_tar).expect("gz write");
        let bomb_gz = enc.finish().expect("gz finish");
        std::fs::write(tmp.path().join("dirbomb.tar.gz"), &bomb_gz).expect("write bomb");
        let bomb_m = sample_manifest(BTreeMap::new(), Some("dirbomb.tar.gz".to_string()));
        assert!(
            read_archive_entries_with_limits(&layout, &bomb_m, "dirbomb.tar.gz", 10_000, 1024, 10)
                .is_err(),
            "must refuse directory tar entry with forged non-zero size"
        );
    }

    #[test]
    fn archive_bounds_and_disk_caps_enforce_oom_limits() {
        let tmp = tempfile::tempdir().expect("tmp");
        let layout = BundleLayout {
            root_dir: tmp.path().to_path_buf(),
            manifest_path: tmp.path().join("VERIFY.toml"),
            contract_path: tmp.path().join("contract.yaml"),
            shapes_path: tmp.path().join("shapes.yaml"),
            ontology_path: None,
            is_flat: false,
        };
        let big = [b'a'; 128];
        let gz = make_tar_gz(&[("a.txt", &big), ("b.txt", b"ok")]);
        let tar_path = tmp.path().join("cap.tar.gz");
        std::fs::write(&tar_path, &gz).expect("write");
        let m = sample_manifest(
            BTreeMap::from([("a.txt".to_string(), sha256_hex(&big))]),
            Some("cap.tar.gz".to_string()),
        );
        assert!(read_archive_entries_with_limits(&layout, &m, "cap.tar.gz", 4, 1024, 10).is_err());
        assert!(
            read_archive_entries_with_limits(&layout, &m, "cap.tar.gz", 10_000, 64, 10).is_err()
        );
        assert!(
            read_archive_entries_with_limits(&layout, &m, "cap.tar.gz", 10_000, 1024, 1).is_err()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tar_path, std::fs::Permissions::from_mode(0o000))
                .expect("chmod0 tar");
            let tar_denied = std::fs::File::open(&tar_path).is_err();
            let unreadable =
                read_archive_entries_with_limits(&layout, &m, "cap.tar.gz", 10_000, 1024, 10);
            std::fs::set_permissions(&tar_path, std::fs::Permissions::from_mode(0o644))
                .expect("chmod644 tar");
            if tar_denied {
                assert!(unreadable.is_err());
            } else {
                eprintln!("skip: process can read mode-0 archives (root); denial check skipped");
            }
        }

        let gz_dec = GzDecoder::new(gz.as_slice());
        let mut tar = Archive::new(gz_dec);
        {
            let mut first = iter_tar_entries(&mut tar, "cap.tar.gz").expect("first");
            assert!(first.next().is_some());
        }
        assert!(iter_tar_entries(&mut tar, "cap.tar.gz").is_err());

        let mut disk_m = sample_manifest(
            BTreeMap::from([("big.txt".to_string(), sha256_hex(&big))]),
            None,
        );
        std::fs::write(tmp.path().join("big.txt"), big).expect("write big");
        assert!(load_bundle_assets_with_limit(&layout, &disk_m, 64).is_err());
        let d_file = dir_regular_test_path(tmp.path());
        std::fs::create_dir_all(&d_file).expect("mkdir");
        disk_m.assets = BTreeMap::from([("subd".to_string(), sha256_hex(b""))]);
        assert!(load_bundle_assets_with_limit(&layout, &disk_m, 1024).is_err());
        assert!(ensure_no_symlink_components(tmp.path(), "").is_err());
    }

    fn dir_regular_test_path(root: &Path) -> PathBuf {
        root.join("subd")
    }
}
