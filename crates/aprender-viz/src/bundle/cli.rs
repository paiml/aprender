//! `apr map bundle` (APR-MAP-001 MAP-4 slice S5): the verb's logic. `apr-cli` parses the flags and
//! calls [`run_map_bundle`]; this module reads the inputs, builds, writes the files and reports
//! what it wrote. Native only (`bundle-build`): the browser only opens bundles.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use super::build::{build_bundle, BuildInput, BundleProjection, ShapesFormat};
use super::decode::BundleError;
use super::manifest::{Manifest, PartKind};

/// The manifest's file name in the output directory.
pub const MANIFEST_FILE: &str = "manifest.json";

/// The inputs of one `apr map bundle` run.
#[derive(Debug, Clone, Copy)]
pub struct MapBundleArgs<'a> {
    /// The shapes file: GeoJSON, or TopoJSON when `topojson` is set.
    pub shapes: &'a Path,
    /// Whether `shapes` is TopoJSON.
    pub topojson: bool,
    /// The shape property that joins a shape to a CSV key.
    pub join_property: &'a str,
    /// The CSV file.
    pub csv: &'a Path,
    /// The CSV column that holds the join key.
    pub key_column: &'a str,
    /// The CSV columns to carry as values.
    pub value_columns: &'a [String],
    /// Hex circumradius, in projected units.
    pub hex_radius: f64,
    /// The output directory; created when missing.
    pub out: &'a Path,
    /// Overwrite a `manifest.json` already in `out`.
    pub force: bool,
}

/// Why `apr map bundle` stopped. A refusal names the input or flag that failed and exits as an
/// input error; a write failure names the file and exits as an I/O error.
#[derive(Debug, thiserror::Error)]
pub enum MapBundleError {
    /// The inputs were refused, or the output directory already holds a file a run would write.
    #[error(transparent)]
    Refused(#[from] BundleError),
    /// A file in the output directory could not be written.
    #[error("cannot write {}: {source}", .path.display())]
    Write {
        /// The file that could not be written.
        path: PathBuf,
        /// The OS error.
        #[source]
        source: std::io::Error,
    },
}

/// One written part, as the manifest records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartLine {
    /// The part's file name, which is also its key in the manifest.
    pub name: String,
    /// Whether the part is eager or lazy.
    pub kind: PartKind,
    /// The part's size in bytes.
    pub bytes: u64,
    /// The part's row count.
    pub rows: u64,
}

/// What a run wrote: one line per part in manifest order, and the eager gzip total.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    /// The parts, in manifest order.
    pub parts: Vec<PartLine>,
    /// Sum of the eager parts' gzip lengths at level 9. Recorded, not gated.
    pub eager_gzip_bytes: u64,
}

impl Summary {
    /// The report the verb prints: one line per part, then `eager gzip bytes: N`.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        for part in &self.parts {
            let kind = match part.kind {
                PartKind::Eager => "eager",
                PartKind::Lazy => "lazy",
            };
            // Writing into a String cannot fail.
            let _ = writeln!(out, "{} {kind} {} bytes {} rows", part.name, part.bytes, part.rows);
        }
        let _ = writeln!(out, "eager gzip bytes: {}", self.eager_gzip_bytes);
        out
    }
}

/// Build the bundle for `args` and write `manifest.json` and every part into `args.out`.
///
/// Output is deterministic: the same inputs write the same bytes.
///
/// # Errors
///
/// [`MapBundleError::Refused`] when `out` already holds `manifest.json` or a part this run would
/// write and `force` is not set, when an input cannot be read, or when the builder refuses.
/// [`MapBundleError::Write`] when a file in `out` cannot be written.
pub fn run_map_bundle(args: &MapBundleArgs) -> Result<Summary, MapBundleError> {
    let shapes = read_input(args.shapes)?;
    let csv = read_input(args.csv)?;
    let columns: Vec<&str> = args.value_columns.iter().map(String::as_str).collect();
    let shapes_format = if args.topojson { ShapesFormat::TopoJson } else { ShapesFormat::GeoJson };
    let built = build_bundle(&BuildInput {
        shapes: &shapes,
        shapes_format,
        join_property: args.join_property,
        csv: &csv,
        key_column: args.key_column,
        value_columns: &columns,
        hex_radius: args.hex_radius,
        projection: BundleProjection::Mercator,
        column_modes: &[],
    })?;

    // Refuse before anything is written: the manifest, or any part this run would write, already
    // in `out` means a previous bundle, and only `--force` may replace it.
    if !args.force {
        let stray = std::iter::once(MANIFEST_FILE.to_string())
            .chain(built.parts.keys().map(|name| name.to_string()))
            .find(|name| args.out.join(name).exists());
        if let Some(name) = stray {
            return Err(refuse(format!(
                "{} already exists; pass --force to overwrite it",
                args.out.join(name).display()
            ))
            .into());
        }
    }

    fs::create_dir_all(args.out).map_err(|source| write_error(args.out, source))?;
    // The manifest is the commit marker: the parts are written first, the manifest last. A
    // `--force` rerun removes the old manifest first, so a run that dies partway leaves no
    // manifest over parts it does not describe.
    let manifest_path = args.out.join(MANIFEST_FILE);
    if manifest_path.exists() {
        fs::remove_file(&manifest_path).map_err(|source| write_error(&manifest_path, source))?;
    }
    for (name, bytes) in &built.parts {
        write_output(&args.out.join(name), bytes)?;
    }
    write_output(&manifest_path, &built.manifest)?;

    let manifest = Manifest::parse(&built.manifest)?;
    let parts = manifest
        .parts
        .iter()
        .map(|p| PartLine { name: p.name.clone(), kind: p.kind, bytes: p.bytes, rows: p.rows })
        .collect();
    Ok(Summary { parts, eager_gzip_bytes: built.eager_gzip_bytes })
}

/// A refusal of the verb: `BundleError::Build` naming the offending path or input.
fn refuse(what: impl Into<String>) -> BundleError {
    BundleError::Build { what: what.into() }
}

fn read_input(path: &Path) -> Result<String, BundleError> {
    fs::read_to_string(path).map_err(|e| refuse(format!("cannot read {}: {e}", path.display())))
}

fn write_error(path: &Path, source: std::io::Error) -> MapBundleError {
    MapBundleError::Write { path: path.to_path_buf(), source }
}

/// Write `bytes` to a `<path>.tmp` beside `path`, then rename it into place, so `path` never holds
/// a partial file. A failed write removes its temp file.
fn write_output(path: &Path, bytes: &[u8]) -> Result<(), MapBundleError> {
    let tmp = tmp_path(path);
    let written = fs::write(&tmp, bytes).and_then(|()| fs::rename(&tmp, path));
    written.map_err(|source| {
        let _ = fs::remove_file(&tmp);
        write_error(path, source)
    })
}

/// `<path>.tmp`: the file a part is written to before it is renamed to `path`.
fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    PathBuf::from(name)
}
