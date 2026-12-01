//! Tests for `apr map bundle` (`bundle-build` feature): the run writes a bundle that opens, a
//! second run is refused without `--force`, and a forced rerun writes the same bytes. Files live in
//! a unique directory under `std::env::temp_dir()`, removed at the end of each test.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::bundle::cli::{run_map_bundle, MapBundleArgs, MapBundleError, Summary};
use crate::bundle::decode::BundleError;
use crate::bundle::source::MemorySource;
use crate::bundle::verify::Bundle;

/// Two unit squares in degrees, joined on `iso_a3`.
const SHAPES: &str = r#"{"type":"FeatureCollection","features":[
 {"type":"Feature","properties":{"iso_a3":"AAA"},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}},
 {"type":"Feature","properties":{"iso_a3":"BBB"},"geometry":{"type":"Polygon","coordinates":[[[2,0],[3,0],[3,1],[2,1],[2,0]]]}}
]}"#;

const CSV: &str = "iso_a3,pop\nAAA,10.0\nBBB,2.5\n";

/// A fresh directory with the shapes and CSV written into it, and the output directory it names.
struct Fixture {
    dir: PathBuf,
    shapes: PathBuf,
    csv: PathBuf,
    out: PathBuf,
}

fn fixture(tag: &str) -> Fixture {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let dir = std::env::temp_dir()
        .join(format!("aprender-map-bundle-{tag}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("scratch dir");
    let shapes = dir.join("shapes.geojson");
    let csv = dir.join("values.csv");
    fs::write(&shapes, SHAPES).expect("write shapes");
    fs::write(&csv, CSV).expect("write csv");
    Fixture { out: dir.join("bundle"), dir, shapes, csv }
}

/// The scratch directory is removed when the fixture drops, so a failing assert leaks nothing.
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn run(fx: &Fixture, force: bool) -> Result<Summary, MapBundleError> {
    let columns = ["pop".to_string()];
    run_map_bundle(&MapBundleArgs {
        shapes: &fx.shapes,
        topojson: false,
        join_property: "iso_a3",
        csv: &fx.csv,
        key_column: "iso_a3",
        value_columns: &columns,
        hex_radius: 0.01,
        out: &fx.out,
        force,
    })
}

/// The reason text of a refused run; panics if the run succeeded.
fn reason(result: Result<Summary, MapBundleError>) -> String {
    match result {
        Err(MapBundleError::Refused(BundleError::Build { what })) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, the run succeeded"),
    }
}

/// Every file in `dir`, by file name, with its bytes.
fn read_dir_bytes(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fs::read_dir(dir)
        .expect("output directory is readable")
        .map(|entry| {
            let entry = entry.expect("directory entry");
            let bytes = fs::read(entry.path()).expect("output file is readable");
            (entry.file_name().to_string_lossy().into_owned(), bytes)
        })
        .collect()
}

#[test]
fn a_run_writes_the_manifest_and_every_part() {
    let fx = fixture("writes");
    let summary = run(&fx, false).expect("the run succeeds");
    let files = read_dir_bytes(&fx.out);
    let names: BTreeSet<&str> = files.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        BTreeSet::from(["manifest.json", "shapes.parquet", "cells.parquet", "values.parquet"])
    );
    for part in &summary.parts {
        let written = files.get(&part.name).expect("every summarised part is written");
        assert_eq!(written.len() as u64, part.bytes, "{} bytes", part.name);
    }
    assert!(summary.eager_gzip_bytes > 0);
}

#[test]
fn the_written_files_open_as_a_bundle() {
    let fx = fixture("opens");
    run(&fx, false).expect("the run succeeds");
    let mut files = read_dir_bytes(&fx.out);
    let manifest = files.remove("manifest.json").expect("manifest is written");
    let bundle = Bundle::open(&manifest, MemorySource::new(files)).expect("the bundle opens");
    assert!(bundle.eager("regions").is_some(), "regions table is present");
    assert!(bundle.eager("cells").is_some(), "cells table is present");
    let values = bundle.lazy("values").expect("lazy values decode");
    assert_eq!(values.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
}

#[test]
fn a_second_run_is_refused_without_force_and_a_forced_rerun_writes_the_same_bytes() {
    let fx = fixture("force");
    run(&fx, false).expect("first run");
    let first = read_dir_bytes(&fx.out);
    let refusal = reason(run(&fx, false));
    assert!(refusal.contains("manifest.json") && refusal.contains("--force"), "{refusal}");
    run(&fx, true).expect("forced run");
    assert_eq!(read_dir_bytes(&fx.out), first, "a forced rerun writes the same bytes");
}

#[test]
fn a_missing_shapes_file_is_refused_naming_it_and_writes_nothing() {
    let fx = fixture("missing");
    fs::remove_file(&fx.shapes).expect("remove the shapes file");
    let refusal = reason(run(&fx, false));
    assert!(refusal.contains("shapes.geojson"), "{refusal}");
    assert!(!fx.out.exists(), "a refused run creates no output directory");
}

#[test]
fn the_summary_has_one_line_per_part_then_the_gzip_total() {
    let fx = fixture("render");
    let summary = run(&fx, false).expect("the run succeeds");
    let text = summary.render();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), summary.parts.len() + 1, "{text}");
    assert!(lines.iter().any(|l| l.starts_with("shapes.parquet eager ")), "{text}");
    assert!(lines.iter().any(|l| l.starts_with("values.parquet lazy ")), "{text}");
    assert!(lines[0].contains(" bytes ") && lines[0].contains(" rows"), "{text}");
    let expected = format!("eager gzip bytes: {}", summary.eager_gzip_bytes);
    assert_eq!(lines.last().copied(), Some(expected.as_str()));
}

#[test]
fn a_panicking_test_still_removes_its_scratch_directory() {
    let fx = fixture("panics");
    let dir = fx.dir.clone();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _owned = fx;
        panic!("simulated failing assert");
    }));
    assert!(caught.is_err(), "the simulated panic must unwind");
    assert!(!dir.exists(), "{} leaked past a failing test", dir.display());
}

#[test]
fn a_write_failure_is_an_io_failure_that_names_the_file() {
    let fx = fixture("io");
    fs::create_dir_all(fx.out.join("shapes.parquet")).expect("a directory where a part goes");
    match run(&fx, true) {
        Err(MapBundleError::Write { path, .. }) => {
            assert!(path.ends_with("shapes.parquet"), "{}", path.display());
        }
        other => panic!("expected a write failure, got {other:?}"),
    }
}

#[test]
fn a_part_file_without_a_manifest_is_refused_without_force_and_left_alone() {
    let fx = fixture("partonly");
    fs::create_dir_all(&fx.out).expect("output directory");
    fs::write(fx.out.join("cells.parquet"), b"not yours").expect("a stray part");
    let refusal = reason(run(&fx, false));
    assert!(refusal.contains("cells.parquet") && refusal.contains("--force"), "{refusal}");
    assert_eq!(fs::read(fx.out.join("cells.parquet")).expect("still there"), b"not yours");
    assert!(!fx.out.join("manifest.json").exists(), "a refused run writes no manifest");
}

#[test]
fn a_run_that_fails_writing_a_part_writes_no_manifest_and_leaves_no_tmp_file() {
    let fx = fixture("partial");
    fs::create_dir_all(fx.out.join("shapes.parquet")).expect("a directory where a part goes");
    assert!(run(&fx, true).is_err(), "the part write fails");
    assert!(!fx.out.join("manifest.json").exists(), "the manifest is written last, so none here");
    let names: Vec<String> = fs::read_dir(&fx.out)
        .expect("output directory is readable")
        .map(|e| e.expect("directory entry").file_name().to_string_lossy().into_owned())
        .collect();
    assert!(names.iter().all(|n| !n.ends_with(".tmp")), "a temp file is left: {names:?}");
}
