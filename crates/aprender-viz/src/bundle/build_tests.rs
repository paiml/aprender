//! Tests for the bundle builder (`bundle-build` feature). Native only.
//!
//! Refusals are read through [`reason_of`], which returns the text of `BundleError::Build`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use arrow_array::{Array, Float64Array, Int64Array, RecordBatch, StringArray};

use crate::bundle::build::{
    build_bundle, BuildInput, BuiltBundle, BundleProjection, ColumnMode, ShapesFormat,
};
use crate::bundle::decode::BundleError;
use crate::bundle::manifest::PartKind;
use crate::bundle::source::{MemorySource, PartSource};
use crate::bundle::verify::Bundle;

/// Two unit squares in degrees: AAA at lon 0..1 and BBB at lon 2..3, both at lat 0..1.
const SQUARES: &str = r#"{"type":"FeatureCollection","features":[
 {"type":"Feature","properties":{"iso_a3":"AAA"},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}},
 {"type":"Feature","properties":{"iso_a3":"BBB"},"geometry":{"type":"Polygon","coordinates":[[[2,0],[3,0],[3,1],[2,1],[2,0]]]}}
]}"#;

/// The same two squares as TopoJSON: one arc per ring, both referenced by index.
const SQUARES_TOPO: &str = r#"{"type":"Topology","arcs":[
 [[0,0],[1,0],[1,1],[0,1],[0,0]],
 [[2,0],[3,0],[3,1],[2,1],[2,0]]
],"objects":{"x":{"type":"GeometryCollection","geometries":[
 {"type":"Polygon","arcs":[[0]],"properties":{"iso_a3":"AAA"}},
 {"type":"Polygon","arcs":[[1]],"properties":{"iso_a3":"BBB"}}
]}}}"#;

const CSV: &str = "iso_a3,pop\nAAA,10.0\nBBB,2.5\n";

/// A source that records every fetch, so the lazy-once rule can be checked.
struct Counting {
    inner: MemorySource,
    fetched: RefCell<Vec<String>>,
}

impl Counting {
    fn new(parts: BTreeMapAlias) -> Self {
        Self { inner: MemorySource::new(parts), fetched: RefCell::new(Vec::new()) }
    }

    fn count(&self, name: &str) -> usize {
        self.fetched.borrow().iter().filter(|n| n.as_str() == name).count()
    }
}

impl PartSource for Counting {
    fn fetch(&self, name: &str) -> Result<Vec<u8>, BundleError> {
        self.fetched.borrow_mut().push(name.to_string());
        self.inner.fetch(name)
    }
}

type BTreeMapAlias = BTreeMap<String, Vec<u8>>;

/// The default input: GeoJSON squares joined on `iso_a3`, one value column `pop`.
fn input<'a>(shapes: &'a str, csv: &'a str, value_columns: &'a [&'a str]) -> BuildInput<'a> {
    BuildInput {
        shapes,
        shapes_format: ShapesFormat::GeoJson,
        join_property: "iso_a3",
        csv,
        key_column: "iso_a3",
        value_columns,
        hex_radius: 0.01,
        projection: BundleProjection::Mercator,
        column_modes: &[],
    }
}

fn build(shapes: &str, format: ShapesFormat) -> BuiltBundle {
    let mut i = input(shapes, CSV, &["pop"]);
    i.shapes_format = format;
    build_bundle(&i).expect("the fixture builds")
}

/// The reason text of a refused build; panics if the build succeeded.
fn reason_of(input: &BuildInput) -> String {
    match build_bundle(input) {
        Err(BundleError::Build { what }) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, the build succeeded"),
    }
}

/// Every row of a table's batches, flattened, with column `name` as f64 (nulls kept).
fn f64_column(batches: &[RecordBatch], name: &str) -> Vec<Option<f64>> {
    batches
        .iter()
        .flat_map(|b| {
            let col = b.column_by_name(name).expect("column exists");
            let arr = col.as_any().downcast_ref::<Float64Array>().expect("column is Float64");
            (0..arr.len()).map(|i| arr.is_valid(i).then(|| arr.value(i)))
        })
        .collect()
}

fn i64_column(batches: &[RecordBatch], name: &str) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            let col = b.column_by_name(name).expect("column exists");
            let arr = col.as_any().downcast_ref::<Int64Array>().expect("column is Int64");
            (0..arr.len()).map(|i| arr.value(i))
        })
        .collect()
}

fn str_column(batches: &[RecordBatch], name: &str) -> Vec<String> {
    batches
        .iter()
        .flat_map(|b| {
            let col = b.column_by_name(name).expect("column exists");
            let arr = col.as_any().downcast_ref::<StringArray>().expect("column is Utf8");
            (0..arr.len()).map(|i| arr.value(i).to_string())
        })
        .collect()
}

/// The cells table as `(r, q, pop)` rows, in stored order.
fn cell_rows(bundle: &Bundle<&Counting>) -> Vec<(i64, i64, Option<f64>)> {
    let cells = bundle.eager("cells").expect("cells table is present");
    let r = i64_column(cells, "r");
    let q = i64_column(cells, "q");
    let pop = f64_column(cells, "pop");
    (0..r.len()).map(|i| (r[i], q[i], pop[i])).collect()
}

#[test]
fn two_builds_of_the_same_input_are_byte_identical() {
    let first = build(SQUARES, ShapesFormat::GeoJson);
    let second = build(SQUARES, ShapesFormat::GeoJson);
    assert_eq!(first.manifest, second.manifest, "manifest bytes");
    assert_eq!(first.parts, second.parts, "every part's bytes");
}

#[test]
fn round_trip_regions_and_cells_decode_and_lazy_values_are_the_csv_rows() {
    let built = build(SQUARES, ShapesFormat::GeoJson);
    let src = Counting::new(built.parts.clone());
    let bundle = Bundle::open(&built.manifest, &src).expect("bundle opens");

    let regions = bundle.eager("regions").expect("regions table is present");
    let keys: BTreeSet<String> = str_column(regions, "key").into_iter().collect();
    assert_eq!(keys, BTreeSet::from(["AAA".to_string(), "BBB".to_string()]));

    let cells = bundle.eager("cells").expect("cells table is present");
    let names: Vec<String> = cells[0].schema().fields().iter().map(|f| f.name().clone()).collect();
    assert_eq!(names, ["q", "r", "pop"]);

    let values = bundle.lazy("values").expect("lazy values decode");
    assert_eq!(str_column(values, "key"), ["AAA", "BBB"]);
    assert_eq!(f64_column(values, "pop"), [Some(10.0), Some(2.5)]);
}

#[test]
fn lazy_values_are_fetched_once_and_open_never_fetches_them() {
    let built = build(SQUARES, ShapesFormat::GeoJson);
    let src = Counting::new(built.parts.clone());
    let bundle = Bundle::open(&built.manifest, &src).expect("bundle opens");
    assert_eq!(src.count("values.parquet"), 0, "open does not fetch a lazy part");
    bundle.lazy("values").expect("first use decodes");
    bundle.lazy("values").expect("second use is served from the cache");
    assert_eq!(src.count("values.parquet"), 1, "fetched exactly once");
}

#[test]
fn mass_is_conserved_per_value_column() {
    let built = build(SQUARES, ShapesFormat::GeoJson);
    let bundle = Bundle::open(&built.manifest, MemorySource::new(built.parts.clone()))
        .expect("bundle opens");
    let cells = bundle.eager("cells").expect("cells table is present");
    let total: f64 = f64_column(cells, "pop").into_iter().flatten().sum();
    let matched = 10.0 + 2.5;
    assert!(
        (total - matched).abs() <= 1e-9 * matched,
        "cells sum {total} must equal the matched values {matched}"
    );
}

#[test]
fn topojson_gives_the_same_cells_table_as_the_equivalent_geojson() {
    let geo = build(SQUARES, ShapesFormat::GeoJson);
    let topo = build(SQUARES_TOPO, ShapesFormat::TopoJson);
    let geo_src = Counting::new(geo.parts.clone());
    let topo_src = Counting::new(topo.parts.clone());
    let geo_bundle = Bundle::open(&geo.manifest, &geo_src).expect("geojson bundle opens");
    let topo_bundle = Bundle::open(&topo.manifest, &topo_src).expect("topojson bundle opens");
    assert_eq!(cell_rows(&geo_bundle), cell_rows(&topo_bundle));
}

#[test]
fn eager_gzip_bytes_is_positive_and_equals_the_recomputed_gzip_length() {
    let built = build(SQUARES, ShapesFormat::GeoJson);
    let mut expected = 0u64;
    for name in ["shapes.parquet", "cells.parquet"] {
        let bytes = built.parts.get(name).expect("eager part is present");
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(9));
        enc.write_all(bytes).expect("gzip accepts the bytes");
        expected += enc.finish().expect("gzip finishes").len() as u64;
    }
    assert!(built.eager_gzip_bytes > 0, "gzip length is recorded");
    assert_eq!(built.eager_gzip_bytes, expected);
}

#[test]
fn an_unknown_value_column_is_refused_naming_it() {
    let cols = ["nope"];
    assert!(reason_of(&input(SQUARES, CSV, &cols)).contains("`nope`"));
}

#[test]
fn an_unknown_key_column_is_refused_naming_it() {
    let cols = ["pop"];
    let i = BuildInput { key_column: "missing", ..input(SQUARES, CSV, &cols) };
    assert!(reason_of(&i).contains("`missing`"));
}

#[test]
fn a_non_finite_or_unparseable_value_names_the_row_and_column() {
    let cols = ["pop"];
    let inf = reason_of(&input(SQUARES, "iso_a3,pop\nAAA,inf\nBBB,2.5\n", &cols));
    assert!(inf.contains("row 1") && inf.contains("`pop`"), "inf: {inf}");
    let neg_inf = reason_of(&input(SQUARES, "iso_a3,pop\nAAA,-inf\nBBB,2.5\n", &cols));
    assert!(neg_inf.contains("row 1") && neg_inf.contains("`pop`"), "-inf: {neg_inf}");
    let text = reason_of(&input(SQUARES, "iso_a3,pop\nAAA,1\nBBB,abc\n", &cols));
    assert!(text.contains("row 2") && text.contains("`abc`"), "text: {text}");
}

#[test]
fn a_duplicate_csv_key_is_refused_naming_it() {
    let cols = ["pop"];
    let csv = "iso_a3,pop\nAAA,1\nAAA,2\nBBB,3\n";
    assert!(reason_of(&input(SQUARES, csv, &cols)).contains("duplicate key `AAA`"));
}

#[test]
fn a_csv_key_with_no_matching_shape_is_refused_naming_it() {
    let cols = ["pop"];
    let csv = "iso_a3,pop\nAAA,1\nBBB,2\nZZZ,3\n";
    assert!(reason_of(&input(SQUARES, csv, &cols)).contains("`ZZZ`"));
}

#[test]
fn a_feature_missing_the_join_property_is_refused_naming_it() {
    let shapes = r#"{"type":"FeatureCollection","features":[
     {"type":"Feature","properties":{"iso_a3":"AAA"},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}},
     {"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[2,0],[3,0],[3,1],[2,1],[2,0]]]}}
    ]}"#;
    let cols = ["pop"];
    let reason = reason_of(&input(shapes, CSV, &cols));
    assert!(reason.contains("feature 1") && reason.contains("`iso_a3`"), "{reason}");
}

#[test]
fn a_duplicate_join_value_is_refused_naming_it() {
    let shapes = SQUARES.replace("\"BBB\"", "\"AAA\"");
    let cols = ["pop"];
    assert!(reason_of(&input(&shapes, CSV, &cols)).contains("duplicate join value `AAA`"));
}

#[test]
fn empty_shapes_are_refused() {
    let shapes = r#"{"type":"FeatureCollection","features":[]}"#;
    let cols = ["pop"];
    assert!(reason_of(&input(shapes, CSV, &cols)).contains("holds no features"));
}

#[test]
fn a_non_finite_or_non_positive_hex_radius_is_refused_naming_it() {
    let cols = ["pop"];
    for radius in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        let i = BuildInput { hex_radius: radius, ..input(SQUARES, CSV, &cols) };
        assert!(reason_of(&i).contains("hex_radius"), "radius {radius}");
    }
}

#[test]
fn a_rasterise_error_is_refused_naming_the_feature() {
    // A zero-area ring: every vertex at the origin.
    let shapes = r#"{"type":"FeatureCollection","features":[
     {"type":"Feature","properties":{"iso_a3":"AAA"},"geometry":{"type":"Polygon","coordinates":[[[0,0],[0,0],[0,0],[0,0]]]}}
    ]}"#;
    let cols = ["pop"];
    let csv = "iso_a3,pop\nAAA,1\n";
    assert!(reason_of(&input(shapes, csv, &cols)).contains("`AAA`"));
}

#[test]
fn the_lazy_table_kind_is_lazy_in_the_manifest() {
    let built = build(SQUARES, ShapesFormat::GeoJson);
    let manifest = crate::bundle::manifest::Manifest::parse(&built.manifest).expect("parses");
    let values = manifest.parts.iter().find(|p| p.table == "values").expect("values part");
    assert_eq!(values.kind, PartKind::Lazy);
}

#[test]
fn a_value_column_named_q_r_or_key_is_refused_naming_it() {
    for name in ["q", "r", "key"] {
        let cols = [name];
        let csv = format!("iso_a3,{name}\nAAA,1\nBBB,2\n");
        let reason = reason_of(&input(SQUARES, &csv, &cols));
        assert!(reason.contains(&format!("`{name}`")), "{name}: {reason}");
        assert!(reason.contains("reserved"), "{name}: {reason}");
    }
}

#[test]
fn a_value_column_equal_to_the_key_column_is_refused_naming_it() {
    let cols = ["iso_a3"];
    let reason = reason_of(&input(SQUARES, CSV, &cols));
    assert!(reason.contains("`iso_a3`") && reason.contains("equals the key column"), "{reason}");
}

#[test]
fn a_repeated_value_column_is_refused_naming_it() {
    let cols = ["pop", "pop"];
    let csv = "iso_a3,pop\nAAA,1\nBBB,2\n";
    let reason = reason_of(&input(SQUARES, csv, &cols));
    assert!(reason.contains("`pop`") && reason.contains("repeated"), "{reason}");
}

#[test]
fn a_matched_feature_that_reaches_no_cell_is_refused_naming_it() {
    // BBB is a MultiPolygon with no parts: it has a CSV row but no cell.
    let shapes = r#"{"type":"FeatureCollection","features":[
     {"type":"Feature","properties":{"iso_a3":"AAA"},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}},
     {"type":"Feature","properties":{"iso_a3":"BBB"},"geometry":{"type":"MultiPolygon","coordinates":[]}}
    ]}"#;
    let cols = ["pop"];
    let reason = reason_of(&input(shapes, CSV, &cols));
    assert!(reason.contains("`BBB`") && reason.contains("reaches no cell"), "{reason}");
}

/// AAA is a two-part MultiPolygon: its first part is a square with a hole, its second a square.
const MULTI_HOLE: &str = r#"{"type":"FeatureCollection","features":[
 {"type":"Feature","properties":{"iso_a3":"AAA"},"geometry":{"type":"MultiPolygon","coordinates":[
   [[[0,0],[2,0],[2,2],[0,2],[0,0]],[[0.5,0.5],[1.5,0.5],[1.5,1.5],[0.5,1.5],[0.5,0.5]]],
   [[[3,0],[4,0],[4,1],[3,1],[3,0]]]
 ]}},
 {"type":"Feature","properties":{"iso_a3":"BBB"},"geometry":{"type":"Polygon","coordinates":[[[5,0],[6,0],[6,1],[5,1],[5,0]]]}}
]}"#;

/// The same CSV as `CSV`, with a UTF-8 byte-order mark before the header.
const BOM_CSV: &str = "\u{feff}iso_a3,pop\nAAA,10.0\nBBB,2.5\n";

#[test]
fn a_two_part_multipolygon_with_a_hole_and_a_bom_csv_conserve_mass_and_join_the_bom_free_key() {
    let cols = ["pop"];
    let built = build_bundle(&input(MULTI_HOLE, BOM_CSV, &cols)).expect("the fixture builds");
    let bundle = Bundle::open(&built.manifest, MemorySource::new(built.parts.clone()))
        .expect("bundle opens");
    let values = bundle.lazy("values").expect("lazy values decode");
    assert_eq!(str_column(values, "key"), ["AAA", "BBB"], "the BOM is not part of the key");
    assert_eq!(f64_column(values, "pop"), [Some(10.0), Some(2.5)]);
    let cells = bundle.eager("cells").expect("cells table is present");
    let total: f64 = f64_column(cells, "pop").into_iter().flatten().sum();
    let matched = 10.0 + 2.5;
    assert!(
        (total - matched).abs() <= 1e-9 * matched,
        "cells sum {total} must equal the matched values {matched}"
    );
}

/// Two US-domain squares: one in the contiguous US and one in the Western Aleutians (Alaska).
const US_SQUARES: &str = r#"{"type":"FeatureCollection","features":[
 {"type":"Feature","properties":{"fips":"06001"},"geometry":{"type":"Polygon","coordinates":[[[-100,35],[-99,35],[-99,36],[-100,36],[-100,35]]]}},
 {"type":"Feature","properties":{"fips":"02016"},"geometry":{"type":"Polygon","coordinates":[[[173.0,52.5],[174.0,52.5],[174.0,53.5],[173.0,53.5],[173.0,52.5]]]}}
]}"#;

#[test]
fn albers_usa_projection_builds_cleanly_and_records_manifest_projection() {
    let cols = ["income"];
    let csv = "fips,income\n06001,80000\n02016,65000\n";
    let built = build_bundle(&BuildInput {
        shapes: US_SQUARES,
        shapes_format: ShapesFormat::GeoJson,
        join_property: "fips",
        csv,
        key_column: "fips",
        value_columns: &cols,
        hex_radius: 0.005,
        projection: BundleProjection::AlbersUsa,
        column_modes: &[ColumnMode::IntensiveAreaWeighted],
    })
    .expect("AlbersUsa bundle including Western Aleutians builds cleanly");
    let manifest = crate::bundle::manifest::Manifest::parse(&built.manifest).expect("parses");
    assert_eq!(manifest.hex.projection, "albers_usa");
    let bundle = Bundle::open(&built.manifest, MemorySource::new(built.parts.clone()))
        .expect("bundle opens");
    let cells = bundle.eager("cells").expect("cells present");
    let vals: Vec<f64> = f64_column(cells, "income").into_iter().flatten().collect();
    assert!(vals.len() >= 2, "expected multiple hex cells, got {}", vals.len());
    for v in vals {
        assert!(
            (v - 80_000.0).abs() < 1e-6 || (v - 65_000.0).abs() < 1e-6,
            "unexpected diluted intensive value {v}"
        );
    }
}

#[test]
fn intensive_area_weighted_does_not_dilute_across_multiple_hex_cells() {
    // A single square spanning many hex cells with intensive median_income = $80,000.
    // Every hex cell covered by AAA must retain $80,000 (never diluted to $80,000 / N).
    let cols = ["median_income", "pop"];
    let csv = "iso_a3,median_income,pop\nAAA,80000,1000\nBBB,40000,500\n";
    let modes = [ColumnMode::IntensiveAreaWeighted, ColumnMode::ExtensiveSum];
    let built = build_bundle(&BuildInput {
        column_modes: &modes,
        hex_radius: 0.004,
        ..input(SQUARES, csv, &cols)
    })
    .expect("mixed intensive + extensive bundle builds");
    let bundle = Bundle::open(&built.manifest, MemorySource::new(built.parts.clone()))
        .expect("bundle opens");
    let cells = bundle.eager("cells").expect("cells present");
    let incomes: Vec<f64> = f64_column(cells, "median_income").into_iter().flatten().collect();
    // SQUARES spans ~20+ hexes at hex_radius = 0.004.
    assert!(incomes.len() >= 10, "expected >= 10 hex cells, got {}", incomes.len());
    for inc in &incomes {
        assert!(
            (*inc - 80_000.0).abs() < 1e-6 || (*inc - 40_000.0).abs() < 1e-6,
            "intensive value diluted: got {inc}"
        );
    }
    // Extensive column still conserves total mass.
    let total_pop: f64 = f64_column(cells, "pop").into_iter().flatten().sum();
    assert!((total_pop - 1500.0).abs() <= 1e-6, "pop mass {total_pop}");
}

#[test]
fn nullable_and_suppressed_csv_values_decode_as_null_without_error() {
    let cols = ["a", "b", "c", "d", "e", "f"];
    let csv = concat!(
        "iso_a3,a,b,c,d,e,f\n",
        "AAA,,NA,NaN,-666666666,-888888888,-999999999\n",
        "BBB,10,20,30,40,50,60\n",
    );
    let built = build_bundle(&input(SQUARES, csv, &cols))
        .expect("nullable and Census-suppressed values parse without error");
    let bundle = Bundle::open(&built.manifest, MemorySource::new(built.parts.clone()))
        .expect("bundle opens");
    let values = bundle.lazy("values").expect("values decode");
    for col in cols {
        let col_vals = f64_column(values, col);
        assert_eq!(col_vals[0], None, "AAA.{col} should be null");
        assert!(col_vals[1].is_some(), "BBB.{col} should be present");
    }
}

#[test]
fn column_modes_length_mismatch_is_refused() {
    let cols = ["pop"];
    let modes = [ColumnMode::ExtensiveSum, ColumnMode::IntensiveAreaWeighted];
    let i = BuildInput { column_modes: &modes, ..input(SQUARES, CSV, &cols) };
    assert!(reason_of(&i).contains("column_modes"));
}
