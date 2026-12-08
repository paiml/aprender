//! Bundle builder (`bundle-build` feature, APR-MAP-001 MAP-4 slice S4). Native only: the browser
//! never builds bundles, it only opens them.
//!
//! Shapes and a CSV go in; the parts of a bundle come out, written through [`BundleWriter`] so
//! every writer property is pinned. Shapes are projected with Mercator (origin longitude 0,
//! radius 1), so hex units are projected units and the manifest records `mercator`.
//!
//! Every refusal is `BundleError::Build { what }`, and `what` names the offending input.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use flate2::{write::GzEncoder, Compression};

use super::decode::BundleError;
use super::manifest::PartKind;
use super::write::BundleWriter;
use crate::geo::hex::{rasterise, spread, AxialWindow, Cell, HexLayout};
use crate::geo::projection::{AlbersUsa, Mercator, Projection};
use crate::geo::reader::{read_geojson, read_topojson, Feature, Geometry, Ring};

/// Which shapes format the input text is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapesFormat {
    /// GeoJSON text.
    GeoJson,
    /// TopoJSON text.
    TopoJson,
}

/// Projection applied to input shapes before hex rasterisation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BundleProjection {
    /// Spherical Mercator (origin longitude 0, radius 1). Default for existing callers.
    #[default]
    Mercator,
    /// Composite Albers USA (contiguous 48, Alaska inset, Hawaii inset; radius 1).
    AlbersUsa,
}

impl BundleProjection {
    /// Manifest `hex.projection` name for this projection.
    #[must_use]
    pub const fn manifest_name(self) -> &'static str {
        match self {
            Self::Mercator => "mercator",
            Self::AlbersUsa => "albers_usa",
        }
    }
}

/// How a CSV value column is aggregated when rasterised across hex cells.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ColumnMode {
    /// Extensive quantity (e.g. population, counts): each region's value is spread across its
    /// overlapping hex cells proportional to overlap area so total mass is conserved.
    #[default]
    ExtensiveSum,
    /// Intensive quantity (e.g. median income, unemployment rate, temperature): per-cell
    /// area-weighted mean `Σ(v_i * a_{i,c}) / Σ(a_{i,c})` over regions with non-null values.
    IntensiveAreaWeighted,
}

/// Everything the builder needs.
#[derive(Debug, Clone, Copy)]
pub struct BuildInput<'a> {
    /// Shapes text, GeoJSON or TopoJSON.
    pub shapes: &'a str,
    /// Which format `shapes` is in.
    pub shapes_format: ShapesFormat,
    /// The feature property that joins a shape to a CSV key, e.g. `iso_a3`.
    pub join_property: &'a str,
    /// The CSV text.
    pub csv: &'a str,
    /// The CSV column that holds the join key.
    pub key_column: &'a str,
    /// The CSV columns to carry as values.
    pub value_columns: &'a [&'a str],
    /// Hex circumradius, in projected units.
    pub hex_radius: f64,
    /// Projection applied to shapes (defaults to [`BundleProjection::Mercator`]).
    pub projection: BundleProjection,
    /// Per-column aggregation modes, parallel to `value_columns`.
    /// When empty, every column defaults to [`ColumnMode::ExtensiveSum`].
    pub column_modes: &'a [ColumnMode],
}

/// A built bundle: the manifest bytes and every part, keyed by part name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltBundle {
    /// The manifest JSON bytes.
    pub manifest: Vec<u8>,
    /// Part bytes, keyed by part name.
    pub parts: BTreeMap<String, Vec<u8>>,
    /// Sum of the gzip lengths of the eager parts at level 9. Recorded, not gated.
    pub eager_gzip_bytes: u64,
}

const SHAPES_PART: &str = "shapes.parquet";
const CELLS_PART: &str = "cells.parquet";
const VALUES_PART: &str = "values.parquet";

/// One shape after projection: its join key and its polygons, each a list of projected rings.
struct Region {
    key: String,
    polygons: Vec<Vec<Vec<(f64, f64)>>>,
}

/// Cells keyed by `(r, q)`, so iteration is in `(r, q)` order; one optional value per column.
type Cells = BTreeMap<(i64, i64), Vec<Option<f64>>>;

/// Build a bundle from shapes and CSV.
///
/// # Errors
///
/// Refuses, naming the offender, when the radius is not `> 0` and finite, the shapes are empty or
/// do not parse, a feature lacks the join property or repeats a join value, a value column is
/// reserved (`q`, `r`, `key`), equals the key column or is repeated, a CSV column is missing, a
/// CSV value is not a finite number, a CSV key is duplicated or has no shape, a matched feature
/// reaches no cell, or a shape cannot be rasterised.
pub fn build_bundle(input: &BuildInput) -> Result<BuiltBundle, BundleError> {
    let radius = input.hex_radius;
    if !(radius > 0.0 && radius.is_finite()) {
        return Err(refuse(format!("hex_radius must be > 0 and finite, got {radius}")));
    }
    check_value_columns(input)?;
    let modes = resolve_column_modes(input)?;
    let features = read_shapes(input)?;
    if features.is_empty() {
        return Err(refuse("shapes holds no features"));
    }
    let regions = project_regions(&features, input.join_property, input.projection)?;
    let values = read_values(input, &regions)?;
    let layout =
        HexLayout::new((0.0, 0.0), radius).map_err(|e| refuse(format!("hex_radius: {e}")))?;
    let window = window_for(&layout, &regions)?;
    let cells = build_cells(&layout, &window, &regions, &values, &modes)?;

    let mut writer = BundleWriter::new(radius, input.projection.manifest_name());
    writer.add_part(SHAPES_PART, PartKind::Eager, "regions", &[regions_batch(&regions)?])?;
    writer.add_part(CELLS_PART, PartKind::Eager, "cells", &[cells_batch(&cells, input)?])?;
    writer.add_part(VALUES_PART, PartKind::Lazy, "values", &[values_batch(&values, input)?])?;
    let (manifest, parts) = writer.finish()?;

    let mut eager_gzip_bytes = 0;
    for name in [SHAPES_PART, CELLS_PART] {
        let bytes =
            parts.get(name).ok_or_else(|| refuse(format!("part {name} was not written")))?;
        eager_gzip_bytes += gzip_len(bytes)?;
    }
    Ok(BuiltBundle { manifest, parts, eager_gzip_bytes })
}

/// Every refusal of the builder: `BundleError::Build` naming the offending input.
fn refuse(what: impl Into<String>) -> BundleError {
    BundleError::Build { what: what.into() }
}

/// Refuses a value column the tables cannot carry: `q` and `r` (the cells table's own columns),
/// `key` (the values table's own column), the key column itself, or a column listed twice.
fn check_value_columns(input: &BuildInput) -> Result<(), BundleError> {
    let mut seen = BTreeSet::new();
    for &col in input.value_columns {
        if matches!(col, "q" | "r" | "key") {
            return Err(refuse(format!("value column `{col}` is reserved by the bundle tables")));
        }
        if col == input.key_column {
            return Err(refuse(format!("value column `{col}` equals the key column")));
        }
        if !seen.insert(col) {
            return Err(refuse(format!("value column `{col}` is repeated")));
        }
    }
    Ok(())
}

fn resolve_column_modes(input: &BuildInput) -> Result<Vec<ColumnMode>, BundleError> {
    if input.column_modes.is_empty() {
        return Ok(vec![ColumnMode::ExtensiveSum; input.value_columns.len()]);
    }
    if input.column_modes.len() != input.value_columns.len() {
        return Err(refuse(format!(
            "column_modes length {} does not match value_columns length {}",
            input.column_modes.len(),
            input.value_columns.len()
        )));
    }
    Ok(input.column_modes.to_vec())
}

fn read_shapes(input: &BuildInput) -> Result<Vec<Feature>, BundleError> {
    let read = match input.shapes_format {
        ShapesFormat::GeoJson => read_geojson(input.shapes),
        ShapesFormat::TopoJson => read_topojson(input.shapes),
    };
    read.map_err(|e| refuse(format!("shapes: {e}")))
}

/// Project every feature and sort the regions by key, so the input's feature order cannot leak.
fn project_regions(
    features: &[Feature],
    join: &str,
    projection: BundleProjection,
) -> Result<Vec<Region>, BundleError> {
    let proj: Box<dyn Projection> = match projection {
        BundleProjection::Mercator => {
            Box::new(Mercator::new(0.0, 1.0).map_err(|e| refuse(format!("projection: {e}")))?)
        }
        BundleProjection::AlbersUsa => {
            Box::new(AlbersUsa::new(1.0).map_err(|e| refuse(format!("projection: {e}")))?)
        }
    };
    let mut seen = BTreeSet::new();
    let mut regions = Vec::with_capacity(features.len());
    for (i, feature) in features.iter().enumerate() {
        let key = feature
            .properties
            .get(join)
            .ok_or_else(|| refuse(format!("feature {i} has no property `{join}`")))?
            .clone();
        if !seen.insert(key.clone()) {
            return Err(refuse(format!("duplicate join value `{key}`")));
        }
        let polygons: Vec<&Vec<Ring>> = match &feature.geometry {
            Geometry::Polygon(rings) => vec![rings],
            Geometry::MultiPolygon(polys) => polys.iter().collect(),
        };
        let mut projected = Vec::with_capacity(polygons.len());
        for rings in polygons {
            let mut proj_rings = Vec::with_capacity(rings.len());
            for ring in rings {
                let mut pts = Vec::with_capacity(ring.len());
                for &(lon, lat) in ring {
                    let p = proj
                        .forward(lon, lat)
                        .map_err(|e| refuse(format!("feature `{key}`: {e}")))?;
                    pts.push(p);
                }
                proj_rings.push(pts);
            }
            projected.push(proj_rings);
        }
        regions.push(Region { key, polygons: projected });
    }
    regions.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(regions)
}

/// Returns true when a trimmed CSV cell text represents missing or Census-suppressed data.
fn is_missing_csv_value(trimmed: &str) -> bool {
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("nan")
        || matches!(trimmed, "-666666666" | "-888888888" | "-999999999")
}

/// Parses one CSV cell into `Ok(None)` for missing/suppressed sentinels, `Ok(Some(v))` for a
/// finite number, or a descriptive [`BundleError::Build`] refusal otherwise.
fn parse_csv_value(text: &str, row: usize, col: &str) -> Result<Option<f64>, BundleError> {
    let trimmed = text.trim();
    if is_missing_csv_value(trimmed) {
        return Ok(None);
    }
    let v: f64 = trimmed
        .parse()
        .map_err(|_| refuse(format!("row {row} column `{col}`: `{text}` is not a number")))?;
    if !v.is_finite() {
        return Err(refuse(format!("row {row} column `{col}`: `{text}` is not finite")));
    }
    Ok(Some(v))
}

/// The CSV values keyed by join key, in `value_columns` order. Refuses unknown columns, bad
/// numbers, infinite values, duplicate keys and keys with no shape. Nullable/suppressed cells
/// (`""`, `"NA"`, `"NaN"`, `"-666666666"`, `"-888888888"`, `"-999999999"`) decode as `None`.
/// Shapes with no row are fine.
fn read_values(
    input: &BuildInput,
    regions: &[Region],
) -> Result<BTreeMap<String, Vec<Option<f64>>>, BundleError> {
    let mut reader = csv::ReaderBuilder::new().from_reader(input.csv.as_bytes());
    let headers = reader.headers().map_err(|e| refuse(format!("csv header: {e}")))?.clone();
    let key_idx = column_index(&headers, input.key_column, "key")?;
    let value_idx = input
        .value_columns
        .iter()
        .map(|c| column_index(&headers, c, "value"))
        .collect::<Result<Vec<_>, _>>()?;
    let shapes: BTreeSet<&str> = regions.iter().map(|r| r.key.as_str()).collect();
    let mut values = BTreeMap::new();
    for (i, record) in reader.records().enumerate() {
        let row = i + 1;
        let record = record.map_err(|e| refuse(format!("csv row {row}: {e}")))?;
        let key = field(&record, key_idx, row, input.key_column)?.to_string();
        if !shapes.contains(key.as_str()) {
            return Err(refuse(format!("csv key `{key}` at row {row} has no matching shape")));
        }
        if values.contains_key(&key) {
            return Err(refuse(format!("duplicate key `{key}` at row {row}")));
        }
        let mut row_values = Vec::with_capacity(value_idx.len());
        for (col, &idx) in input.value_columns.iter().zip(&value_idx) {
            let text = field(&record, idx, row, col)?;
            row_values.push(parse_csv_value(text, row, col)?);
        }
        values.insert(key, row_values);
    }
    Ok(values)
}

fn column_index(headers: &csv::StringRecord, name: &str, role: &str) -> Result<usize, BundleError> {
    headers
        .iter()
        .position(|h| h == name)
        .ok_or_else(|| refuse(format!("{role} column `{name}` is not in the csv header")))
}

fn field<'r>(
    record: &'r csv::StringRecord,
    idx: usize,
    row: usize,
    column: &str,
) -> Result<&'r str, BundleError> {
    record.get(idx).ok_or_else(|| refuse(format!("row {row} has no column `{column}`")))
}

/// The hex window: the cells of the four bounding-box corners, padded by one cell.
fn window_for(layout: &HexLayout, regions: &[Region]) -> Result<AxialWindow, BundleError> {
    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for region in regions {
        for &(x, y) in region.polygons.iter().flatten().flatten() {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    let mut corners = Vec::with_capacity(4);
    for p in [(x0, y0), (x0, y1), (x1, y0), (x1, y1)] {
        corners.push(layout.pick(p).map_err(|e| refuse(format!("shapes bounds: {e}")))?);
    }
    let q_min = corners.iter().map(|c| c.q).min().unwrap_or(0) - 1;
    let q_max = corners.iter().map(|c| c.q).max().unwrap_or(0) + 1;
    let r_min = corners.iter().map(|c| c.r).min().unwrap_or(0) - 1;
    let r_max = corners.iter().map(|c| c.r).max().unwrap_or(0) + 1;
    AxialWindow::new(q_min, q_max, r_min, r_max).map_err(|e| refuse(format!("window: {e}")))
}

/// Rasterises every polygon of `region` into a sorted `(Cell, area)` list.
fn rasterise_region(
    layout: &HexLayout,
    window: &AxialWindow,
    region: &Region,
) -> Result<Vec<(Cell, f64)>, BundleError> {
    let mut areas: BTreeMap<Cell, f64> = BTreeMap::new();
    for polygon in &region.polygons {
        let hits = rasterise(layout, window, polygon)
            .map_err(|e| refuse(format!("feature `{}`: {e}", region.key)))?;
        for (cell, area) in hits {
            *areas.entry(cell).or_insert(0.0) += area;
        }
    }
    Ok(areas.into_iter().collect())
}

/// Applies one region's CSV row across its rasterised `(Cell, area)` overlaps.
fn apply_region_row(
    cells: &mut Cells,
    intensive_acc: &mut BTreeMap<(i64, i64), Vec<(f64, f64)>>,
    region_key: &str,
    areas: &[(Cell, f64)],
    row: &[Option<f64>],
    modes: &[ColumnMode],
) -> Result<(), BundleError> {
    let width = modes.len();
    for (col, (&opt_value, &mode)) in row.iter().zip(modes).enumerate() {
        let Some(value) = opt_value else { continue };
        match mode {
            ColumnMode::ExtensiveSum => {
                let shares = spread(value, areas)
                    .map_err(|e| refuse(format!("feature `{region_key}`: {e}")))?;
                for (cell, share) in shares {
                    let entry = cells.entry((cell.r, cell.q)).or_insert_with(|| vec![None; width]);
                    entry[col] = Some(entry[col].unwrap_or(0.0) + share);
                }
            }
            ColumnMode::IntensiveAreaWeighted => {
                for &(cell, area) in areas {
                    if area > 0.0 {
                        let acc = intensive_acc
                            .entry((cell.r, cell.q))
                            .or_insert_with(|| vec![(0.0, 0.0); width]);
                        acc[col].0 += value * area;
                        acc[col].1 += area;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Divides accumulated `(weighted_num, weight_den)` pairs into final per-cell intensive means.
fn finalize_intensive_cells(
    cells: &mut Cells,
    intensive_acc: BTreeMap<(i64, i64), Vec<(f64, f64)>>,
    modes: &[ColumnMode],
) {
    for (coord, acc) in intensive_acc {
        let Some(entry) = cells.get_mut(&coord) else { continue };
        for (col, &mode) in modes.iter().enumerate() {
            if mode == ColumnMode::IntensiveAreaWeighted && acc[col].1 > 0.0 {
                entry[col] = Some(acc[col].0 / acc[col].1);
            }
        }
    }
}

/// Per-cell aggregation according to each column's [`ColumnMode`].
///
/// - [`ColumnMode::ExtensiveSum`]: a region's value is spread over its own overlap areas, so each
///   matched region with a non-null value contributes its full mass.
/// - [`ColumnMode::IntensiveAreaWeighted`]: accumulates weighted numerator `Σ(v_i * a_{i,c})` and
///   denominator `Σ(a_{i,c})` per cell so intensive rates are never diluted across multi-hex
///   regions.
///
/// Every cell any region reaches gets a row, and a cell is null in a column until a matched region
/// with a non-null value reaches it.
fn build_cells(
    layout: &HexLayout,
    window: &AxialWindow,
    regions: &[Region],
    values: &BTreeMap<String, Vec<Option<f64>>>,
    modes: &[ColumnMode],
) -> Result<Cells, BundleError> {
    let width = modes.len();
    let mut cells: Cells = BTreeMap::new();
    let mut intensive_acc: BTreeMap<(i64, i64), Vec<(f64, f64)>> = BTreeMap::new();
    for region in regions {
        let areas = rasterise_region(layout, window, region)?;
        for (cell, _) in &areas {
            cells.entry((cell.r, cell.q)).or_insert_with(|| vec![None; width]);
        }
        let Some(row) = values.get(&region.key) else { continue };
        if areas.is_empty() {
            return Err(refuse(format!(
                "feature `{}` has a csv row but reaches no cell",
                region.key
            )));
        }
        apply_region_row(&mut cells, &mut intensive_acc, &region.key, &areas, row, modes)?;
    }
    finalize_intensive_cells(&mut cells, intensive_acc, modes);
    Ok(cells)
}

fn regions_batch(regions: &[Region]) -> Result<RecordBatch, BundleError> {
    let (mut keys, mut polys, mut rings, mut xs, mut ys) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for region in regions {
        for (p, polygon) in region.polygons.iter().enumerate() {
            for (r, ring) in polygon.iter().enumerate() {
                for &(x, y) in ring {
                    keys.push(region.key.as_str());
                    polys.push(p as u32);
                    rings.push(r as u32);
                    xs.push(x);
                    ys.push(y);
                }
            }
        }
    }
    batch(
        vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("polygon", DataType::UInt32, false),
            Field::new("ring", DataType::UInt32, false),
            Field::new("x", DataType::Float64, false),
            Field::new("y", DataType::Float64, false),
        ],
        vec![
            Arc::new(StringArray::from(keys)),
            Arc::new(UInt32Array::from(polys)),
            Arc::new(UInt32Array::from(rings)),
            Arc::new(Float64Array::from(xs)),
            Arc::new(Float64Array::from(ys)),
        ],
    )
}

fn cells_batch(cells: &Cells, input: &BuildInput) -> Result<RecordBatch, BundleError> {
    let qs: Vec<i64> = cells.keys().map(|&(_, q)| q).collect();
    let rs: Vec<i64> = cells.keys().map(|&(r, _)| r).collect();
    let mut fields =
        vec![Field::new("q", DataType::Int64, false), Field::new("r", DataType::Int64, false)];
    let mut columns: Vec<ArrayRef> =
        vec![Arc::new(Int64Array::from(qs)), Arc::new(Int64Array::from(rs))];
    for (col, name) in input.value_columns.iter().enumerate() {
        let column: Vec<Option<f64>> = cells.values().map(|row| row[col]).collect();
        fields.push(Field::new(*name, DataType::Float64, true));
        columns.push(Arc::new(Float64Array::from(column)));
    }
    batch(fields, columns)
}

fn values_batch(
    values: &BTreeMap<String, Vec<Option<f64>>>,
    input: &BuildInput,
) -> Result<RecordBatch, BundleError> {
    let keys: Vec<&str> = values.keys().map(String::as_str).collect();
    let mut fields = vec![Field::new("key", DataType::Utf8, false)];
    let mut columns: Vec<ArrayRef> = vec![Arc::new(StringArray::from(keys))];
    for (col, name) in input.value_columns.iter().enumerate() {
        let column: Vec<Option<f64>> = values.values().map(|row| row[col]).collect();
        fields.push(Field::new(*name, DataType::Float64, true));
        columns.push(Arc::new(Float64Array::from(column)));
    }
    batch(fields, columns)
}

fn batch(fields: Vec<Field>, columns: Vec<ArrayRef>) -> Result<RecordBatch, BundleError> {
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .map_err(|e| refuse(format!("parts.batches: {e}")))
}

/// Length of the gzip stream of `bytes` at level 9, with the default header (mtime 0).
fn gzip_len(bytes: &[u8]) -> Result<u64, BundleError> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::new(9));
    enc.write_all(bytes).map_err(|e| refuse(format!("gzip: {e}")))?;
    let out = enc.finish().map_err(|e| refuse(format!("gzip: {e}")))?;
    Ok(out.len() as u64)
}
