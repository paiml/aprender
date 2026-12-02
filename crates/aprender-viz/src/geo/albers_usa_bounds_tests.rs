//! Pins the sub-region bounds stated in the `AlbersUsa` doc comment. Each bound is measured by
//! sampling the lon/lat box of one sub-region on a grid that includes all four edges and corners.

use super::projection::{AlbersUsa, Projection, US_SUB_REGION_BOXES};

/// Grid intervals per box side; the grid includes all four edges and all four corners.
const SAMPLES: u32 = 400;

/// Documented bounds `[x_min, x_max, y_min, y_max]` per sub-region, in units of R, outward-rounded
/// to 3 decimals. Order matches `US_SUB_REGION_BOXES`: contiguous, Alaska, Hawaii.
const DOC_BOUNDS: [[f64; 4]; 3] = [
    [-0.463, 0.478, -0.236, 0.273],
    [-0.962, -0.805, -0.444, -0.307],
    [-0.667, -0.550, -0.533, -0.445],
];

/// A documented bound may sit at most this far (in units of R) beyond the sampled extent.
const TIGHT: f64 = 0.001;

/// Sampled `[x_min, x_max, y_min, y_max]` of the plane image of one sub-region box, in units of R.
fn sampled_extent(usa: &AlbersUsa, region: usize) -> [f64; 4] {
    let [lon_min, lon_max, lat_min, lat_max] = US_SUB_REGION_BOXES[region];
    let mut e = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
    for i in 0..=SAMPLES {
        for j in 0..=SAMPLES {
            let lon = lon_min + (lon_max - lon_min) * f64::from(i) / f64::from(SAMPLES);
            let lat = lat_min + (lat_max - lat_min) * f64::from(j) / f64::from(SAMPLES);
            let (x, y) = usa.forward(lon, lat).expect("inside the box");
            e[0] = e[0].min(x);
            e[1] = e[1].max(x);
            e[2] = e[2].min(y);
            e[3] = e[3].max(y);
        }
    }
    e
}

#[test]
fn albers_usa_inset_bounds_match_doc() {
    // Every sampled extent lies inside its documented bound (the sample is an inner estimate of
    // the true extent, so this is necessary for the bound to contain the image) and within
    // TIGHT of it (so the bound cannot be silently loosened).
    let usa = AlbersUsa::new(1.0).expect("valid");
    let mut failures = Vec::new();
    for (region, doc) in DOC_BOUNDS.iter().enumerate() {
        let m = sampled_extent(&usa, region);
        let checks = [
            ("x_min", m[0], doc[0], m[0] >= doc[0] && m[0] - doc[0] < TIGHT),
            ("x_max", m[1], doc[1], m[1] <= doc[1] && doc[1] - m[1] < TIGHT),
            ("y_min", m[2], doc[2], m[2] >= doc[2] && m[2] - doc[2] < TIGHT),
            ("y_max", m[3], doc[3], m[3] <= doc[3] && doc[3] - m[3] < TIGHT),
        ];
        for (name, measured, bound, ok) in checks {
            if !ok {
                failures
                    .push(format!("region {region} {name}: measured {measured:.5}, doc {bound}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}
