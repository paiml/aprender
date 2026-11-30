//! Contract tests for `aprender-viz-map-camera-v1` (APR-MAP-001 MAP-5, epic #7507, issue #7508).
//!
//! The contract's `enforcement` block names `contract_tests::FALSIFY-MAP-CAM-001/002/003`. Each
//! test here implements the `test` text of the matching falsification entry, and takes its
//! expected values from APR-MAP-001 row MAP-5 rather than from the code under test.

use super::{tier_for_radius, Camera2D, FlyTo, LodTier};
use proptest::prelude::*;

/// Tolerance for "within the MAP-5 epsilon". Row MAP-5 says "within a stated epsilon" and gives
/// no numeric value. This constant is PROVISIONAL and must be replaced by the stated value
/// (open question on PMAT-7526).
const MAP5_EPSILON: f64 = 1e-9;

/// Offset used for "a small value just below / above" a level-of-detail boundary, in pixels.
const SMALL_PX: f64 = 1e-6;

/// True when `a` and `b` agree within `MAP5_EPSILON` relative to `magnitude`.
fn within(a: f64, b: f64, magnitude: f64) -> bool {
    (a - b).abs() <= MAP5_EPSILON * (1.0 + magnitude.abs())
}

/// Component-wise `within` for a point.
fn point_within(a: (f64, f64), b: (f64, f64), magnitude: f64) -> bool {
    within(a.0, b.0, magnitude) && within(a.1, b.1, magnitude)
}

/// Largest absolute coordinate among the given points.
fn max_abs(points: &[(f64, f64)]) -> f64 {
    points
        .iter()
        .flat_map(|p| [p.0.abs(), p.1.abs()])
        .fold(0.0, f64::max)
}

proptest! {
    /// FALSIFY-MAP-CAM-001: zooming about an anchor keeps the world point under that anchor and
    /// reaches the requested scale. Anchors are drawn over the whole viewport, so anchors away
    /// from the centre are covered.
    #[test]
    fn falsify_map_cam_001_anchored_zoom_keeps_anchor_world_point_and_reaches_scale(
        cx in -1e4f64..1e4,
        cy in -1e4f64..1e4,
        scale in 1e-3f64..1e3,
        vw in 1.0f64..2000.0,
        vh in 1.0f64..2000.0,
        ax in 0.0f64..1.0,
        ay in 0.0f64..1.0,
        target in 1e-3f64..1e3,
    ) {
        let mut cam = Camera2D::new((cx, cy), scale, (vw, vh)).expect("valid camera");
        let anchor = (ax * vw, ay * vh);
        let before = cam.world_at(anchor);
        cam.zoom_about(anchor, target).expect("valid anchored zoom");
        let after = cam.world_at(anchor);
        let magnitude = max_abs(&[before, after, (cx, cy)]);
        prop_assert!(
            point_within(before, after, magnitude),
            "world point under anchor {anchor:?} moved: {before:?} -> {after:?}"
        );
        prop_assert_eq!(cam.scale(), target);
    }
}

/// FALSIFY-MAP-CAM-002: `flyTo` starts exactly at the camera it was called from and ends at the
/// target centre and target scale. Fixture test on committed start and target cameras.
#[test]
fn falsify_map_cam_002_fly_to_endpoints_fixture() {
    let viewport = (800.0, 600.0);
    let start = Camera2D::new((-300.0, 75.5), 2.0, viewport).expect("valid start");
    let target = Camera2D::new((120.5, -40.25), 16.0, viewport).expect("valid target");
    let fly = FlyTo::new(start, target).expect("shared viewport");

    // p(0) is the start camera, exactly.
    assert_eq!(fly.at(0.0), Ok(start));

    // p(1) has the target centre and scale within the MAP-5 epsilon.
    let end = fly.at(1.0).expect("t = 1 is in range");
    let magnitude = max_abs(&[target.centre(), start.centre()]);
    assert!(
        point_within(end.centre(), target.centre(), magnitude),
        "p(1) centre {:?} != target centre {:?}",
        end.centre(),
        target.centre()
    );
    assert!(
        within(end.scale(), target.scale(), target.scale()),
        "p(1) scale {} != target scale {}",
        end.scale(),
        target.scale()
    );
}

/// FALSIFY-MAP-CAM-003: each level-of-detail boundary selects the tier row MAP-5 states on both
/// sides and at the boundary. Row MAP-5 gives the tiers as "under 10, under 22, under 44, 44 and
/// over" hex radius in pixels, so the boundaries are 10, 22 and 44 px.
#[test]
fn falsify_map_cam_003_lod_boundaries_select_stated_tiers() {
    // (boundary px, tier just below, tier at the boundary, tier just above)
    let table = [
        (10.0, LodTier::Far, LodTier::Mid, LodTier::Mid),
        (22.0, LodTier::Mid, LodTier::Near, LodTier::Near),
        (44.0, LodTier::Near, LodTier::Close, LodTier::Close),
    ];
    for (boundary, below, at, above) in table {
        assert_eq!(
            tier_for_radius(boundary - SMALL_PX),
            Ok(below),
            "just below {boundary} px"
        );
        assert_eq!(tier_for_radius(boundary), Ok(at), "at {boundary} px");
        assert_eq!(
            tier_for_radius(boundary + SMALL_PX),
            Ok(above),
            "just above {boundary} px"
        );
    }
}

/// FALSIFY-MAP-CAM-003 (monotone part): the tier is non-decreasing over the covered range and
/// reaches the finest tier.
#[test]
fn falsify_map_cam_003_lod_tier_is_non_decreasing() {
    let mut prev = tier_for_radius(0.005).expect("positive radius");
    assert_eq!(prev, LodTier::Far);
    for i in 1..=20_000_u32 {
        let r = f64::from(i) * 0.005;
        let tier = tier_for_radius(r).expect("positive radius");
        assert!(
            tier >= prev,
            "tier fell at r = {r} px: {prev:?} -> {tier:?}"
        );
        prev = tier;
    }
    assert_eq!(prev, LodTier::Close);
}
