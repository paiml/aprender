use super::*;
use crate::spatial::Quat;

#[test]
fn spatial_mat_add_sub_and_transform_symmetry() {
    let mut diag = SpatialMat::ZERO;
    for i in 0..6 {
        diag.data[i][i] = (i + 1) as f64;
    }
    let doubled = diag.add(&diag);
    assert_eq!(doubled.sub(&diag), diag);

    let x = Xform {
        pos: [0.3, -0.5, 0.8],
        quat: Quat::from_axis_angle([1.0, 1.0, 0.0], 0.7).expect("quat"),
    };
    let transformed = SpatialMat::transform_inertia(&x, &diag);
    for r in 0..6 {
        for c in 0..6 {
            assert!(
                (transformed.data[r][c] - transformed.data[c][r]).abs() < 1e-12,
                "transformed spatial inertia not symmetric at ({r},{c})"
            );
        }
    }
}
