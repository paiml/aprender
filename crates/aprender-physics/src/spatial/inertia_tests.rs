use super::*;

#[test]
fn capsule_zero_length_matches_sphere() {
    let s = SpatialInertia::from_sphere(2.5, 0.3).expect("sphere");
    let c = SpatialInertia::from_capsule(2.5, 0.3, 0.0).expect("capsule");
    for i in 0..3 {
        for j in 0..3 {
            assert!((s.inertia[i][j] - c.inertia[i][j]).abs() < 1e-12);
        }
    }
}

#[test]
fn inertia_rejects_negative_mass_and_bad_dims() {
    assert!(matches!(
        SpatialInertia::new(-1.0, [0.0; 3], [[0.0; 3]; 3]),
        Err(PhysicsError::InvalidConfig(_))
    ));
    assert!(matches!(
        SpatialInertia::from_sphere(1.0, 0.0),
        Err(PhysicsError::InvalidConfig(_))
    ));
    assert!(matches!(
        SpatialInertia::from_box(1.0, [1.0, -0.5, 1.0]),
        Err(PhysicsError::InvalidConfig(_))
    ));
    assert!(matches!(
        SpatialInertia::from_cylinder(1.0, 0.2, 0.0),
        Err(PhysicsError::InvalidConfig(_))
    ));
}

#[test]
fn to_spatial_mat_parallel_axis_is_symmetric() {
    let si = SpatialInertia::new(
        2.0,
        [0.1, -0.2, 0.3],
        [[0.05, 0.0, 0.0], [0.0, 0.06, 0.0], [0.0, 0.0, 0.07]],
    )
    .expect("inertia");
    let sm = si.to_spatial_mat();
    for r in 0..6 {
        for c in 0..6 {
            assert!((sm.data[r][c] - sm.data[c][r]).abs() < 1e-12);
        }
    }
}
