use super::*;

#[test]
fn xform_power_invariance() {
    let x = Xform {
        pos: [0.4, -0.7, 1.2],
        quat: Quat::from_axis_angle([0.0, 1.0, 1.0], 0.85).expect("valid quat"),
    };
    let v_b = SpatialVec {
        ang: [0.3, -0.5, 1.1],
        lin: [-0.2, 0.8, 0.4],
    };
    let f_b = SpatialVec {
        ang: [1.5, -0.4, 0.9],
        lin: [2.0, 1.0, -3.0],
    };
    let v_a = x.transform_motion(v_b);
    let f_a = x.transform_force(f_b);
    assert!((v_a.dot(f_a) - v_b.dot(f_b)).abs() < 1e-12);

    let v_b_rt = x.inv_transform_motion(v_a);
    let f_b_rt = x.inv_transform_force(f_a);
    for i in 0..3 {
        assert!((v_b_rt.ang[i] - v_b.ang[i]).abs() < 1e-12);
        assert!((v_b_rt.lin[i] - v_b.lin[i]).abs() < 1e-12);
        assert!((f_b_rt.ang[i] - f_b.ang[i]).abs() < 1e-12);
        assert!((f_b_rt.lin[i] - f_b.lin[i]).abs() < 1e-12);
    }
}

#[test]
fn xform_deep_composition_preserves_unit_quat_norm() {
    let step = Xform {
        pos: [0.1, -0.2, 0.05],
        quat: Quat::from_axis_angle([1.0, 2.0, 3.0], 0.13).expect("valid quat"),
    };
    let mut acc = Xform::IDENTITY;
    for _ in 0..500 {
        acc = acc.compose(&step);
    }
    let q = acc.quat;
    let norm = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    assert!((norm - 1.0).abs() < 1e-12);

    let roundtrip = acc.compose(&acc.inverse());
    for i in 0..3 {
        assert!(roundtrip.pos[i].abs() < 1e-10);
    }
    assert!((roundtrip.quat.w.abs() - 1.0).abs() < 1e-12);
}

#[test]
fn spatial_cross_duality() {
    let v1 = SpatialVec {
        ang: [0.2, -0.6, 0.9],
        lin: [1.1, 0.4, -0.7],
    };
    let v2 = SpatialVec {
        ang: [-0.5, 0.3, 0.8],
        lin: [0.2, -1.2, 0.5],
    };
    let f = SpatialVec {
        ang: [0.9, 1.3, -0.4],
        lin: [-0.8, 0.7, 2.2],
    };
    let lhs = v1.cross_force(f).dot(v2);
    let rhs = -f.dot(v1.cross_motion(v2));
    assert!((lhs - rhs).abs() < 1e-12);
}
