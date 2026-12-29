use super::*;
use crate::autograd::Tensor;
use std::collections::HashMap;

fn make_model(entries: &[(&str, Vec<f32>)]) -> Model {
    let mut model = HashMap::new();
    for (name, vals) in entries {
        model.insert((*name).to_string(), Tensor::from_vec(vals.clone(), false));
    }
    model
}

#[test]
fn test_splitmix64_determinism_and_ranges() {
    let mut a = SplitMix64::new(42);
    let mut b = SplitMix64::new(42);
    for _ in 0..64 {
        assert_eq!(a.next_u64(), b.next_u64());
        let f32_a = a.next_f32();
        let f32_b = b.next_f32();
        assert_eq!(f32_a.to_bits(), f32_b.to_bits());
        assert!((0.0..1.0).contains(&f32_a));

        let f64_a = a.next_f64();
        let f64_b = b.next_f64();
        assert_eq!(f64_a.to_bits(), f64_b.to_bits());
        assert!((0.0..1.0).contains(&f64_a));

        let z_a = a.next_normal();
        let z_b = b.next_normal();
        assert_eq!(z_a.to_bits(), z_b.to_bits());
        assert!(z_a.is_finite());
    }
}

#[test]
fn test_validate_models_exact_sorted_and_rejections() {
    let base = make_model(&[("b", vec![1.0]), ("a", vec![2.0, 3.0])]);
    let m1 = make_model(&[("a", vec![4.0, 5.0]), ("b", vec![6.0])]);

    let names = validate_models_exact(&[m1.clone()], Some(&base)).expect("valid models");
    assert_eq!(names, vec!["a".to_string(), "b".to_string()]);

    // Empty models slice
    assert!(matches!(
        validate_models_exact(&[], None),
        Err(MergeError::InsufficientModels { min: 1, got: 0 })
    ));

    // Empty parameter map
    let empty = HashMap::new();
    assert!(matches!(validate_models_exact(&[empty], None), Err(MergeError::InvalidConfig(_))));

    // Extra parameter
    let extra = make_model(&[("a", vec![1.0, 2.0]), ("b", vec![3.0]), ("c", vec![0.0])]);
    assert!(matches!(
        validate_models_exact(&[extra], Some(&base)),
        Err(MergeError::IncompatibleArchitectures(_))
    ));

    // Shape mismatch
    let bad_shape = make_model(&[("a", vec![1.0]), ("b", vec![3.0])]);
    assert!(matches!(
        validate_models_exact(&[bad_shape], Some(&base)),
        Err(MergeError::ShapeMismatch(_))
    ));

    // Non-finite in base
    let inf_base = make_model(&[("a", vec![f32::INFINITY, 1.0]), ("b", vec![1.0])]);
    assert!(matches!(
        validate_models_exact(&[m1], Some(&inf_base)),
        Err(MergeError::InvalidConfig(_))
    ));
}
