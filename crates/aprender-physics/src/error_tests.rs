use super::*;

#[test]
fn error_display_formats() {
    let e = PhysicsError::UnsupportedXml {
        format: "MJCF",
        detail: "mesh".to_string(),
    };
    assert_eq!(e.to_string(), "unsupported MJCF feature: mesh");
    assert!(PhysicsError::NonFinite("x".to_string())
        .to_string()
        .contains("non-finite"));
    assert!(PhysicsError::InvalidConfig("bad".to_string())
        .to_string()
        .contains("invalid physics configuration"));
    assert!(PhysicsError::DimensionMismatch("len".to_string())
        .to_string()
        .contains("dimension mismatch"));
    assert!(PhysicsError::SingularMatrix("zero".to_string())
        .to_string()
        .contains("singular"));
    assert!(PhysicsError::InvalidXml("eof".to_string())
        .to_string()
        .contains("invalid XML"));
    assert!(PhysicsError::UnknownName("foo".to_string())
        .to_string()
        .contains("unknown name"));
}

#[test]
fn check_finite_rejects_nan_and_inf() {
    assert!(check_finite(1.0, "a").is_ok());
    assert!(matches!(
        check_finite(f64::NAN, "a"),
        Err(PhysicsError::NonFinite(_))
    ));
    assert!(matches!(
        check_finite(f64::INFINITY, "a"),
        Err(PhysicsError::NonFinite(_))
    ));
    assert!(matches!(
        check_finite_slice(&[0.0, f64::NEG_INFINITY], "v"),
        Err(PhysicsError::NonFinite(_))
    ));
}
