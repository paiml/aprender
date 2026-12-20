use super::*;

#[test]
fn ple_gate_val_dims_boundaries() {
    assert!(check_ple_gate_val_dims(2, 2048).is_ok());
    assert!(check_ple_gate_val_dims(0x7FFF_FFFF, 1).is_ok());
    assert!(check_ple_gate_val_dims(1, u32::MAX - 255).is_ok());
    assert!(check_ple_gate_val_dims(0, 64)
        .unwrap_err()
        .contains("c and h must be > 0"));
    assert!(check_ple_gate_val_dims(2, 0)
        .unwrap_err()
        .contains("c and h must be > 0"));
    assert!(check_ple_gate_val_dims(0x8000_0000, 1)
        .unwrap_err()
        .contains("gridDim.x"));
    assert!(check_ple_gate_val_dims(1, u32::MAX - 254)
        .unwrap_err()
        .contains("stride-256"));
    assert!(check_ple_gate_val_dims(65_536, 65_536)
        .unwrap_err()
        .contains("c*h overflow"));
}

#[test]
fn ple_gate_val_lens_boundaries() {
    // seq=3, c=2, h=64 => val_need=192, ch_need=384
    assert!(check_ple_gate_val_lens(384, 384, 192, 384, 2, 64, 3).is_ok());
    assert!(
        check_ple_gate_val_lens(2 * 65_535, 2 * 65_535, 65_535, 2 * 65_535, 2, 1, 65_535).is_ok()
    );

    assert!(check_ple_gate_val_lens(384, 384, 192, 384, 2, 64, 0)
        .unwrap_err()
        .contains("1..=65535"));
    assert!(check_ple_gate_val_lens(384, 384, 192, 384, 2, 64, 65_536)
        .unwrap_err()
        .contains("1..=65535"));
    assert!(check_ple_gate_val_lens(383, 384, 192, 384, 2, 64, 3)
        .unwrap_err()
        .contains("key_len=383"));
    assert!(check_ple_gate_val_lens(384, 385, 192, 384, 2, 64, 3)
        .unwrap_err()
        .contains("qry_len=385"));
    assert!(check_ple_gate_val_lens(384, 384, 191, 384, 2, 64, 3)
        .unwrap_err()
        .contains("val_len=191"));
    assert!(check_ple_gate_val_lens(384, 384, 192, 383, 2, 64, 3)
        .unwrap_err()
        .contains("gv_len=383"));
}
