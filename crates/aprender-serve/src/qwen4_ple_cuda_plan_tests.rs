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

#[test]
fn classify_cuda_init_separates_no_device_from_driver_and_context_errors() {
    let mut called = false;
    let zero_dev = classify_cuda_init(
        Ok(0),
        |_: &&str| false,
        || -> Result<u32, &str> {
            called = true;
            Ok(1)
        },
    );
    assert_eq!(zero_dev, Ok(None));
    assert!(!called, "init must not run when device_count == 0");

    let no_drv = classify_cuda_init(
        Err("no libcuda"),
        |e: &&str| *e == "no libcuda",
        || -> Result<u32, &str> {
            called = true;
            Ok(1)
        },
    );
    assert_eq!(no_drv, Ok(None));
    assert!(!called, "init must not run on CudaNotAvailable");

    let drv_err = classify_cuda_init(
        Err("CUDA_ERROR_INVALID_VALUE"),
        |e: &&str| *e == "no libcuda",
        || -> Result<u32, &str> { Ok(1) },
    );
    assert_eq!(
        drv_err,
        Err("PLE CUDA device_count: CUDA_ERROR_INVALID_VALUE".to_string())
    );

    let oom = classify_cuda_init(
        Ok(1),
        |_: &&str| false,
        || -> Result<u32, &str> { Err("CUDA_ERROR_OUT_OF_MEMORY") },
    );
    assert_eq!(
        oom,
        Err("PLE CUDA context: CUDA_ERROR_OUT_OF_MEMORY".to_string())
    );

    let ok = classify_cuda_init(Ok(1), |_: &&str| false, || -> Result<u32, &str> { Ok(7) });
    assert_eq!(ok, Ok(Some(7)));
}

#[test]
fn check_ple_conv1d_dims_enforces_kernel_invariants() {
    assert!(check_ple_conv1d_dims(4096, 4, 2).is_ok());
    assert!(check_ple_conv1d_dims(1, 1, 1).is_ok());
    assert!(check_ple_conv1d_dims(u32::MAX, 1, u32::MAX).is_ok());
    assert!(check_ple_conv1d_dims(65535, 65537, 1).is_ok());
    assert!(check_ple_conv1d_dims(1, 65536, 65537).is_ok());

    assert_eq!(
        check_ple_conv1d_dims(0, 4, 2).unwrap_err(),
        "PLE conv1d ch, k, dil must be > 0"
    );
    assert_eq!(
        check_ple_conv1d_dims(4096, 0, 2).unwrap_err(),
        "PLE conv1d ch, k, dil must be > 0"
    );
    assert_eq!(
        check_ple_conv1d_dims(4096, 4, 0).unwrap_err(),
        "PLE conv1d ch, k, dil must be > 0"
    );
    assert!(check_ple_conv1d_dims(65536, 65536, 1)
        .unwrap_err()
        .contains("ch*k overflow"));
    assert!(check_ple_conv1d_dims(1, 65537, 65536)
        .unwrap_err()
        .contains("(k-1)*dil overflow"));
}

#[test]
fn check_ple_conv1d_lens_enforces_exact_buffer_sizes_and_seq_cap() {
    // ch=8, k=4, dil=2, seq=3 -> hist=(4-1)*2=6, ext_rows=9 -> ext=72, cw=32, out=24
    assert!(check_ple_conv1d_lens(72, 32, 24, 24, 24, 8, 4, 2, 3).is_ok());
    assert!(check_ple_conv1d_lens(65535, 1, 65535, 65535, 65535, 1, 1, 1, 65535).is_ok());

    assert!(check_ple_conv1d_lens(72, 32, 24, 24, 24, 8, 4, 2, 0)
        .unwrap_err()
        .contains("1..=65535"));
    assert!(check_ple_conv1d_lens(72, 32, 24, 24, 24, 8, 4, 2, 65_536)
        .unwrap_err()
        .contains("1..=65535"));
    assert!(check_ple_conv1d_lens(71, 32, 24, 24, 24, 8, 4, 2, 3)
        .unwrap_err()
        .contains("ext_len=71 != expected 72"));
    assert!(check_ple_conv1d_lens(72, 31, 24, 24, 24, 8, 4, 2, 3)
        .unwrap_err()
        .contains("conv_w_len=31 != expected 32"));
    assert!(check_ple_conv1d_lens(72, 32, 23, 24, 24, 8, 4, 2, 3)
        .unwrap_err()
        .contains("hid_len=23 != expected 24"));
    assert!(check_ple_conv1d_lens(72, 32, 24, 23, 24, 8, 4, 2, 3)
        .unwrap_err()
        .contains("gv_len=23 != expected 24"));
    assert!(check_ple_conv1d_lens(72, 32, 24, 24, 23, 8, 4, 2, 3)
        .unwrap_err()
        .contains("out_len=23 != expected 24"));
}
