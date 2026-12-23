use super::*;

/// `run` has no teacher or student to load: it must not train stand-ins.
#[test]
fn run_refuses_instead_of_training_fixtures() {
    let dir = tempfile::tempdir().expect("tempdir");
    let header = br#"{"w":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0; 8]);
    let model = dir.path().join("m.safetensors");
    std::fs::write(&model, bytes).expect("write model");
    let model = model.display().to_string();
    let mut config = DistillConfig::minimal(&model, &model);
    config.output.dir = dir.path().join("out");
    let result = run(&config);
    let err = result
        .expect_err("fixtures must not be trained")
        .to_string();
    assert!(err.contains("--backend cuda"), "{err}");
    assert!(!config.output.dir.exists());
}

/// SafeTensors headers are not required to be 4-byte padded: an odd header
/// leaves `tensor.data()` unaligned, which previously panicked (rc=101) in
/// `bytemuck::cast_slice` for F32, F16, and BF16 tensors.
#[test]
fn load_safetensors_weights_decodes_unpadded_f32_f16_and_bf16() {
    let dir = tempfile::tempdir().expect("tempdir");

    // F32 with odd-length header (57 bytes => payload starts at byte 65)
    let f32_vals: [f32; 4] = [1.5, -2.25, 3.0, 0.5];
    let f32_header = br#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    assert_eq!(f32_header.len() % 2, 1, "header must be odd-length");
    let mut f32_bytes = (f32_header.len() as u64).to_le_bytes().to_vec();
    f32_bytes.extend_from_slice(f32_header);
    for v in f32_vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let f32_path = dir.path().join("unaligned_f32.safetensors");
    std::fs::write(&f32_path, f32_bytes).expect("write f32");
    let (w, s) = load_safetensors_weights(&f32_path).expect("load unaligned f32");
    assert_eq!(w["a"], f32_vals);
    assert_eq!(s["a"], vec![2, 2]);

    // F16 with odd-length header (57 bytes => payload starts at byte 65)
    let f16_vals: [f32; 2] = [1.0, -2.5];
    let f16_header = br#"{"ab":{"dtype":"F16","shape":[1,2],"data_offsets":[0,4]}}"#;
    assert_eq!(f16_header.len() % 2, 1, "header must be odd-length");
    let mut f16_bytes = (f16_header.len() as u64).to_le_bytes().to_vec();
    f16_bytes.extend_from_slice(f16_header);
    for v in f16_vals {
        f16_bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    let f16_path = dir.path().join("unaligned_f16.safetensors");
    std::fs::write(&f16_path, f16_bytes).expect("write f16");
    let (w, s) = load_safetensors_weights(&f16_path).expect("load unaligned f16");
    assert_eq!(w["ab"], f16_vals);
    assert_eq!(s["ab"], vec![1, 2]);

    // BF16 with odd-length header (57 bytes => payload starts at byte 65)
    let bf16_vals: [f32; 2] = [1.5, -4.0];
    let bf16_header = br#"{"a":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}}"#;
    assert_eq!(bf16_header.len() % 2, 1, "header must be odd-length");
    let mut bf16_bytes = (bf16_header.len() as u64).to_le_bytes().to_vec();
    bf16_bytes.extend_from_slice(bf16_header);
    for v in bf16_vals {
        bf16_bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    let bf16_path = dir.path().join("unaligned_bf16.safetensors");
    std::fs::write(&bf16_path, bf16_bytes).expect("write bf16");
    let (w, s) = load_safetensors_weights(&bf16_path).expect("load unaligned bf16");
    assert_eq!(w["a"], bf16_vals);
    assert_eq!(s["a"], vec![1, 2]);
}
