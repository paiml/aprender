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

#[test]
fn ple_cuda_seq_needs_cpu_fallback_pins_65535_and_65536_boundary() {
    assert!(!ple_cuda_seq_needs_cpu_fallback(0));
    assert!(!ple_cuda_seq_needs_cpu_fallback(1));
    assert!(!ple_cuda_seq_needs_cpu_fallback(65_535));
    assert!(ple_cuda_seq_needs_cpu_fallback(65_536));
    assert!(ple_cuda_seq_needs_cpu_fallback(usize::MAX));
}

#[test]
fn ple_gguf_step_falls_back_cleanly_at_seq_65536() {
    use crate::gguf::{
        qwen4_split_reader::Qwen4SplitReader, qwen4exp_load::ENGRAM_TENSOR, GGUF_TYPE_F32,
    };
    use crate::qwen4_exp_embed::NgramConfig;
    use crate::qwen4_ple_gguf::{PleGgufState, PleGgufWeights};
    use crate::qwen4_qmat::QMat;

    let (rows, rw, e) = (8usize, 4usize, 4usize);
    let cfg = NgramConfig {
        vocab_size: 8,
        ngram_size: 2,
        heads_per_ngram: 1,
        ngram_vocab_size_base: 4,
        seed: 7,
        eos_token_id: 0,
        embed_dim: e,
        ple_layer_index: 0,
    };
    let table_bytes: Vec<u8> = (0..rows * rw)
        .flat_map(|i| ((i as f32) * 0.05).to_le_bytes())
        .collect();
    let mut b = b"GGUF".to_vec();
    let ps = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(3u64.to_le_bytes());
    for (k, v) in [
        ("split.no", 0u32),
        ("split.count", 1),
        ("split.tensors.count", 1),
    ] {
        ps(&mut b, k);
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    ps(&mut b, ENGRAM_TENSOR);
    b.extend(2u32.to_le_bytes());
    b.extend((rw as u64).to_le_bytes());
    b.extend((rows as u64).to_le_bytes());
    b.extend(GGUF_TYPE_F32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let st_off = b.len().div_ceil(32) * 32;
    b.resize(st_off, 0);
    b.extend(&table_bytes);

    let dir = std::env::temp_dir().join(format!("qwen4-ple-seq65536-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let p0 = dir.join("s0.gguf");
    std::fs::write(&p0, &b).unwrap();
    let r = Qwen4SplitReader::open(&[&p0]).unwrap();

    let proj_bytes: Vec<u8> = [0.25f32, -0.1, 0.2, 0.15]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let qm = |n| QMat::new(n, GGUF_TYPE_F32, &[1u64, e as u64], &proj_bytes).unwrap();
    let n1 = [1.0f32];
    let cw = [0.5f32];
    let w = PleGgufWeights {
        ngram: &cfg,
        shape: (1, 1, 1),
        eps: 1e-6,
        projs: [qm("k"), qm("v")],
        norms: [&n1, &n1, &n1],
        conv_w: &cw,
    };
    let mut state = PleGgufState::new(&cfg, 1, 1, 1, 1e-6).unwrap();
    let ids = vec![1i64; 65_536];
    let hid = vec![0.25f32; 65_536];
    let out = state
        .step(&r, &w, &hid, &ids)
        .expect("seq=65536 must succeed via clean CPU fallback under both default and cuda");
    assert_eq!(out.len(), 65_536);
    assert!(out.iter().all(|v| v.is_finite()));
    let _ = std::fs::remove_dir_all(&dir);
}
