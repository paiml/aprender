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
    let d = |ch, k, dil| PleConv1dDims { ch, k, dil };
    assert!(check_ple_conv1d_dims(d(4096, 4, 2)).is_ok());
    assert!(check_ple_conv1d_dims(d(1, 1, 1)).is_ok());
    assert!(check_ple_conv1d_dims(d(u32::MAX, 1, u32::MAX)).is_ok());
    assert!(check_ple_conv1d_dims(d(65535, 65537, 1)).is_ok());
    assert!(check_ple_conv1d_dims(d(1, 65536, 65537)).is_ok());

    assert_eq!(
        check_ple_conv1d_dims(d(0, 4, 2)).unwrap_err(),
        "PLE conv1d ch, k, dil must be > 0"
    );
    assert_eq!(
        check_ple_conv1d_dims(d(4096, 0, 2)).unwrap_err(),
        "PLE conv1d ch, k, dil must be > 0"
    );
    assert_eq!(
        check_ple_conv1d_dims(d(4096, 4, 0)).unwrap_err(),
        "PLE conv1d ch, k, dil must be > 0"
    );
    assert!(check_ple_conv1d_dims(d(65536, 65536, 1))
        .unwrap_err()
        .contains("ch*k overflow"));
    assert!(check_ple_conv1d_dims(d(1, 65537, 65536))
        .unwrap_err()
        .contains("(k-1)*dil overflow"));
}

#[test]
fn check_ple_conv1d_lens_enforces_exact_buffer_sizes_and_seq_cap() {
    let d8 = PleConv1dDims {
        ch: 8,
        k: 4,
        dil: 2,
    };
    let d1 = PleConv1dDims {
        ch: 1,
        k: 1,
        dil: 1,
    };
    // ch=8, k=4, dil=2, seq=3 -> hist=(4-1)*2=6, ext_rows=9 -> ext=72, cw=32, out=24
    assert!(check_ple_conv1d_lens(72, 32, 24, 24, 24, d8, 3).is_ok());
    assert!(check_ple_conv1d_lens(65535, 1, 65535, 65535, 65535, d1, 65535).is_ok());

    assert!(check_ple_conv1d_lens(72, 32, 24, 24, 24, d8, 0)
        .unwrap_err()
        .contains("1..=65535"));
    assert!(check_ple_conv1d_lens(72, 32, 24, 24, 24, d8, 65_536)
        .unwrap_err()
        .contains("1..=65535"));
    assert!(check_ple_conv1d_lens(71, 32, 24, 24, 24, d8, 3)
        .unwrap_err()
        .contains("ext_len=71 != expected 72"));
    assert!(check_ple_conv1d_lens(72, 31, 24, 24, 24, d8, 3)
        .unwrap_err()
        .contains("conv_w_len=31 != expected 32"));
    assert!(check_ple_conv1d_lens(72, 32, 23, 24, 24, d8, 3)
        .unwrap_err()
        .contains("hid_len=23 != expected 24"));
    assert!(check_ple_conv1d_lens(72, 32, 24, 23, 24, d8, 3)
        .unwrap_err()
        .contains("gv_len=23 != expected 24"));
    assert!(check_ple_conv1d_lens(72, 32, 24, 24, 23, d8, 3)
        .unwrap_err()
        .contains("out_len=23 != expected 24"));
}

#[test]
fn dilated_conv1d_cpu_exact_numeric_k5_dil3_and_production_ch4096_k4_dil2() {
    use crate::qwen4_ple_gguf::dilated_conv1d_cpu;

    // 1. Asymmetric (ch=4, k=5, dil=3, seq=3): kills dil drop, hist=(k-1)*dil -> (k-1),
    // conv_w[ci*k+j] transpose, k/dil swap, and hid/gv/silu drop.
    let (ch, k, dil, seq) = (4usize, 5usize, 3usize, 3usize);
    let hist = (k - 1) * dil; // 12
    let ext: Vec<f32> = (0..(hist + seq) * ch)
        .map(|i| (((i * 19 + 7) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let cw: Vec<f32> = (0..ch * k)
        .map(|i| (((i * 13 + 3) % 17) as f32 - 8.0) * 0.1)
        .collect();
    let hid: Vec<f32> = (0..seq * ch)
        .map(|i| (((i * 5 + 1) % 11) as f32 - 5.0) * 0.07)
        .collect();
    let gv: Vec<f32> = (0..seq * ch)
        .map(|i| (((i * 7 + 2) % 13) as f32 - 6.0) * 0.04)
        .collect();
    assert!(check_ple_conv1d_lens(
        ext.len(),
        cw.len(),
        hid.len(),
        gv.len(),
        seq * ch,
        PleConv1dDims {
            ch: ch as u32,
            k: k as u32,
            dil: dil as u32,
        },
        seq as u32
    )
    .is_ok());

    let inp = PleConv1dHostInputs {
        ext: &ext,
        conv_w: &cw,
        hid: &hid,
        gv: &gv,
        ch,
        k,
        dil,
        seq,
    };
    let got = dilated_conv1d_cpu(&inp);
    assert_eq!(got.len(), seq * ch);
    for t in 0..seq {
        for ci in 0..ch {
            let mut acc = 0.0f32;
            for j in 0..k {
                // Exact causal tap row: t + j * dil
                acc += cw[ci * k + j] * ext[(t + j * dil) * ch + ci];
            }
            let silu = acc / (1.0 + (-acc).exp());
            let want = hid[t * ch + ci] + gv[t * ch + ci] + silu;
            assert!(
                (got[t * ch + ci] - want).abs() < 1e-6,
                "k5/dil3 t={t} ci={ci}: got={} want={want}",
                got[t * ch + ci]
            );
        }
    }
    // Pin a concrete closed-form impulse value at t=0, ci=0 (k=5, dil=3, hist=12):
    // single impulse at ext[row=9, ci=0]=2.0 (j=3 -> t+3*3=9), cw[0*5+3]=0.5 -> acc=1.0 -> silu(1.0)=1/(1+e^-1)
    let mut imp_ext = vec![0.0f32; (hist + 1) * ch];
    imp_ext[9 * ch] = 2.0;
    let mut imp_cw = vec![0.0f32; ch * k];
    imp_cw[3] = 0.5;
    let imp_inp = PleConv1dHostInputs {
        ext: &imp_ext,
        conv_w: &imp_cw,
        hid: &[1.25; 4],
        gv: &[0.5; 4],
        ch,
        k,
        dil,
        seq: 1,
    };
    let imp_out = dilated_conv1d_cpu(&imp_inp);
    let expected_imp0 = 1.25 + 0.5 + 1.0f32 / (1.0 + (-1.0f32).exp());
    assert!(
        (imp_out[0] - expected_imp0).abs() < 1e-6,
        "impulse got={} want={expected_imp0}",
        imp_out[0]
    );
    assert!((imp_out[1] - 1.75).abs() < 1e-6);

    // 2. Production Qwen4-35B-A3B shape (ch=4096, k=4, dil=2, seq=2) in default CI.
    let (pch, pk, pdil, pseq) = (4096usize, 4usize, 2usize, 2usize);
    let phist = (pk - 1) * pdil; // 6
    let mut pext = vec![0.0f32; (phist + pseq) * pch];
    let mut pcw = vec![0.0f32; pch * pk];
    // Channel 4095, tap j=2 (row t + 4) carries impulse 3.0 * 0.5 = 1.5
    pext[4 * pch + 4095] = 3.0;
    pext[5 * pch + 4095] = -2.0;
    pcw[4095 * pk + 2] = 0.5;
    let phid = vec![0.25f32; pseq * pch];
    let pgv = vec![-0.125f32; pseq * pch];
    assert!(check_ple_conv1d_lens(
        pext.len(),
        pcw.len(),
        phid.len(),
        pgv.len(),
        pseq * pch,
        PleConv1dDims {
            ch: pch as u32,
            k: pk as u32,
            dil: pdil as u32,
        },
        pseq as u32
    )
    .is_ok());
    let pinp = PleConv1dHostInputs {
        ext: &pext,
        conv_w: &pcw,
        hid: &phid,
        gv: &pgv,
        ch: pch,
        k: pk,
        dil: pdil,
        seq: pseq,
    };
    let pout = dilated_conv1d_cpu(&pinp);
    assert_eq!(pout.len(), pseq * pch);
    let want_t0 = 0.25 - 0.125 + 1.5f32 / (1.0 + (-1.5f32).exp());
    let want_t1 = 0.25 - 0.125 + (-1.0f32) / (1.0 + (1.0f32).exp());
    assert!((pout[4095] - want_t0).abs() < 1e-6);
    assert!((pout[pch + 4095] - want_t1).abs() < 1e-6);
    assert!((pout[0] - 0.125).abs() < 1e-6);
}

#[test]
fn prepare_ple_conv1d_cuda_pins_distinct_dims_and_65535_boundary() {
    // Distinct dims (ch=8, k=5, dil=3, seq=2) -> hist=12, ext_rows=14 -> ext=112, cw=40, out=16
    let ok_inp = PleConv1dHostInputs {
        ext: &[0.0; 112],
        conv_w: &[0.0; 40],
        hid: &[0.0; 16],
        gv: &[0.0; 16],
        ch: 8,
        k: 5,
        dil: 3,
        seq: 2,
    };
    assert_eq!(
        prepare_ple_conv1d_cuda(&ok_inp).expect("distinct dims ok"),
        Some(PleConv1dPlan {
            dims: PleConv1dDims {
                ch: 8,
                k: 5,
                dil: 3
            },
            seq: 2,
            out_need: 16,
        })
    );
    let zero_inp = PleConv1dHostInputs {
        ext: &[],
        conv_w: &[],
        hid: &[],
        gv: &[],
        ch: 8,
        k: 5,
        dil: 3,
        seq: 0,
    };
    assert_eq!(
        prepare_ple_conv1d_cuda(&zero_inp).expect("seq=0 -> Ok(None) CPU parity"),
        None
    );
    let fallback_inp = PleConv1dHostInputs {
        seq: 65_536,
        ..zero_inp
    };
    assert_eq!(
        prepare_ple_conv1d_cuda(&fallback_inp).expect("seq=65536 -> Ok(None)"),
        None
    );
    let cap_inp = PleConv1dHostInputs {
        seq: 65_535,
        ..fallback_inp
    };
    assert!(prepare_ple_conv1d_cuda(&cap_inp)
        .expect_err("seq=65535 must validate, not fall back")
        .contains("ext_len=0"));
}

#[test]
fn run_ple_conv1d_with_ops_pins_upload_and_launch_arg_slots_end_to_end() {
    // Fake GPU backend: encodes each uploaded slice's distinct first element into its synthetic
    // pointer and checks every PTX launch slot [ext, conv_w, hid, gv, out, seq] + D2H copy.
    let ext = [11.0f32, 12.0];
    let conv_w = [21.0f32, 22.0];
    let hid = [31.0f32];
    let gv = [41.0f32];
    let inp = PleConv1dHostInputs {
        ext: &ext,
        conv_w: &conv_w,
        hid: &hid,
        gv: &gv,
        ch: 1,
        k: 2,
        dil: 1,
        seq: 1,
    };
    let mut uploaded: Vec<(&'static str, Vec<f32>)> = Vec::new();
    let mut seen_ptrs = [0u64; 5];
    let mut seen_seq = 0u32;

    let out = run_ple_conv1d_with_ops(
        &inp,
        1,
        7,
        |tag, slice| {
            uploaded.push((tag, slice.to_vec()));
            Ok((slice[0] as u64) * 0x100 + slice.len() as u64)
        },
        |n| Ok(0x9000 + n as u64),
        |buf| *buf,
        |args| {
            // SAFETY: args[0..5] point to u64 device ptrs and args[5] points to u32 seq_len.
            unsafe {
                for (i, slot) in seen_ptrs.iter_mut().enumerate() {
                    *slot = *args[i].cast::<u64>();
                }
                seen_seq = *args[5].cast::<u32>();
            }
            Ok(())
        },
        |buf, dst| {
            assert_eq!(*buf, 0x9001);
            dst[0] = 99.5;
            Ok(())
        },
    )
    .expect("run_ple_conv1d_with_ops Ok");

    assert_eq!(
        uploaded,
        vec![
            ("ext", vec![11.0, 12.0]),
            ("cw", vec![21.0, 22.0]),
            ("hid", vec![31.0]),
            ("gv", vec![41.0]),
        ]
    );
    assert_eq!(seen_ptrs, [0x0B02, 0x1502, 0x1F01, 0x2901, 0x9001]);
    assert_eq!(seen_seq, 7);
    assert_eq!(out, vec![99.5]);
}

#[test]
fn ple_conv1d_launch_args_pins_exact_ptx_parameter_order() {
    let mut launch = PleConv1dLaunchArgs {
        ext: 0x1111_0001,
        conv_w: 0x2222_0002,
        hid: 0x3333_0003,
        gv: 0x4444_0004,
        out: 0x5555_0005,
        seq: 0x0000_0066,
    };
    let args = launch.as_ptx_args();
    // SAFETY: Each slot points to a live field of `launch` with the exact PTX param type.
    unsafe {
        assert_eq!(*args[0].cast::<u64>(), 0x1111_0001); // ext_ptr
        assert_eq!(*args[1].cast::<u64>(), 0x2222_0002); // conv_w_ptr
        assert_eq!(*args[2].cast::<u64>(), 0x3333_0003); // hid_ptr
        assert_eq!(*args[3].cast::<u64>(), 0x4444_0004); // gv_ptr
        assert_eq!(*args[4].cast::<u64>(), 0x5555_0005); // out_ptr
        assert_eq!(*args[5].cast::<u32>(), 0x0000_0066); // seq_len
    }
}

#[test]
fn ple_cuda_seq_needs_cpu_fallback_pins_0_65535_and_65536_boundary() {
    assert!(ple_cuda_seq_needs_cpu_fallback(0));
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
