use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::format::converter::{
    quantize_q4_k_matrix, quantize_q4_k_matrix_parallel, quantize_q5_k_matrix_parallel,
    quantize_q6_k_matrix_parallel, streaming_quantize_gguf_to_q4k,
};
use crate::format::v2::AprV2Reader;
use crate::format::AprV2DequantExt;

fn write_f32_gguf(path: &Path, arch: &str, tensors: &[(&str, &[u64], &[f32])]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
    let k = b"general.architecture";
    hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    hdr.extend_from_slice(arch.as_bytes());
    let mut off = 0u64;
    for (name, dims, vals) in tensors {
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&off.to_le_bytes());
        off += (vals.len() * 4) as u64;
    }
    let aligned = (hdr.len() + 31) & !31;
    hdr.resize(aligned, 0);
    let mut f = File::create(path).expect("create gguf");
    f.write_all(&hdr).expect("write hdr");
    for (_, _, vals) in tensors {
        for &v in *vals {
            f.write_all(&v.to_le_bytes()).expect("write f32");
        }
    }
}

#[test]
fn quantize_q4_k_matrix_parallel_is_byte_identical_to_serial() {
    let rows = 260usize;
    let cols = 300usize; // > 65536 elems & non-256-aligned row width
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.0013).sin() * 0.5)
        .collect();
    let serial = quantize_q4_k_matrix(&data, &[rows, cols]);
    let parallel = quantize_q4_k_matrix_parallel(&data, &[rows, cols]);
    assert_eq!(
        parallel, serial,
        "parallel Q4_K must be byte-identical to serial"
    );
}

#[test]
fn quantize_q4_k_matrix_parallel_3d_matches_serial() {
    let shape = [4usize, 256, 70]; // 71680 elems > 65536, 3D falls back to flat Q4_K
    let data: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|i| ((i as f32) * 0.0017).cos() * 0.5)
        .collect();
    let serial = quantize_q4_k_matrix(&data, &shape);
    let parallel = quantize_q4_k_matrix_parallel(&data, &shape);
    assert_eq!(
        parallel, serial,
        "3D tensor Q4_K must be byte-identical to serial"
    );
}

/// The parallel quantizers against the serial ones they replace, over shapes on both sides
/// of the size threshold, row widths that pad and do not, and shapes that disagree with the
/// data (serial emits zero rows for missing data and ignores surplus data).
#[test]
fn quantize_k_matrix_parallel_matches_serial_on_every_shape() {
    type Quantize = fn(&[f32], &[usize]) -> Vec<u8>;
    let pairs: [(&str, Quantize, Quantize); 3] = [
        ("q4_k", quantize_q4_k_matrix, quantize_q4_k_matrix_parallel),
        (
            "q5_k",
            trueno_quant::quantize_q5_k_matrix,
            quantize_q5_k_matrix_parallel,
        ),
        (
            "q6_k",
            trueno_quant::quantize_q6_k_matrix,
            quantize_q6_k_matrix_parallel,
        ),
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut data: Vec<f32> = (0..90_000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
        })
        .collect();
    for (at, special) in [
        (3, f32::NAN),
        (700, f32::INFINITY),
        (66_000, f32::NEG_INFINITY),
        (89_999, -0.0),
    ] {
        data[at] = special;
    }
    let cases: [(usize, &[usize]); 21] = [
        (0, &[0, 0]),
        (0, &[0, 256]),
        (1, &[1, 1]),
        (300, &[1, 300]),
        (65_535, &[1, 65_535]),
        (65_536, &[256, 256]),
        (65_536, &[1, 65_536]),
        (65_536, &[65_536, 1]),
        (78_000, &[260, 300]),
        (89_600, &[350, 256]),
        (89_700, &[3, 29_900]),
        (89_600, &[1, 89_600]),
        (87_040, &[2, 43_520]),
        (90_000, &[90_000]),
        (71_680, &[4, 256, 70]),
        (73_728, &[2, 4, 36, 256]),
        (90_000, &[]),
        // Shape and data disagree.
        (76_800, &[310, 256]),
        (76_800, &[290, 256]),
        (76_800, &[301, 300]),
        (70_000, &[70_000, 0]),
    ];
    for (len, shape) in cases {
        for (name, serial, parallel) in pairs {
            assert!(
                parallel(&data[..len], shape) == serial(&data[..len], shape),
                "{name} differs for {len} values, shape {shape:?}"
            );
        }
    }
}

#[test]
fn streaming_quantize_gguf_to_q4k_writes_valid_apr_v2() {
    let dir = tempfile::tempdir().expect("tempdir");
    let in_gguf = dir.path().join("in.gguf");
    let out_apr = dir.path().join("out.apr");
    let w_data: Vec<f32> = (0..256 * 256)
        .map(|i| ((i as f32) * 0.003).cos() * 0.25)
        .collect();
    let norm_data: Vec<f32> = vec![1.0; 256];
    write_f32_gguf(
        &in_gguf,
        "qwen4exp",
        &[
            ("blk.0.attn_q.weight", &[256, 256], &w_data),
            ("blk.0.attn_norm.weight", &[256], &norm_data),
        ],
    );

    let count = streaming_quantize_gguf_to_q4k(&in_gguf, &out_apr).expect("streaming gguf q4k");
    assert_eq!(count, 2);

    let apr_bytes = std::fs::read(&out_apr).expect("read out apr");
    let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse out apr");
    assert_eq!(reader.metadata().architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(reader.metadata().rope_type, Some(2));
    assert_eq!(
        reader
            .metadata()
            .custom
            .get("model.architecture")
            .and_then(|v| v.as_str()),
        Some("qwen4exp")
    );
    assert_eq!(reader.tensor_names().len(), 2);
}

#[test]
fn streaming_quantize_gguf_keeps_token_embd_and_synthesizes_tied_lm_head_f32() {
    let dir = tempfile::tempdir().expect("tempdir");
    let in_gguf = dir.path().join("embd.gguf");
    let out_apr = dir.path().join("embd.apr");
    let vals: Vec<f32> = (0..16 * 32).map(|i| (i as f32) * 0.01).collect();
    write_f32_gguf(
        &in_gguf,
        "qwen3",
        &[("token_embd.weight", &[16, 32], &vals)],
    );
    assert_eq!(
        streaming_quantize_gguf_to_q4k(&in_gguf, &out_apr).expect("q4k"),
        2
    );
    let apr_bytes = std::fs::read(&out_apr).expect("read");
    let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse");
    assert_eq!(reader.metadata().rope_type, Some(2));
    for name in ["model.embed_tokens.weight", "lm_head.weight"] {
        assert_eq!(
            reader.get_tensor(name).expect("tensor").dtype,
            crate::format::v2::TensorDType::F32,
            "{name} must stay F32"
        );
    }
}

#[test]
fn streaming_quantize_gguf_replaces_all_zero_lm_head_with_tied_embed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let in_gguf = dir.path().join("gh88.gguf");
    let out_apr = dir.path().join("gh88.apr");
    let emb: Vec<f32> = (0..16 * 32).map(|i| 0.25 + (i as f32) * 0.001).collect();
    let zeros = vec![0.0f32; 16 * 32];
    write_f32_gguf(
        &in_gguf,
        "qwen3",
        &[
            ("token_embd.weight", &[16, 32], &emb),
            ("output.weight", &[16, 32], &zeros),
        ],
    );
    assert_eq!(
        streaming_quantize_gguf_to_q4k(&in_gguf, &out_apr).expect("q4k"),
        2
    );
    let apr_bytes = std::fs::read(&out_apr).expect("read");
    let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse");
    let lm = reader.get_tensor_as_f32("lm_head.weight").expect("lm_head");
    assert_eq!(
        lm, emb,
        "GH-88 all-zero output.weight must be replaced with tied embed"
    );
}

#[test]
fn streaming_quantize_gguf_keeps_all_zero_lm_head_when_no_embed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let in_gguf = dir.path().join("no_emb.gguf");
    let out_apr = dir.path().join("no_emb.apr");
    let zeros = vec![0.0f32; 16 * 32];
    write_f32_gguf(&in_gguf, "qwen3", &[("output.weight", &[16, 32], &zeros)]);
    assert_eq!(
        streaming_quantize_gguf_to_q4k(&in_gguf, &out_apr).expect("q4k"),
        1
    );
    let apr_bytes = std::fs::read(&out_apr).expect("read");
    let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse");
    let lm = reader
        .get_tensor_as_f32("lm_head.weight")
        .expect("lm_head preserved");
    assert_eq!(lm, zeros);
}

#[test]
fn apr_convert_routes_large_gguf_to_streaming_and_skips_already_q4k() {
    use crate::format::converter::{
        apr_convert, qualifies_for_streaming_gguf_q4k, ConvertOptions, QuantizationType,
        STREAMING_THRESHOLD_TEST_MUTEX, STREAMING_THRESHOLD_TEST_OVERRIDE,
    };
    struct ThresholdReset;
    impl Drop for ThresholdReset {
        fn drop(&mut self) {
            STREAMING_THRESHOLD_TEST_OVERRIDE.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _guard = STREAMING_THRESHOLD_TEST_MUTEX.lock().expect("lock");
    let _reset = ThresholdReset;
    STREAMING_THRESHOLD_TEST_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
    let dir = tempfile::tempdir().expect("tempdir");
    let in_f32 = dir.path().join("f32.gguf");
    let out_apr = dir.path().join("out.apr");
    let w: Vec<f32> = (0..256 * 256).map(|i| ((i as f32) * 0.002).sin()).collect();
    write_f32_gguf(
        &in_f32,
        "qwen3",
        &[("blk.0.attn_q.weight", &[256, 256], &w)],
    );
    assert!(qualifies_for_streaming_gguf_q4k(&in_f32));
    let opts = ConvertOptions {
        quantize: Some(QuantizationType::Q4K),
        ..Default::default()
    };
    let report = apr_convert(&in_f32, &out_apr, opts).expect("apr_convert streaming");
    assert_eq!(report.tensor_count, 1);

    // Already-Q4K GGUF (dtype=12, 1x256 = 144B super-block) must skip streaming & take GH-181 passthrough.
    let in_q4k = dir.path().join("q4k.gguf");
    let out_q4k = dir.path().join("q4k_out.apr");
    let mut buf = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &[u8]| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s);
    };
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&5u64.to_le_bytes()); // 5 KVs for write_apr_file_raw contract
    push_str(&mut buf, b"general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, b"qwen2");
    for (k, v) in [
        (&b"qwen2.embedding_length"[..], 256u32),
        (&b"qwen2.block_count"[..], 1u32),
        (&b"qwen2.attention.head_count"[..], 4u32),
    ] {
        push_str(&mut buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    }
    push_str(&mut buf, b"tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
    buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tokens
    push_str(&mut buf, b"a");
    push_str(&mut buf, b"b");
    push_str(&mut buf, b"blk.0.attn_q.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&256u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.resize((buf.len() + 31) & !31, 0);
    // Non-zero valid Q4_K super-block (d=1.0 f16=0x3C00, dmin=0, non-zero scales & qs)
    let mut q4k_block = [0u8; 144];
    q4k_block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    for (i, b) in q4k_block[4..16].iter_mut().enumerate() {
        *b = (i as u8 + 1) & 0x3F;
    }
    for (i, b) in q4k_block[16..144].iter_mut().enumerate() {
        *b = ((i * 7 + 3) & 0xFF) as u8;
    }
    buf.extend_from_slice(&q4k_block);
    std::fs::write(&in_q4k, &buf).expect("write q4k");
    assert!(!qualifies_for_streaming_gguf_q4k(&in_q4k));
    let pass_report = apr_convert(
        &in_q4k,
        &out_q4k,
        ConvertOptions {
            quantize: Some(QuantizationType::Q4K),
            ..Default::default()
        },
    )
    .expect("apr_convert GH-181 passthrough");
    assert_eq!(pass_report.tensor_count, 1);
    let pass_bytes = std::fs::read(&out_q4k).expect("read q4k apr");
    let pass_reader = AprV2Reader::from_bytes(&pass_bytes).expect("parse q4k apr");
    let pass_entry = pass_reader
        .get_tensor("model.layers.0.self_attn.q_proj.weight")
        .expect("q4k tensor");
    assert_eq!(pass_entry.dtype, crate::format::v2::TensorDType::Q4K);
    assert_eq!(
        pass_reader.get_tensor_data("model.layers.0.self_attn.q_proj.weight"),
        Some(&q4k_block[..]),
        "GH-181 passthrough must copy raw Q4_K bytes verbatim"
    );

    // Also verify dtype 13 (Q5_K), dtype 14 (Q6_K), and truncated/garbage headers return false.
    for dtype in [13u32, 14u32] {
        let mut h = Vec::new();
        h.extend_from_slice(b"GGUF");
        h.extend_from_slice(&3u32.to_le_bytes());
        h.extend_from_slice(&1u64.to_le_bytes());
        h.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut h, b"blk.0.attn_q.weight");
        h.extend_from_slice(&2u32.to_le_bytes());
        h.extend_from_slice(&256u64.to_le_bytes());
        h.extend_from_slice(&1u64.to_le_bytes());
        h.extend_from_slice(&dtype.to_le_bytes());
        h.extend_from_slice(&0u64.to_le_bytes());
        let p = dir.path().join(format!("dtype_{dtype}.gguf"));
        std::fs::write(&p, &h).expect("write kquant hdr");
        assert!(
            !qualifies_for_streaming_gguf_q4k(&p),
            "dtype {dtype} must skip streaming"
        );
    }
    let trunc = dir.path().join("trunc.gguf");
    std::fs::write(&trunc, b"GGUF\x03\x00\x00\x00").expect("write trunc");
    assert!(!qualifies_for_streaming_gguf_q4k(&trunc));
}

#[test]
fn streaming_quantize_gguf_preserves_nonzero_output_weight_with_embed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let in_gguf = dir.path().join("untied.gguf");
    let out_apr = dir.path().join("untied.apr");
    let emb: Vec<f32> = (0..16 * 32).map(|i| 0.1 + (i as f32) * 0.001).collect();
    let lm: Vec<f32> = (0..16 * 32).map(|i| -0.2 - (i as f32) * 0.001).collect();
    write_f32_gguf(
        &in_gguf,
        "qwen3",
        &[
            ("token_embd.weight", &[16, 32], &emb),
            ("output.weight", &[16, 32], &lm),
        ],
    );
    assert_eq!(
        streaming_quantize_gguf_to_q4k(&in_gguf, &out_apr).expect("q4k"),
        2
    );
    let apr_bytes = std::fs::read(&out_apr).expect("read");
    let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse");
    assert_eq!(reader.get_tensor_as_f32("lm_head.weight").expect("lm"), lm);
}

#[test]
fn qualifies_for_streaming_gguf_q4k_mixed_kquant_and_threshold_boundaries() {
    use crate::format::converter::{
        qualifies_for_streaming_gguf_q4k, STREAMING_THRESHOLD_TEST_MUTEX,
        STREAMING_THRESHOLD_TEST_OVERRIDE,
    };
    struct ThresholdReset;
    impl Drop for ThresholdReset {
        fn drop(&mut self) {
            STREAMING_THRESHOLD_TEST_OVERRIDE.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _guard = STREAMING_THRESHOLD_TEST_MUTEX.lock().expect("lock");
    let _reset = ThresholdReset;
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Small valid F32 GGUF with default (no override) threshold -> false.
    let f32_gguf = dir.path().join("small_f32.gguf");
    let w = vec![0.25f32; 256];
    write_f32_gguf(
        &f32_gguf,
        "qwen3",
        &[("blk.0.attn_q.weight", &[1, 256], &w)],
    );
    let file_len = std::fs::metadata(&f32_gguf).expect("meta").len();
    STREAMING_THRESHOLD_TEST_OVERRIDE.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    assert!(
        !qualifies_for_streaming_gguf_q4k(&f32_gguf),
        "below 4 GiB default must not stream"
    );

    // 2. Exact size boundary: size == threshold -> true; size == threshold - 1 -> false.
    STREAMING_THRESHOLD_TEST_OVERRIDE.store(file_len, std::sync::atomic::Ordering::Relaxed);
    assert!(
        qualifies_for_streaming_gguf_q4k(&f32_gguf),
        "size == threshold must qualify"
    );
    STREAMING_THRESHOLD_TEST_OVERRIDE.store(file_len + 1, std::sync::atomic::Ordering::Relaxed);
    assert!(
        !qualifies_for_streaming_gguf_q4k(&f32_gguf),
        "size < threshold must not qualify"
    );

    // 3. Mixed 2-tensor GGUF (one F32 + one Q4_K) -> false (kills `.any` -> `.all` mutant).
    STREAMING_THRESHOLD_TEST_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
    let push_str = |buf: &mut Vec<u8>, s: &[u8]| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s);
    };
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
    h.extend_from_slice(&0u64.to_le_bytes()); // 0 metadata
                                              // Tensor 0: F32 (dtype 0)
    push_str(&mut h, b"blk.0.attn_norm.weight");
    h.extend_from_slice(&1u32.to_le_bytes());
    h.extend_from_slice(&4u64.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    h.extend_from_slice(&0u64.to_le_bytes());
    // Tensor 1: Q4_K (dtype 12)
    push_str(&mut h, b"blk.0.attn_q.weight");
    h.extend_from_slice(&2u32.to_le_bytes());
    h.extend_from_slice(&256u64.to_le_bytes());
    h.extend_from_slice(&1u64.to_le_bytes());
    h.extend_from_slice(&12u32.to_le_bytes());
    h.extend_from_slice(&32u64.to_le_bytes());
    let mixed = dir.path().join("mixed_f32_q4k.gguf");
    std::fs::write(&mixed, &h).expect("write mixed");
    assert!(
        !qualifies_for_streaming_gguf_q4k(&mixed),
        "mixed F32+Q4_K GGUF must skip streaming"
    );
}

#[test]
fn direct_stream_q8_0_and_bf16_3d_moe_matches_dequant_then_quantize_byte_for_byte() {
    use crate::format::converter::{direct_stream_gguf_tensor_to_q4k, quantize_q4_k_matrix};

    // 3D MoE tensor [4 experts, 2 rows, 256 cols] = 2048 elements = 8 Q4_K superblocks = 64 Q8_0 blocks.
    let shape = [4usize, 2, 256];
    let num_elems = 2048usize;
    let mut raw_q8 = Vec::with_capacity(64 * 34);
    let mut ref_f32 = Vec::with_capacity(num_elems);
    for b in 0..64usize {
        // f16 0.125 = 0x3000 (exact in binary!)
        let d_bits: u16 = 0x3000;
        let d = 0.125f32;
        raw_q8.extend_from_slice(&d_bits.to_le_bytes());
        for j in 0..32usize {
            let q = (((b * 7 + j * 3) % 25) as i8) - 12;
            raw_q8.push(q as u8);
            ref_f32.push(d * f32::from(q));
        }
    }
    let expected = quantize_q4_k_matrix(&ref_f32, &shape);
    let got = direct_stream_gguf_tensor_to_q4k(
        "blk.0.ffn_gate_exps.weight",
        8,
        &raw_q8,
        0,
        &shape,
        num_elems,
    )
    .expect("must take direct Q8_0 path")
    .expect("direct Q8_0 ok");
    assert_eq!(
        got, expected,
        "direct Q8_0 -> Q4_K must be byte-identical to dequant+quantize"
    );

    // GH-186 parity: NaN Q8_0 scale clamps to 0.0 (matches gguf/dequant.rs:31-39).
    let mut bad_q8 = raw_q8.clone();
    bad_q8[0] = 0x00;
    bad_q8[1] = 0x7E; // f16 NaN
    assert!(
        direct_stream_gguf_tensor_to_q4k("blk.0.bad", 8, &bad_q8, 0, &shape, num_elems)
            .expect("some")
            .is_ok()
    );

    // BF16 3D MoE parity.
    let mut raw_bf16 = Vec::with_capacity(num_elems * 2);
    let mut bf16_f32 = Vec::with_capacity(num_elems);
    for i in 0..num_elems {
        let v = (((i * 11 + 3) % 19) as f32 - 9.0) * 0.25;
        let hi = (v.to_bits() >> 16) as u16;
        raw_bf16.extend_from_slice(&hi.to_le_bytes());
        bf16_f32.push(f32::from_bits(u32::from(hi) << 16));
    }
    let exp_bf16 = quantize_q4_k_matrix(&bf16_f32, &shape);
    let got_bf16 = direct_stream_gguf_tensor_to_q4k(
        "blk.0.ffn_up_exps.weight",
        30,
        &raw_bf16,
        0,
        &shape,
        num_elems,
    )
    .expect("must take direct BF16 path")
    .expect("direct BF16 ok");
    assert_eq!(
        got_bf16, exp_bf16,
        "direct BF16 -> Q4_K must be byte-identical"
    );
}

#[test]
fn streaming_f32_2d_with_ne0_not_multiple_of_256_uses_reversed_plan_shape() {
    use crate::format::converter::streaming_quantize_gguf_to_q4k;
    use crate::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
    use crate::format::v2::AprV2Reader;

    let dir = tempfile::tempdir().expect("tempdir");
    // GGUF dims [100, 256] (ne0=100, ne0 % 256 != 0; reversed APR shape = [256, 100]).
    // Planned Q4_K bytes = 256 rows * ceil(100/256)=1 superblock * 144 = 36864 bytes.
    let mut vals = Vec::with_capacity(256 * 100);
    for i in 0..(256 * 100) {
        vals.push(((i % 19) as f32 - 9.0) * 0.125);
    }
    let t = GgufTensor {
        name: "blk.0.attn_q.weight".to_string(),
        shape: vec![100, 256],
        dtype: GgmlType::F32,
        data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    let meta = vec![(
        "general.architecture".to_string(),
        GgufValue::String("qwen2".to_string()),
    )];
    let gguf_path = dir.path().join("non256_f32.gguf");
    let mut f = std::fs::File::create(&gguf_path).expect("create gguf");
    export_tensors_to_gguf(&mut f, &[t], &meta).expect("export gguf");
    drop(f);

    let apr_path = dir.path().join("non256_f32.apr");
    let count = streaming_quantize_gguf_to_q4k(&gguf_path, &apr_path)
        .expect("2D F32 with ne0 % 256 != 0 must stream-quantize cleanly");
    assert_eq!(count, 1);
    let apr_bytes = std::fs::read(&apr_path).expect("read apr");
    let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse apr");
    let entry = reader
        .get_tensor("model.layers.0.self_attn.q_proj.weight")
        .expect("q_proj present");
    assert_eq!(entry.shape, vec![256, 100]);
    assert_eq!(entry.size, 36_864);
    let deq = reader
        .get_tensor_as_f32("model.layers.0.self_attn.q_proj.weight")
        .expect("dequant q_proj");
    assert_eq!(deq.len(), 256 * 100);
    assert!(
        (deq[0] - vals[0]).abs() < 0.25,
        "round-trip drift: {} vs {}",
        deq[0],
        vals[0]
    );
}

#[test]
fn streaming_quantize_gguf_all_zero_boundary_511_of_512_and_q8_0_lm_head() {
    use crate::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};

    let dir = tempfile::tempdir().expect("tempdir");
    let emb: Vec<f32> = (0..512).map(|i| 0.25 + (i as f32) * 0.001).collect();

    // 1. 511-of-512 zeros (99.805% < 99.9%): 511*1000=511000 < 512*999=511488, whereas
    //    mutating 999->998 gives 512*998=510976 <= 511000 (wrongly synthesizes lm_head).
    let mut lm_511 = vec![0.0f32; 512];
    lm_511[511] = 1.0;
    let in_511 = dir.path().join("lm_511_of_512.gguf");
    let out_511 = dir.path().join("lm_511_of_512.apr");
    write_f32_gguf(
        &in_511,
        "qwen3",
        &[
            ("token_embd.weight", &[16, 32], &emb),
            ("output.weight", &[16, 32], &lm_511),
        ],
    );
    streaming_quantize_gguf_to_q4k(&in_511, &out_511).expect("511-of-512 stream");
    let apr_511 = std::fs::read(&out_511).expect("read 511 apr");
    let r511 = AprV2Reader::from_bytes(&apr_511).expect("parse 511 apr");
    assert_eq!(
        r511.get_tensor_as_f32("lm_head.weight").expect("lm 511"),
        lm_511,
        "511/512 zeros must NOT trigger 99.9% all-zero synthesis"
    );

    // 2. Q8_0 output.weight with zero f16 scale (0x0000) and non-zero quants (0x01):
    //    exercises the Q8_0 branch in is_gguf_tensor_nearly_all_zero (kills `{32} -> {0}`).
    let mut q8_zero_scale = Vec::with_capacity(16 * 34);
    for _ in 0..16 {
        q8_zero_scale.extend_from_slice(&0u16.to_le_bytes()); // d = 0.0
        q8_zero_scale.extend_from_slice(&[1u8; 32]); // non-zero quants
    }
    let t_emb = GgufTensor {
        name: "token_embd.weight".to_string(),
        shape: vec![32, 16],
        dtype: GgmlType::F32,
        data: emb.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    let t_lm_q8 = GgufTensor {
        name: "output.weight".to_string(),
        shape: vec![32, 16],
        dtype: GgmlType::Q8_0,
        data: q8_zero_scale,
    };
    let meta = vec![(
        "general.architecture".to_string(),
        GgufValue::String("qwen3".to_string()),
    )];
    let in_q8 = dir.path().join("lm_q8_zero_scale.gguf");
    let out_q8 = dir.path().join("lm_q8_zero_scale.apr");
    let mut f = std::fs::File::create(&in_q8).expect("create q8 gguf");
    export_tensors_to_gguf(&mut f, &[t_emb, t_lm_q8], &meta).expect("export q8 gguf");
    drop(f);
    streaming_quantize_gguf_to_q4k(&in_q8, &out_q8).expect("q8 lm_head stream");
    let apr_q8 = std::fs::read(&out_q8).expect("read q8 apr");
    let rq8 = AprV2Reader::from_bytes(&apr_q8).expect("parse q8 apr");
    assert_eq!(
        rq8.get_tensor_as_f32("lm_head.weight").expect("lm q8"),
        emb,
        "Q8_0 output.weight with zero scale must be detected as all-zero and synthesized from token_embd"
    );

    // 3. Q8_0 output.weight with non-zero scales (1.0f16 = 0x3C00) and 511 zero quants +
    //    1 non-zero quant (1i8): 511*1000 < 512*999, kills `999 -> 998` on Q8_0 branch (:253).
    let mut q8_511 = Vec::with_capacity(16 * 34);
    for blk in 0..16 {
        q8_511.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        let mut qs = [0u8; 32];
        if blk == 15 {
            qs[31] = 1u8;
        }
        q8_511.extend_from_slice(&qs);
    }
    let t_emb_3 = GgufTensor {
        name: "token_embd.weight".to_string(),
        shape: vec![32, 16],
        dtype: GgmlType::F32,
        data: emb.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    let t_lm_q8_511 = GgufTensor {
        name: "output.weight".to_string(),
        shape: vec![32, 16],
        dtype: GgmlType::Q8_0,
        data: q8_511,
    };
    let in_q8_511 = dir.path().join("lm_q8_511_of_512.gguf");
    let out_q8_511 = dir.path().join("lm_q8_511_of_512.apr");
    let mut f3 = std::fs::File::create(&in_q8_511).expect("create q8 511 gguf");
    export_tensors_to_gguf(&mut f3, &[t_emb_3, t_lm_q8_511], &meta).expect("export q8 511 gguf");
    drop(f3);
    streaming_quantize_gguf_to_q4k(&in_q8_511, &out_q8_511).expect("q8 511 lm_head stream");
    let apr_q8_511 = std::fs::read(&out_q8_511).expect("read q8 511 apr");
    let rq8_511 = AprV2Reader::from_bytes(&apr_q8_511).expect("parse q8 511 apr");
    let lm_q8_511 = rq8_511
        .get_tensor_as_f32("lm_head.weight")
        .expect("lm q8 511");
    assert_eq!(
        lm_q8_511[0], 0.0,
        "511/512 Q8_0 must NOT be replaced by emb"
    );
    assert_eq!(
        lm_q8_511[511], 1.0,
        "non-zero Q8_0 element must be preserved"
    );

    // 4. Verify valid 4-byte IEEE CRC32 footer matches AprV2StreamingWriter convention.
    let body = &apr_q8_511[..apr_q8_511.len() - 4];
    let footer = u32::from_le_bytes(
        apr_q8_511[apr_q8_511.len() - 4..]
            .try_into()
            .expect("4-byte footer"),
    );
    assert_eq!(
        footer,
        crate::format::crc32(body),
        "streaming GGUF->APR output must end with valid CRC32 footer"
    );

    // 5. GH-186 parity: Q8_0 tensor with non-finite f16 scale (NaN = 0x7E00) clamps to 0.0.
    let mut q8_nan_scale = Vec::with_capacity(8 * 34);
    for _ in 0..8 {
        q8_nan_scale.extend_from_slice(&0x7E00u16.to_le_bytes()); // NaN f16
        q8_nan_scale.extend_from_slice(&[5u8; 32]);
    }
    let t_q8_nan = GgufTensor {
        name: "blk.0.attn_q.weight".to_string(),
        shape: vec![256, 1],
        dtype: GgmlType::Q8_0,
        data: q8_nan_scale,
    };
    let in_q8_nan = dir.path().join("q8_nan_scale.gguf");
    let out_q8_nan = dir.path().join("q8_nan_scale.apr");
    let mut f4 = std::fs::File::create(&in_q8_nan).expect("create q8 nan");
    export_tensors_to_gguf(&mut f4, &[t_q8_nan], &meta).expect("export q8 nan");
    drop(f4);
    streaming_quantize_gguf_to_q4k(&in_q8_nan, &out_q8_nan)
        .expect("GH-186: non-finite Q8_0 scale must clamp to 0.0");
    let apr_nan = std::fs::read(&out_q8_nan).expect("read q8 nan apr");
    let rnan = AprV2Reader::from_bytes(&apr_nan).expect("parse q8 nan apr");
    let deq_nan = rnan
        .get_tensor_as_f32("model.layers.0.self_attn.q_proj.weight")
        .expect("deq q8 nan");
    assert!(
        deq_nan.iter().all(|&v| v == 0.0),
        "clamped Q8_0 must be 0.0"
    );

    // 6. Mid-stream error (non-finite F16 tensor) leaves NO truncated .apr or .apr.tmp on disk.
    let mut f16_nan = Vec::with_capacity(256 * 2);
    for _ in 0..256 {
        f16_nan.extend_from_slice(&0x7E00u16.to_le_bytes());
    }
    let t_f16_nan = GgufTensor {
        name: "blk.0.attn_q.weight".to_string(),
        shape: vec![256, 1],
        dtype: GgmlType::F16,
        data: f16_nan,
    };
    let in_f16_nan = dir.path().join("f16_nan.gguf");
    let out_f16_nan = dir.path().join("f16_nan.apr");
    let mut f5 = std::fs::File::create(&in_f16_nan).expect("create f16 nan");
    export_tensors_to_gguf(&mut f5, &[t_f16_nan], &meta).expect("export f16 nan");
    drop(f5);
    assert!(streaming_quantize_gguf_to_q4k(&in_f16_nan, &out_f16_nan).is_err());
    assert!(
        !out_f16_nan.exists() && !out_f16_nan.with_extension("apr.tmp").exists(),
        "mid-stream error must leave no truncated .apr or .apr.tmp"
    );

    // 7. PMAT-187 parity: all-1000.0 F16 tensor (0x63D0) must be rejected on BOTH
    // direct-Q4K and direct-F32 streaming paths (matching validate_tensor_values on F32).
    let f16_1000: Vec<u8> = (0..256).flat_map(|_| 0x63D0u16.to_le_bytes()).collect();
    for (tname, fname) in [
        ("blk.0.attn_q.weight", "f16_explosive_q4k"),
        ("token_embd.weight", "f16_explosive_f32"),
    ] {
        let t_exp = GgufTensor {
            name: tname.to_string(),
            shape: vec![256, 1],
            dtype: GgmlType::F16,
            data: f16_1000.clone(),
        };
        let in_p = dir.path().join(format!("{fname}.gguf"));
        let out_p = dir.path().join(format!("{fname}.apr"));
        let mut f6 = std::fs::File::create(&in_p).expect("create explosive f16");
        export_tensors_to_gguf(&mut f6, &[t_exp], &meta).expect("export explosive f16");
        drop(f6);
        let err = streaming_quantize_gguf_to_q4k(&in_p, &out_p)
            .expect_err("all-1000.0 F16 tensor must fail PMAT-187 explosive mean check");
        assert!(
            err.to_string().contains("explosive mean"),
            "expected explosive mean error, got: {err}"
        );
        assert!(
            !out_p.exists() && !out_p.with_extension("apr.tmp").exists(),
            "explosive mean error must leave no .apr or .apr.tmp"
        );
    }

    // 8. PMAT-187 parity on Q8_0 & BF16 explosive mean + BF16 NaN + Q8_0 NaN-scale lm_head synthesis.
    let mut q8_exp = Vec::with_capacity(8 * 34);
    for _ in 0..8 {
        q8_exp.extend_from_slice(&0x4900u16.to_le_bytes()); // f16 10.0
        q8_exp.extend_from_slice(&[127u8; 32]); // 10.0 * 127 = 1270.0 > 100.0
    }
    let bf16_1000: Vec<u8> = (0..256).flat_map(|_| 0x447Au16.to_le_bytes()).collect(); // bf16 1000.0
    let bf16_nan: Vec<u8> = (0..256).flat_map(|_| 0x7FC0u16.to_le_bytes()).collect(); // bf16 NaN
    for (label, dtype, data, needle) in [
        ("q8_exp_q4k", GgmlType::Q8_0, q8_exp, "explosive mean"),
        ("bf16_exp_q4k", GgmlType::BF16, bf16_1000, "explosive mean"),
        ("bf16_nan_q4k", GgmlType::BF16, bf16_nan, "non-finite"),
    ] {
        let t_case = GgufTensor {
            name: "blk.0.attn_q.weight".to_string(),
            shape: vec![256, 1],
            dtype,
            data,
        };
        let in_p = dir.path().join(format!("{label}.gguf"));
        let out_p = dir.path().join(format!("{label}.apr"));
        let mut fc = std::fs::File::create(&in_p).expect("create case");
        export_tensors_to_gguf(&mut fc, &[t_case], &meta).expect("export case");
        drop(fc);
        let err = streaming_quantize_gguf_to_q4k(&in_p, &out_p).expect_err(label);
        assert!(err.to_string().contains(needle), "{label}: got {err}");
        assert!(!out_p.exists() && !out_p.with_extension("apr.tmp").exists());
    }

    // Q8_0 NaN-scale output.weight clamps to all-zero (GH-186) -> must synthesize lm_head from embed.
    let mut q8_nan_lm = Vec::with_capacity(34);
    q8_nan_lm.extend_from_slice(&0x7E00u16.to_le_bytes()); // NaN f16 scale
    q8_nan_lm.extend_from_slice(&[7u8; 32]);
    let embed_vals: Vec<u8> = (0..32)
        .flat_map(|i| (0.25f32 + i as f32 * 0.01).to_le_bytes())
        .collect();
    let in_lm = dir.path().join("q8_nan_lm.gguf");
    let out_lm = dir.path().join("q8_nan_lm.apr");
    let mut flm = std::fs::File::create(&in_lm).expect("create q8 nan lm");
    export_tensors_to_gguf(
        &mut flm,
        &[
            GgufTensor {
                name: "token_embd.weight".to_string(),
                shape: vec![32],
                dtype: GgmlType::F32,
                data: embed_vals,
            },
            GgufTensor {
                name: "output.weight".to_string(),
                shape: vec![32],
                dtype: GgmlType::Q8_0,
                data: q8_nan_lm,
            },
        ],
        &meta,
    )
    .expect("export q8 nan lm");
    drop(flm);
    assert_eq!(
        streaming_quantize_gguf_to_q4k(&in_lm, &out_lm).expect("synth"),
        2
    );
    let apr_lm = std::fs::read(&out_lm).expect("read lm apr");
    let rlm = AprV2Reader::from_bytes(&apr_lm).expect("parse lm apr");
    let lm_vals = rlm.get_tensor_as_f32("lm_head.weight").expect("lm_head");
    assert!(
        (lm_vals[0] - 0.25).abs() < 1e-6,
        "lm_head must be synthesized from embed"
    );
}
