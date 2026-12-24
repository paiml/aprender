use std::path::PathBuf;
use std::process::Command;

use realizar::apr::MappedAprModel;
use realizar::apr_transformer::{AprTransformer, GenerateConfig};
use realizar::gguf::{OwnedQuantizedModel, QuantizedGenerateConfig};
use wasmi::{Caller, Config, Engine, Linker, Module, Store};

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0 {
        return sign;
    }
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

fn build_tiny_f16_apr() -> Vec<u8> {
    let vocab_size = 8usize;
    let hidden_dim = 4usize;
    let num_heads = 2usize;
    let num_kv_heads = 2usize;
    let intermediate_dim = 8usize;

    let metadata = format!(
        r#"{{"architecture":"qwen2","num_layers":1,"hidden_size":{hidden_dim},"num_attention_heads":{num_heads},"num_key_value_heads":{num_kv_heads},"intermediate_size":{intermediate_dim},"vocab_size":{vocab_size},"max_position_embeddings":32,"rms_norm_eps":1e-5,"rope_theta":10000.0}}"#
    );

    let specs: &[(&str, &[usize], f32)] = &[
        ("model.embed_tokens.weight", &[vocab_size, hidden_dim], 0.1),
        ("model.norm.weight", &[hidden_dim], 1.0),
        ("lm_head.weight", &[vocab_size, hidden_dim], 0.1),
        ("model.layers.0.input_layernorm.weight", &[hidden_dim], 1.0),
        (
            "model.layers.0.self_attn.q_proj.weight",
            &[hidden_dim, hidden_dim],
            0.05,
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            &[hidden_dim, hidden_dim],
            0.05,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            &[hidden_dim, hidden_dim],
            0.05,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            &[hidden_dim, hidden_dim],
            0.05,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            &[hidden_dim],
            1.0,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            &[intermediate_dim, hidden_dim],
            0.05,
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            &[intermediate_dim, hidden_dim],
            0.05,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            &[hidden_dim, intermediate_dim],
            0.05,
        ),
    ];

    let mut tensor_index = Vec::new();
    let mut tensor_data = Vec::new();
    for (i, (name, shape, val)) in specs.iter().enumerate() {
        let count: usize = shape.iter().product();
        let offset = tensor_data.len() as u64;
        for j in 0..count {
            let v = *val * (1.0 + ((i + j) % 3) as f32 * 0.1);
            tensor_data.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let size = (count * 2) as u64;

        tensor_index.extend_from_slice(&(name.len() as u16).to_le_bytes());
        tensor_index.extend_from_slice(name.as_bytes());
        tensor_index.push(1u8); // F16 dtype
        tensor_index.push(shape.len() as u8);
        for &d in *shape {
            tensor_index.extend_from_slice(&(d as u64).to_le_bytes());
        }
        tensor_index.extend_from_slice(&offset.to_le_bytes());
        tensor_index.extend_from_slice(&size.to_le_bytes());
    }

    let meta_bytes = metadata.as_bytes();
    let meta_offset = 64u64;
    let index_offset = meta_offset + meta_bytes.len() as u64;
    let data_offset = index_offset + tensor_index.len() as u64;

    let mut out = vec![0u8; 64];
    out[0..4].copy_from_slice(b"APR\0");
    out[4] = 2; // major
    out[5] = 0; // minor
    out[8..12].copy_from_slice(&(specs.len() as u32).to_le_bytes());
    out[12..20].copy_from_slice(&meta_offset.to_le_bytes());
    out[20..24].copy_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    out[24..32].copy_from_slice(&index_offset.to_le_bytes());
    out[32..40].copy_from_slice(&data_offset.to_le_bytes());

    out.extend_from_slice(meta_bytes);
    out.extend_from_slice(&tensor_index);
    out.extend_from_slice(&tensor_data);
    out
}

fn compile_wasm_fixture() -> Vec<u8> {
    let fixture_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wasm32-engine");
    let manifest = fixture_dir.join("Cargo.toml");
    let target_dir = tempfile::tempdir().expect("create tempdir for wasm32 fixture target");
    let status = Command::new("cargo")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .args([
            "build",
            "--locked",
            "--manifest-path",
            manifest.to_str().unwrap(),
            "--target",
            "wasm32-unknown-unknown",
            "--target-dir",
            target_dir.path().to_str().unwrap(),
            "--release",
        ])
        .status()
        .expect("failed to invoke cargo for wasm32 fixture");
    assert!(status.success(), "wasm32 fixture build failed");

    let wasm_path = target_dir
        .path()
        .join("wasm32-unknown-unknown/release/wasm32_engine_fixture.wasm");
    std::fs::read(&wasm_path).expect("read wasm")
}

fn wasmi_engine() -> Engine {
    let mut cfg = Config::default();
    cfg.wasm_simd(true);
    Engine::new(&cfg)
}

fn run_in_wasmi(
    wasm_bytes: &[u8],
    apr_bytes: &[u8],
    fn_name: &str,
    prompt_tok: u32,
    max_tokens: usize,
) -> Vec<u32> {
    let engine = wasmi_engine();
    let module = Module::new(&engine, wasm_bytes).expect("wasmi module");
    let mut store = Store::new(&engine, ());
    let mut linker = <Linker<()>>::new(&engine);

    for import in module.imports() {
        let module_name = import.module().to_string();
        let field_name = import.name().to_string();
        let err_msg = format!("unexpected host import called: {module_name}::{field_name}");
        if let Some(func_ty) = import.ty().func() {
            let ty = func_ty.clone();
            linker
                .func_new(
                    &module_name,
                    &field_name,
                    ty,
                    move |_: Caller<'_, ()>, _params, _results| {
                        Err(wasmi::Error::new(err_msg.clone()))
                    },
                )
                .expect("define trap import");
        }
    }

    let instance = linker
        .instantiate_and_start(&mut store, &module)
        .expect("instantiate_and_start");

    let memory = instance.get_memory(&store, "memory").expect("memory");
    let alloc = instance
        .get_typed_func::<u32, u32>(&store, "alloc")
        .expect("alloc");
    let run_fn = instance
        .get_typed_func::<(u32, u32, u32, u32, u32), i32>(&store, fn_name)
        .expect(fn_name);

    let in_ptr = alloc
        .call(&mut store, apr_bytes.len() as u32)
        .expect("alloc in");
    memory
        .write(&mut store, in_ptr as usize, apr_bytes)
        .expect("write apr");

    let out_cap = (max_tokens + 1) * 4;
    let out_ptr = alloc.call(&mut store, out_cap as u32).expect("alloc out");

    let count = run_fn
        .call(
            &mut store,
            (
                in_ptr,
                apr_bytes.len() as u32,
                prompt_tok,
                max_tokens as u32,
                out_ptr,
            ),
        )
        .expect("run_fn trapped");
    assert!(count > 0, "{fn_name} returned error code {count}");

    let mut out_bytes = vec![0u8; (count as usize) * 4];
    memory
        .read(&store, out_ptr as usize, &mut out_bytes)
        .expect("read out");
    out_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn wasm32_engine_parity_expanded_and_packed() {
    let wasm_bytes = compile_wasm_fixture();
    let apr_bytes = build_tiny_f16_apr();

    let prompt_tok = 1u32;
    let max_tokens = 3usize;

    // Native expanded
    let native_expanded = AprTransformer::from_apr_bytes(&apr_bytes).expect("native expanded load");
    let native_expanded_tokens = native_expanded
        .generate_with_cache(
            &[prompt_tok],
            &GenerateConfig {
                max_tokens,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .expect("native expanded generate");

    // Native packed
    let mapped = MappedAprModel::from_bytes(apr_bytes.clone()).expect("native mapped from_bytes");
    let native_packed = OwnedQuantizedModel::from_apr(&mapped).expect("native packed load");
    let native_packed_tokens = native_packed
        .generate_with_cache(
            &[prompt_tok],
            &QuantizedGenerateConfig {
                max_tokens,
                temperature: 0.0,
                top_k: 1,
                ..Default::default()
            },
        )
        .expect("native packed generate");

    // Wasm32 expanded & packed in wasmi
    let wasm_expanded_tokens = run_in_wasmi(
        &wasm_bytes,
        &apr_bytes,
        "run_expanded",
        prompt_tok,
        max_tokens,
    );
    let wasm_packed_tokens = run_in_wasmi(
        &wasm_bytes,
        &apr_bytes,
        "run_packed",
        prompt_tok,
        max_tokens,
    );
    assert_eq!(
        wasm_expanded_tokens, native_expanded_tokens,
        "expanded route token mismatch"
    );
    assert_eq!(
        wasm_packed_tokens, native_packed_tokens,
        "packed route token mismatch"
    );

    // Large Q4K GEMV (>= 8_000_000 elements) must run serially on wasm32 without spawning threads
    let engine = wasmi_engine();
    let module = Module::new(&engine, &wasm_bytes).expect("wasmi module");
    let mut store = Store::new(&engine, ());
    let mut linker = <Linker<()>>::new(&engine);
    for import in module.imports() {
        let m = import.module().to_string();
        let f = import.name().to_string();
        let msg = format!("unexpected host import: {m}::{f}");
        if let Some(ty) = import.ty().func() {
            linker
                .func_new(&m, &f, ty.clone(), move |_, _, _| {
                    Err(wasmi::Error::new(msg.clone()))
                })
                .expect("define trap import");
        }
    }
    let inst = linker
        .instantiate_and_start(&mut store, &module)
        .expect("instantiate_and_start");
    let large_gemv = inst
        .get_typed_func::<(), i32>(&store, "run_large_q4k_gemv")
        .expect("run_large_q4k_gemv");
    let out_len = large_gemv
        .call(&mut store, ())
        .expect("run_large_q4k_gemv trapped on wasm32 (thread spawn?)");
    assert_eq!(out_len, 32_768);
}
