use realizar::apr::MappedAprModel;
use realizar::apr_transformer::{AprTransformer, GenerateConfig};
use realizar::gguf::{OwnedQuantizedModel, QuantizedGenerateConfig};

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn run_expanded(
    ptr: *const u8,
    len: usize,
    prompt_tok: u32,
    max_tokens: usize,
    out_ptr: *mut u32,
) -> i32 {
    let bytes = std::slice::from_raw_parts(ptr, len);
    let Ok(model) = AprTransformer::from_apr_bytes(bytes) else {
        return -1;
    };
    let cfg = GenerateConfig {
        max_tokens,
        temperature: 0.0,
        ..Default::default()
    };
    let Ok(tokens) = model.generate_with_cache(&[prompt_tok], &cfg) else {
        return -2;
    };
    let count = tokens.len().min(max_tokens + 1);
    std::ptr::copy_nonoverlapping(tokens.as_ptr(), out_ptr, count);
    count as i32
}

#[no_mangle]
pub unsafe extern "C" fn run_packed(
    ptr: *const u8,
    len: usize,
    prompt_tok: u32,
    max_tokens: usize,
    out_ptr: *mut u32,
) -> i32 {
    let bytes = std::slice::from_raw_parts(ptr, len).to_vec();
    let Ok(mapped) = MappedAprModel::from_bytes(bytes) else {
        return -1;
    };
    let Ok(model) = OwnedQuantizedModel::from_apr(&mapped) else {
        return -2;
    };
    let cfg = QuantizedGenerateConfig {
        max_tokens,
        temperature: 0.0,
        top_k: 1,
        ..Default::default()
    };
    let Ok(tokens) = model.generate_with_cache(&[prompt_tok], &cfg) else {
        return -3;
    };
    let count = tokens.len().min(max_tokens + 1);
    std::ptr::copy_nonoverlapping(tokens.as_ptr(), out_ptr, count);
    count as i32
}

/// Crosses the 8_000_000-element threshold in `trueno::backends::q4k::matmul_q4k_f32`
/// (32768 x 256 = 8_388_608 elements) to prove wasm32 never spawns threads on large matrices.
#[no_mangle]
pub extern "C" fn run_large_q4k_gemv() -> i32 {
    let out_dim = 32_768usize;
    let in_dim = 256usize;
    let q4k_data = vec![0u8; out_dim * 144];
    let input = vec![0.0f32; in_dim];
    let out = trueno::backends::q4k::matmul_q4k_f32(&q4k_data, &input, out_dim, in_dim);
    out.len() as i32
}
