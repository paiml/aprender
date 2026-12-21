//! Default-CI PTX structural regression pin for `Qwen4Bf16Gemv1Kernel` (P4 / #8079).

use trueno_gpu::kernels::{Kernel, Qwen4Bf16Gemv1Kernel};

#[test]
fn qwen4_bf16_gemv1_ptx_pins_params_64bit_offset_and_warp_reduce() {
    let k = Qwen4Bf16Gemv1Kernel;
    assert_eq!(k.name(), "qwen4_bf16_gemv1");

    let ptx = k.emit_ptx();
    assert!(ptx.contains(".entry qwen4_bf16_gemv1"));
    assert!(ptx.contains(".shared .align"));

    // Exact 5 `.param` declarations in exact ABI order matching `bf16_gemv1_kernel_args`.
    let params: Vec<&str> = ptx
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with(".param "))
        .collect();
    assert_eq!(params.len(), 5, "expected 5 params, got {params:?}");
    assert!(params[0].contains(".u64") && params[0].contains("w_bf16_ptr"));
    assert!(params[1].contains(".u64") && params[1].contains("x_ptr"));
    assert!(params[2].contains(".u64") && params[2].contains("out_ptr"));
    assert!(params[3].contains(".u32") && params[3].contains("k_dim"));
    assert!(params[4].contains(".u32") && params[4].contains("n_dim"));

    // 64-bit row offset (`mul.wide.u32` + `*2`), BF16 unpack (`shl.b32`), FMA,
    // and warp shfl reduction [16,8,4,2,1] with 0xffffffff.
    assert!(ptx.contains("mul.wide.u32 "), "must use 64-bit row*k_dim");
    assert!(ptx.contains("shl.b32 "));
    assert!(ptx.contains("fma.rn.f32 "));
    let shfl_deltas: Vec<u32> = ptx
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("shfl.sync.down."))
        .map(|l| {
            let parts: Vec<&str> = l
                .split(',')
                .map(|s| s.trim().trim_end_matches(';'))
                .collect();
            let mask = parts[4].to_ascii_lowercase();
            assert!(mask == "0xffffffff" || mask == "4294967295");
            parts[2].parse::<u32>().expect("numeric shfl delta")
        })
        .collect();
    assert_eq!(shfl_deltas, vec![16, 8, 4, 2, 1]);
}
