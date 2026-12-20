//! Tests pinning that `BatchedFusedResidualRmsNormKernel` PTX emission is
//! host-architecture-independent (not gated to `x86_64`) so `aarch64` hosts
//! such as Blackwell GB10 (`gx10`) emit PTX instead of returning `None`.

fn strip_code_lines(src: &str) -> Vec<&str> {
    src.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
        .collect()
}

#[test]
fn kernels_rs_imports_batched_fused_residual_rmsnorm_unconditionally() {
    let src = include_str!("cuda/kernels.rs");
    let lines = strip_code_lines(src);

    let x86_idx = lines
        .iter()
        .position(|line| *line == "#[cfg(target_arch = \"x86_64\")]")
        .expect("x86_64 WMMA import gate must remain present");

    let unconditional_block = lines[..x86_idx].join(" ");
    assert!(
        unconditional_block.contains("BatchedFusedResidualRmsNormKernel"),
        "BatchedFusedResidualRmsNormKernel must be imported unconditionally in cuda/kernels.rs"
    );

    let x86_block = lines[x86_idx..].join(" ");
    assert!(
        !x86_block.contains("BatchedFusedResidualRmsNormKernel"),
        "BatchedFusedResidualRmsNormKernel must not be gated under #[cfg(target_arch = \"x86_64\")]"
    );
    assert!(
        x86_block.contains("InterleavedWmmaQ4KGemmKernel")
            && x86_block.contains("W4a16WmmaQ4KGemmKernel"),
        "WMMA kernels must remain gated under #[cfg(target_arch = \"x86_64\")]"
    );
}

#[test]
fn gemm_ptx_dispatch_emits_batched_fused_residual_rmsnorm_on_all_arches() {
    let src = include_str!("cuda/kernels_generate_gemm_cuda.rs");
    let lines = strip_code_lines(src);

    let start = lines
        .iter()
        .position(|line| line.starts_with("KernelType::BatchedPerHeadRmsNorm"))
        .expect("BatchedPerHeadRmsNorm arm not found");
    let end = lines[start..]
        .iter()
        .position(|line| line.starts_with("KernelType::FusedResidualRmsNorm"))
        .map(|offset| start + offset)
        .expect("FusedResidualRmsNorm arm not found");

    let actual: Vec<&str> = lines[start..end].to_vec();
    let expected = vec![
        "KernelType::BatchedPerHeadRmsNorm { head_dim, num_heads, batch, epsilon } => {",
        "PerHeadRmsNormKernel::new(*head_dim, *num_heads).with_epsilon(*epsilon).with_batch(*batch).emit_ptx_for_target(target)",
        "},",
        "KernelType::BatchedFusedResidualRmsNorm { hidden_size, batch_size, epsilon } => {",
        "BatchedFusedResidualRmsNormKernel::new(*hidden_size, *batch_size).with_epsilon(*epsilon).emit_ptx_for_target(target)",
        "},",
    ];
    assert_eq!(
        actual, expected,
        "BatchedFusedResidualRmsNorm dispatch arm must be unconditional (no x86_64 cfg gate or None fallback)"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn batched_fused_residual_rmsnorm_emits_portable_non_wmma_ptx_for_blackwell_and_ada() {
    use crate::cuda::{CudaKernels, KernelType};

    let kt = KernelType::BatchedFusedResidualRmsNorm {
        hidden_size: 1536,
        batch_size: 1,
        epsilon: 1e-6,
    };

    for target in ["sm_89", "sm_100", "sm_120"] {
        let kernels = CudaKernels {
            sm_target: target.to_string(),
        };
        assert_eq!(kernels.kernel_name(&kt), "batched_fused_residual_rmsnorm");
        let ptx = kernels.generate_ptx(&kt);
        assert!(
            ptx.contains(&format!(".target {target}")),
            "expected .target {target} in emitted PTX"
        );
        assert!(
            ptx.contains(".visible .entry batched_fused_residual_rmsnorm("),
            "missing batched_fused_residual_rmsnorm entry for {target}"
        );
        assert!(
            !ptx.contains("wmma."),
            "BatchedFusedResidualRmsNorm must stay portable scalar/warp PTX (no wmma)"
        );
    }
}
