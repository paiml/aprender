//! Writes the PTX that `scripts/volta/check.sh` checks. A test tool; it needs no GPU.
//! The sizes are the ones `scripts/volta/rows.sh` passes.
#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};
use trueno_gpu::kernels::backward::{GemmBackwardAKernel, RmsNormBackwardKernel};
use trueno_gpu::kernels::*;

#[test]
#[ignore = "run by scripts/volta/check.sh"]
fn write_ptx_for_volta() {
    let dir = std::env::var_os("VOLTA_PTX_DIR").map_or_else(
        || Path::new(env!("CARGO_TARGET_TMPDIR")).join("volta-ptx"),
        PathBuf::from,
    );
    std::fs::create_dir_all(&dir).expect("PTX folder");
    let write = |name: &str, kernel: &dyn Kernel| {
        std::fs::write(dir.join(format!("{name}.ptx")), kernel.emit_ptx()).expect("write PTX");
    };
    write("add", &ResidualAddKernel::new(64));
    write("softmax", &SoftmaxKernel::new(64));
    write("rmsnorm", &RmsNormKernel::new(64));
    write("gemv_f32", &GemvKernel::new(16, 4));
    write("gemm_naive", &GemmKernel::naive(8, 8, 8));
    write("gemm_tiled", &GemmKernel::tiled(8, 8, 8, 4));
    write("q4k_basic", &Q4KGemvKernel::new(256, 4));
    let tiled = TiledQ4KGemvKernel::new(256, 4);
    write("q4k_tiled", &tiled.clone().with_outputs_per_block(4));
    write("q4k_tiled1", &tiled.with_outputs_per_block(1));
    write("q4k_coalesced", &CoalescedQ4KGemvKernel::new(256, 4));
    write("q4k_mwv", &MultiWarpVectorizedQ4KGemvKernel::new(256, 4));
    write("adamw", &AdamWStepKernel::new(64));
    write("gemm_bwd_a", &GemmBackwardAKernel::new(4, 4, 4));
    write("rmsnorm_bwd", &RmsNormBackwardKernel::new(2, 32, 1e-5));
}
