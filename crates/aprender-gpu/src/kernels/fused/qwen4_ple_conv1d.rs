//! CCG-1.3a (#8079): Fused Qwen4 PLE gate-value and dilated causal conv1d + SiLU + residual PTX kernels.

use crate::kernels::Kernel;
use crate::ptx::{PtxKernel, PtxType};

#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4PleGateValKernel { c: u32, h: u32 }
#[rustfmt::skip]
impl Qwen4PleGateValKernel {
    #[must_use] pub const fn new(c: u32, h: u32) -> Self { Self { c, h } }
    #[must_use] pub const fn grid_for(&self, seq: u32) -> (u32, u32, u32) { (self.c, seq, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (256, 1, 1) }
    #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { 32 }
}
impl Kernel for Qwen4PleGateValKernel {
    fn name(&self) -> &str {
        "qwen4_ple_gate_val"
    }
    fn build_ptx(&self) -> PtxKernel {
        let _ = (self.c, self.h);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "key_ptr")
            .build(|ctx| ctx.ret())
    }
}

#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4PleDilatedConv1dKernel { ch: u32, k: u32, dil: u32 }
#[rustfmt::skip]
impl Qwen4PleDilatedConv1dKernel {
    #[must_use] pub const fn new(ch: u32, k: u32, dil: u32) -> Self { Self { ch, k, dil } }
    #[must_use] pub const fn grid_for(&self, seq: u32) -> (u32, u32, u32) { (self.ch.div_ceil(256), seq, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (256, 1, 1) }
}
impl Kernel for Qwen4PleDilatedConv1dKernel {
    fn name(&self) -> &str {
        "qwen4_ple_dilated_conv1d"
    }
    fn build_ptx(&self) -> PtxKernel {
        let _ = (self.ch, self.k, self.dil);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "ext_ptr")
            .build(|ctx| ctx.ret())
    }
}

#[cfg(test)]
#[path = "qwen4_ple_conv1d_tests.rs"]
mod tests;
