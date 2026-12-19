//! Q4-QLORA-07b (#8079): Tensor Core QLoRA trainer layer combining streaming NF4->FP16
//! dequant (1 reusable scratch buffer), cuBLAS Tensor Core GEMMs, fused device MSE grad,
//! and 3-microsecond `Qwen4FusedAdamwStepKernel` with zero mid-step host synchronization.
#[cfg(feature = "cuda")]
#[rustfmt::skip]
use crate::{
    driver::{CublasHandle, CudaContext, CudaModule, CudaStream, GemmOp, GpuBuffer, LaunchConfig},
    error::GpuError,
    kernels::fused::{
        mse_loss_and_grad, qwen4_qlora_trainer::validate_qlora_layer_dims, QloraHyperparams,
        Qwen4F32ToF16Kernel, Qwen4FusedAdamwStepKernel, Qwen4MseGradF16Kernel,
        Qwen4Nf4DequantF16Kernel,
    },
    kernels::Kernel,
};

/// Exact VRAM byte estimate for [`Qwen4QloraTensorCoreLayer`] (incl. 1 reusable FP16 scratch; saturates at `u64::MAX`).
#[must_use]
#[rustfmt::skip]
pub fn estimate_tc_qlora_vram_bytes(m: u32, n: u32, k: u32, r: u32) -> u64 {
    let (m, n, k, r) = (u128::from(m), u128::from(n), u128::from(k), u128::from(r));
    let tot = (n * (k / 2) + n * (k / 64) * 4) + (n * k * 2) + ((2 * (m * k + m * n) + m * n) * 4 + (m * k + m * n) * 2) + (4 * (r * k + n * r) * 4 + 2 * m * r * 4);
    u64::try_from(tot).unwrap_or(u64::MAX)
}
/// Checked cuBLAS `i32` dims and `u32` kernel element counts `(mi, ni, ki, ri, mk, mn, rk, nr)`.
#[rustfmt::skip]
pub fn validate_tc_qlora_dims(m: u32, n: u32, k: u32, r: u32) -> Result<(i32, i32, i32, i32, u32, u32, u32, u32), &'static str> {
    let (mi, ni, ki, ri) = (i32::try_from(m).ok(), i32::try_from(n).ok(), i32::try_from(k).ok(), i32::try_from(r).ok());
    let (Some(mi), Some(ni), Some(ki), Some(ri)) = (mi, ni, ki, ri) else { return Err("dim exceeds i32::MAX"); };
    let (Some(mk), Some(mn), Some(rk), Some(nr)) = (m.checked_mul(k), m.checked_mul(n), r.checked_mul(k), n.checked_mul(r)) else { return Err("element count overflows u32"); };
    if (u64::from(n) * u64::from(k)) / 2 > u32::MAX as u64 { return Err("nf4 packed bytes overflow u32"); }
    Ok((mi, ni, ki, ri, mk, mn, rk, nr))
}
/// Summary of a multi-step device-resident Tensor Core QLoRA run.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QloraRunSummary { pub steps: u32, pub loss_initial: f32, pub loss_final: f32, pub elapsed_s: f64 }

#[cfg(feature = "cuda")]
#[rustfmt::skip]
fn launch_adamw_tc(
    stream: &CudaStream, module: &mut CudaModule, cfg: &LaunchConfig,
    p: &GpuBuffer<f32>, g: &GpuBuffer<f32>, m: &GpuBuffer<f32>, v: &GpuBuffer<f32>,
    lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, mut bc1: f32, mut bc2: f32,
) -> Result<(), GpuError> {
    let (mut pp, mut pg, mut pm, mut pv) = (p.as_ptr(), g.as_ptr(), m.as_ptr(), v.as_ptr());
    let (mut lr, mut b1, mut b2, mut eps, mut wd) = (lr, b1, b2, eps, wd);
    let mut args: [*mut std::ffi::c_void; 11] = [
        (&raw mut pp).cast(), (&raw mut pg).cast(), (&raw mut pm).cast(), (&raw mut pv).cast(),
        (&raw mut lr).cast(), (&raw mut b1).cast(), (&raw mut b2).cast(), (&raw mut eps).cast(),
        (&raw mut wd).cast(), (&raw mut bc1).cast(), (&raw mut bc2).cast(),
    ];
    unsafe { stream.launch_kernel(module, "qwen4_fused_adamw_step", cfg, &mut args) }
}

/// Tensor Core QLoRA linear layer (zero mid-step host sync, streaming NF4->FP16 scratch).
#[cfg(feature = "cuda")]
#[rustfmt::skip]
pub struct Qwen4QloraTensorCoreLayer {
    m: i32, n: i32, k: i32, r: i32, lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, scale: f32, step: u32,
    stream: CudaStream, cublas: CublasHandle,
    dq_mod: CudaModule, cast_mod: CudaModule, mse_mod: CudaModule, opt_a_mod: CudaModule, opt_b_mod: CudaModule,
    dq_cfg: LaunchConfig, cast_cfg: LaunchConfig, mse_cfg: LaunchConfig, opt_a_cfg: LaunchConfig, opt_b_cfg: LaunchConfig,
    d_w: GpuBuffer<u8>, d_s: GpuBuffer<f32>, d_w_f16: GpuBuffer<u16>,
    d_a: GpuBuffer<f32>, d_b: GpuBuffer<f32>, d_da: GpuBuffer<f32>, d_db: GpuBuffer<f32>,
    d_ma: GpuBuffer<f32>, d_va: GpuBuffer<f32>, d_mb: GpuBuffer<f32>, d_vb: GpuBuffer<f32>,
    d_x: GpuBuffer<f32>, d_x_f16: GpuBuffer<u16>, d_t: GpuBuffer<f32>, d_y: GpuBuffer<f32>,
    d_dy: GpuBuffer<f32>, d_dy_f16: GpuBuffer<u16>, d_dx: GpuBuffer<f32>, d_h: GpuBuffer<f32>, d_g: GpuBuffer<f32>,
}

#[cfg(feature = "cuda")]
#[rustfmt::skip]
impl Qwen4QloraTensorCoreLayer {
    /// Allocate device buffers, compile PTX modules, and bind a Tensor Core cuBLAS handle.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &CudaContext, m: u32, n: u32, k: u32,
        w_nf4: &[u8], scales: &[f32], init_a: &[f32], init_b: &[f32], hp: QloraHyperparams,
    ) -> Result<Self, GpuError> {
        let r = hp.lora_rank();
        validate_qlora_layer_dims(m, n, k, r, w_nf4.len(), scales.len(), init_a.len(), init_b.len())
            .map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
        let (mi, ni, ki, ri, mk, mn, rk, nr) = validate_tc_qlora_dims(m, n, k, r)
            .map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
        let (mu, nu, ku, ru) = (m as usize, n as usize, k as usize, r as usize);
        let stream = CudaStream::new(ctx)?;
        let cublas = CublasHandle::new_with_tensor_cores(ctx)?;
        cublas.set_stream(&stream)?;
        let (kdq, kcast, kmse) = (Qwen4Nf4DequantF16Kernel::new(n, k), Qwen4F32ToF16Kernel::new(mk), Qwen4MseGradF16Kernel::new(mn));
        let (ka, kb) = (Qwen4FusedAdamwStepKernel::new(rk), Qwen4FusedAdamwStepKernel::new(nr));
        let lc = |g, b| LaunchConfig { grid: g, block: b, shared_mem: 0 };
        let zf = |len| GpuBuffer::from_host(ctx, &vec![0.0f32; len]);
        let zh = |len| GpuBuffer::from_host(ctx, &vec![0u16; len]);
        let (lr, b1, b2, eps, wd) = hp.opt_params();
        Ok(Self {
            m: mi, n: ni, k: ki, r: ri,
            lr, b1, b2, eps, wd, scale: hp.lora_scale(), step: 0,
            stream, cublas,
            dq_mod: CudaModule::from_ptx(ctx, &kdq.emit_ptx())?, cast_mod: CudaModule::from_ptx(ctx, &kcast.emit_ptx())?,
            mse_mod: CudaModule::from_ptx(ctx, &kmse.emit_ptx())?, opt_a_mod: CudaModule::from_ptx(ctx, &ka.emit_ptx())?,
            opt_b_mod: CudaModule::from_ptx(ctx, &kb.emit_ptx())?, dq_cfg: lc(kdq.grid(), kdq.block()),
            cast_cfg: lc(kcast.grid(), kcast.block()), mse_cfg: lc(kmse.grid(), kmse.block()),
            opt_a_cfg: lc(ka.grid(), ka.block()), opt_b_cfg: lc(kb.grid(), kb.block()),
            d_w: GpuBuffer::from_host(ctx, w_nf4)?, d_s: GpuBuffer::from_host(ctx, scales)?, d_w_f16: zh(nu * ku)?,
            d_a: GpuBuffer::from_host(ctx, init_a)?, d_b: GpuBuffer::from_host(ctx, init_b)?,
            d_da: zf(ru * ku)?, d_db: zf(nu * ru)?, d_ma: zf(ru * ku)?, d_va: zf(ru * ku)?,
            d_mb: zf(nu * ru)?, d_vb: zf(nu * ru)?, d_x: zf(mu * ku)?, d_x_f16: zh(mu * ku)?,
            d_t: zf(mu * nu)?, d_y: zf(mu * nu)?, d_dy: zf(mu * nu)?, d_dy_f16: zh(mu * nu)?,
            d_dx: zf(mu * ku)?, d_h: zf(mu * ru)?, d_g: zf(mu * ru)?,
        })
    }

    /// Override learning rate and weight decay (for fast convergence tests).
    pub fn set_opt(&mut self, lr: f32, wd: f32) { self.lr = lr; self.wd = wd; }
    /// Return configured AdamW optimizer tuple `(lr, beta1, beta2, eps, weight_decay)`.
    #[must_use] pub const fn opt_params(&self) -> (f32, f32, f32, f32, f32) { (self.lr, self.b1, self.b2, self.eps, self.wd) }

    fn enqueue_forward_device(&mut self) -> Result<(), GpuError> {
        let (m, n, k, r, sc) = (self.m, self.n, self.k, self.r, self.scale);
        let (mut pw, mut ps, mut pw16) = (self.d_w.as_ptr(), self.d_s.as_ptr(), self.d_w_f16.as_ptr());
        let mut dq_a: [*mut std::ffi::c_void; 3] = [(&raw mut pw).cast(), (&raw mut ps).cast(), (&raw mut pw16).cast()];
        unsafe { self.stream.launch_kernel(&mut self.dq_mod, "qwen4_nf4_dequant_f16", &self.dq_cfg, &mut dq_a)?; }
        self.cublas.gemm_f16_to_f32(GemmOp::Trans, GemmOp::NoTrans, n, m, k, 1.0, self.d_w_f16.as_ptr(), k, self.d_x_f16.as_ptr(), k, 0.0, self.d_y.as_ptr(), n)?;
        self.cublas.gemm_f32(GemmOp::Trans, GemmOp::NoTrans, r, m, k, 1.0, self.d_a.as_ptr(), k, self.d_x.as_ptr(), k, 0.0, self.d_h.as_ptr(), r)?;
        self.cublas.gemm_f32(GemmOp::Trans, GemmOp::NoTrans, n, m, r, sc, self.d_b.as_ptr(), r, self.d_h.as_ptr(), r, 1.0, self.d_y.as_ptr(), n)?;
        Ok(())
    }

    /// Enqueue one full QLoRA step (dequant -> fwd -> MSE grad -> bwd dX/dA/dB -> AdamW) with ZERO host sync.
    pub fn enqueue_step_device(&mut self) -> Result<(), GpuError> {
        let (m, n, k, r, sc) = (self.m, self.n, self.k, self.r, self.scale);
        self.enqueue_forward_device()?;
        let (mut py, mut pt, mut pdy, mut pdy16, mut mse_sc) = (self.d_y.as_ptr(), self.d_t.as_ptr(), self.d_dy.as_ptr(), self.d_dy_f16.as_ptr(), 2.0f32 / (m as f32 * n as f32));
        let mut mse_a: [*mut std::ffi::c_void; 5] = [(&raw mut py).cast(), (&raw mut pt).cast(), (&raw mut pdy).cast(), (&raw mut pdy16).cast(), (&raw mut mse_sc).cast()];
        unsafe { self.stream.launch_kernel(&mut self.mse_mod, "qwen4_mse_grad_f16", &self.mse_cfg, &mut mse_a)?; }
        self.cublas.gemm_f16_to_f32(GemmOp::NoTrans, GemmOp::NoTrans, k, m, n, 1.0, self.d_w_f16.as_ptr(), k, self.d_dy_f16.as_ptr(), n, 0.0, self.d_dx.as_ptr(), k)?;
        self.cublas.gemm_f32(GemmOp::NoTrans, GemmOp::NoTrans, r, m, n, 1.0, self.d_b.as_ptr(), r, self.d_dy.as_ptr(), n, 0.0, self.d_g.as_ptr(), r)?;
        self.cublas.gemm_f32(GemmOp::NoTrans, GemmOp::NoTrans, k, m, r, sc, self.d_a.as_ptr(), k, self.d_g.as_ptr(), r, 1.0, self.d_dx.as_ptr(), k)?;
        self.cublas.gemm_f32(GemmOp::NoTrans, GemmOp::Trans, k, r, m, sc, self.d_x.as_ptr(), k, self.d_g.as_ptr(), r, 0.0, self.d_da.as_ptr(), k)?;
        self.cublas.gemm_f32(GemmOp::NoTrans, GemmOp::Trans, r, n, m, sc, self.d_h.as_ptr(), r, self.d_dy.as_ptr(), n, 0.0, self.d_db.as_ptr(), r)?;
        self.step = self.step.checked_add(1).ok_or_else(|| GpuError::InvalidLaunchConfig("step overflow".into()))?;
        let (bc1, bc2) = Qwen4FusedAdamwStepKernel::bias_correction_inverses(self.b1, self.b2, self.step)
            .map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
        launch_adamw_tc(&self.stream, &mut self.opt_a_mod, &self.opt_a_cfg, &self.d_a, &self.d_da, &self.d_ma, &self.d_va, self.lr, self.b1, self.b2, self.eps, self.wd, bc1, bc2)?;
        launch_adamw_tc(&self.stream, &mut self.opt_b_mod, &self.opt_b_cfg, &self.d_b, &self.d_db, &self.d_mb, &self.d_vb, self.lr, self.b1, self.b2, self.eps, self.wd, bc1, bc2)?;
        Ok(())
    }
    fn stage_inputs(&mut self, x: &[f32], target: &[f32], steps: u32) -> Result<usize, GpuError> {
        let (mu, nu, ku) = (self.m as usize, self.n as usize, self.k as usize);
        if steps == 0 || x.len() != mu * ku || target.len() != mu * nu {
            return Err(GpuError::InvalidLaunchConfig("invalid steps or x/target length".into()));
        }
        self.d_x.copy_from_host(x)?;
        self.d_t.copy_from_host(target)?;
        let (mut px, mut px16) = (self.d_x.as_ptr(), self.d_x_f16.as_ptr());
        let mut ca: [*mut std::ffi::c_void; 2] = [(&raw mut px).cast(), (&raw mut px16).cast()];
        unsafe { self.stream.launch_kernel(&mut self.cast_mod, "qwen4_f32_to_f16", &self.cast_cfg, &mut ca)?; }
        self.stream.synchronize()?;
        Ok(mu * nu)
    }
    /// Stage `x`/`target` once, execute `steps` zero-sync Tensor Core QLoRA steps, and measure loss + wall time.
    pub fn run_steps_mse(&mut self, x: &[f32], target: &[f32], steps: u32) -> Result<QloraRunSummary, GpuError> {
        let mut y = vec![0.0f32; self.stage_inputs(x, target, steps)?];
        self.enqueue_forward_device()?;
        self.stream.synchronize()?;
        self.d_y.copy_to_host(&mut y)?;
        let (loss_initial, _) = mse_loss_and_grad(&y, target).map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
        let t0 = std::time::Instant::now();
        for _ in 0..steps { self.enqueue_step_device()?; }
        self.stream.synchronize()?;
        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
        self.enqueue_forward_device()?;
        self.stream.synchronize()?;
        self.d_y.copy_to_host(&mut y)?;
        let (loss_final, _) = mse_loss_and_grad(&y, target).map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
        Ok(QloraRunSummary { steps, loss_initial, loss_final, elapsed_s })
    }
    /// Stage `x`/`target` once, execute `steps` Tensor Core QLoRA steps, and return the full per-step MSE loss curve + elapsed seconds.
    pub fn run_steps_mse_curve(&mut self, x: &[f32], target: &[f32], steps: u32) -> Result<(Vec<f32>, f64), GpuError> {
        let mut y = vec![0.0f32; self.stage_inputs(x, target, steps)?];
        let mut curve = Vec::with_capacity(steps as usize);
        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            self.enqueue_step_device()?;
            self.stream.synchronize()?;
            self.d_y.copy_to_host(&mut y)?;
            let (loss, _) = mse_loss_and_grad(&y, target).map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
            curve.push(loss);
        }
        Ok((curve, t0.elapsed().as_secs_f64().max(1e-9)))
    }

    /// Download frozen NF4 packed weights (for verifying zero base-weight mutation).
    pub fn base_nf4_host(&self) -> Result<Vec<u8>, GpuError> {
        let mut out = vec![0u8; self.n as usize * (self.k as usize / 2)];
        self.d_w.copy_to_host(&mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "qwen4_qlora_tc_layer_tests.rs"]
mod tests;
