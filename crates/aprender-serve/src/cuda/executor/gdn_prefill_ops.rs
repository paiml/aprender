//! PMAT-3596 (#3596): executor wrappers for the Qwen3.5 hybrid's batched prefill.
//!
//! Three groups:
//!
//! 1. **Projections as GEMMs.** [`CudaExecutor::qwen35_project_rows`] dequantizes one
//!    weight into the shared f32 scratch and runs a cuBLAS SGEMM over `rows` activation
//!    rows. This path is f32 end to end — deliberately NOT `cublas_prefill_gemm`, whose
//!    default on sm_89+ is FP8 and whose other legs are FP16/WMMA/DP4A: the hybrid feeds
//!    its projections into a recurrence, which compounds low-precision activation error
//!    (`Qwen35CudaModel::pin_float_gemv` documents the measured DP4A failure). The
//!    handle is `CUBLAS_PEDANTIC_MATH` (no TF32), so SGEMM here is fp32 in and out.
//!    #4313 adds legs, chosen by `APR_QWEN35_PREFILL_GEMM`:
//!    - `f16` caches each weight once as fp16 (prewarmed at load when it fits in
//!      VRAM) and runs `gemm_f16_to_f32` (fp16 in, fp32 accumulate and out) on its own
//!      tensor-op handle. The recurrence still reads fp32 outputs, and only the GEMM
//!      inputs round to fp16 (10-bit mantissa, unlike DP4A's 8-bit activations).
//!    - `dp4a` runs the Q4K int8 GEMM, measured slower than f32, and carries the
//!      #3513 hazard.
//!    - `f32` is this path, unchanged, and the escape hatch.
//!    `f16` is the default (operator, 2026-09-25) and runs only where the prewarm
//!    completed; a host without the VRAM, or a failed prewarm, keeps the f32 path.
//! 2. **The row-batched Gated `DeltaNet` kernels** (`aprender-gpu` `kernels/gdn`): the
//!    chunk-resident delta-rule scan, conv1d over a chunk, and the row twins of the L2
//!    norm, gates and partial RoPE. Each is bitwise-equal to `T` launches of its
//!    per-token twin (measured, in `aprender-gpu`).
//! 3. **Causal attention over the resident KV cache** for a chunk of queries:
//!    QKᵀ → causal mask + softmax → PV, the dense prefill's cuBLAS pattern
//!    (`prefill_attention_cublas`) applied to the Qwen3.5 cache, whose
//!    `[pos][num_kv_heads * head_dim]` rows are already the packed layout cuBLAS reads
//!    with `lda = kv_dim`. cuBLAS has no `head_dim <= 128` limit, which is what keeps
//!    the 256-wide Qwen3.5 heads off every other prefill attention kernel.
//!
//! Every launch here records itself while a graph is being recorded, as every GDN
//! decode op does: the batched decode step (#5279) runs the `_rows`/`_slots`
//! kernels under its capture. Prefill never runs while a recording is on.

use super::*;
use trueno_gpu::kernels::gdn::{
    CausalConv1dSiluSeqKernel, CausalConv1dSiluSlotsKernel, DeltaRuleChunkScanKernel,
    DeltaRuleSlotsKernel, GdnGatesRowsKernel, PartialNeoxRopeRowsKernel, PerHeadL2NormRowsKernel,
    PrefillFlashAttention256Kernel, FLASH_HEAD_DIM,
};
use trueno_gpu::kernels::{
    F16DequantKernel, Iq4XsDequantKernel, Q4KDequantKernel, Q5KDequantKernel, Q6KDequantKernel,
    Q8_0DequantKernel,
};

impl CudaExecutor {
    /// Compile `kernel` for this device's target once, cached under `key`.
    pub(super) fn qp_prepare<K: Kernel>(&mut self, key: &str, kernel: &K) -> Result<(), GpuError> {
        if !self.modules.contains_key(key) {
            let ptx = kernel.emit_ptx_for_target(&self.kernels.sm_target);
            let module = self.compile_ptx(&ptx)?;
            self.modules.insert(key.to_string(), module);
        }
        Ok(())
    }

    /// Launch a prepared kernel. The first `n_ptrs` slots are device pointers and are
    /// checked non-null; the rest are scalars in the low half of their slot, which is
    /// how the driver reads a declared `u32`/`f32` parameter.
    pub(super) fn qp_launch(
        &mut self,
        key: &str,
        name: &str,
        config: LaunchConfig,
        args: &mut [u64],
        n_ptrs: usize,
    ) -> Result<(), GpuError> {
        for (i, &p) in args.iter().take(n_ptrs).enumerate() {
            validate_device_ptr(p, &format!("{name} arg {i}"))?;
        }
        let mut raw: Vec<*mut std::ffi::c_void> = args
            .iter_mut()
            .map(|a| std::ptr::from_mut(a).cast::<std::ffi::c_void>())
            .collect();
        let module = self.modules.get_mut(key).expect("module prepared");
        // SAFETY: every pointer slot was checked non-null, the caller sized each buffer
        // for the launch it describes, and the slot order is the kernel's `.param` order.
        unsafe {
            self.stream.launch_kernel(module, name, &config, &mut raw)?;
        }
        // trueno#243: a manual graph is rebuilt ONLY from `graph_recorded_kernels`;
        // a launch that skips this push runs during capture and never on replay.
        if self.graph_recording {
            let func = module.get_function(name)?;
            self.graph_recorded_kernels.push(RecordedKernel {
                func: SendCUfunction(func),
                config,
                arg_data: args.to_vec(),
            });
        }
        Ok(())
    }

    /// Make the shared f32 dequant scratch hold at least `elems` floats.
    fn qp_dequant_scratch(&mut self, elems: usize) -> Result<u64, GpuError> {
        if self.dequant_scratch_size < elems || self.dequant_scratch.is_none() {
            self.dequant_scratch = Some(GpuBuffer::new(&self.context, elems)?);
            self.dequant_scratch_size = elems;
        }
        Ok(self
            .dequant_scratch
            .as_ref()
            .expect("dequant scratch just ensured")
            .as_ptr())
    }

    /// Dequantize the `[n × k]` weight at `w_ptr` into the f32 scratch and return the
    /// scratch pointer. An F32 weight is returned as it is.
    ///
    /// # Errors
    /// A quantization type with no dequant kernel (the prefill then refuses and the
    /// caller keeps the per-token path), or a compile/launch failure.
    pub(crate) fn qwen35_dequant_f32(
        &mut self,
        qtype: WeightQuantType,
        w_ptr: u64,
        n: u32,
        k: u32,
    ) -> Result<u64, GpuError> {
        if qtype == WeightQuantType::F32 {
            return Ok(w_ptr);
        }
        let out = self.qp_dequant_scratch(n as usize * k as usize)?;
        let (key, name, grid) = match qtype {
            WeightQuantType::Q4K => {
                let kern = Q4KDequantKernel::new(k, n);
                let key = format!("qp_q4k_dequant_{k}_{n}");
                self.qp_prepare(&key, &kern)?;
                (key, "q4k_dequant_to_f32", (n, k.div_ceil(256)))
            },
            WeightQuantType::Q5K => {
                let kern = Q5KDequantKernel::new(k, n);
                let key = format!("qp_q5k_dequant_{k}_{n}");
                self.qp_prepare(&key, &kern)?;
                (key, "q5k_dequant_to_f32", (n, k.div_ceil(256)))
            },
            WeightQuantType::Q6K => {
                let kern = Q6KDequantKernel::new(k, n);
                let key = format!("qp_q6k_dequant_{k}_{n}");
                self.qp_prepare(&key, &kern)?;
                (key, "q6k_dequant_to_f32", (n, k.div_ceil(256)))
            },
            WeightQuantType::Q8_0 => {
                let kern = Q8_0DequantKernel::new(k, n);
                let key = format!("qp_q8_0_dequant_{k}_{n}");
                self.qp_prepare(&key, &kern)?;
                (key, "q8_0_dequant_to_f32", (n, k.div_ceil(32)))
            },
            // #3715: `Qwen3.5-4B-UD-Q4_K_XL` (F16 ssm_alpha/beta, IQ4_XS FFN) and
            // `Qwen3.5-0.8B-IQ4_XS` refused the CUDA prefill here and ran on the CPU.
            WeightQuantType::F16 => {
                let kern = F16DequantKernel::new(k, n);
                let key = format!("qp_f16_dequant_{k}_{n}");
                self.qp_prepare(&key, &kern)?;
                (key, "f16_dequant_to_f32", (n, k.div_ceil(32)))
            },
            WeightQuantType::IQ4XS => {
                let kern = Iq4XsDequantKernel::new(k, n);
                let key = format!("qp_iq4xs_dequant_{k}_{n}");
                self.qp_prepare(&key, &kern)?;
                (key, "iq4_xs_dequant_to_f32", (n, k.div_ceil(256)))
            },
            other => {
                let Some((key, kt)) = shape_free_dequant(other, k, n) else {
                    return Err(GpuError::InvalidParameter(format!(
                        "qwen35 prefill: no f32 dequant kernel for {other:?}"
                    )));
                };
                self.ensure_kernel_module(key, &kt)?;
                (
                    key.to_string(),
                    self.kernels.kernel_name(&kt),
                    (n, k.div_ceil(256)),
                )
            },
        };
        let config = LaunchConfig::grid_2d(grid.0, grid.1, 32, 1);
        let mut args = [out, w_ptr, u64::from(k), u64::from(n)];
        self.qp_launch(&key, name, config, &mut args, 2)?;
        Ok(out)
    }

    /// `Y[rows × n] = X[rows × k] · Wᵀ` for the quantized `[n × k]` weight `W`, all
    /// row-major; `Y`'s rows are `ldc` floats apart (`ldc >= n`), so the result can land
    /// in a strided destination such as the KV cache.
    ///
    /// # Errors
    /// See [`Self::qwen35_dequant_f32`]; also a cuBLAS failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen35_project_rows(
        &mut self,
        qtype: WeightQuantType,
        w_ptr: u64,
        x_ptr: u64,
        y_ptr: u64,
        rows: u32,
        n: u32,
        k: u32,
        ldc: u32,
    ) -> Result<(), GpuError> {
        validate_device_ptr(x_ptr, "qwen35_project_rows x")?;
        validate_device_ptr(y_ptr, "qwen35_project_rows y")?;
        match qwen35_prefill_gemm_mode() {
            Qwen35PrefillGemm::F16 if self.qwen35_prefill_f16 => {
                return self.qwen35_project_rows_f16(qtype, w_ptr, x_ptr, y_ptr, rows, n, k, ldc);
            },
            Qwen35PrefillGemm::Dp4a
                if qtype == WeightQuantType::Q4K && ldc == n && k % 256 == 0 =>
            {
                return self.launch_dp4a_q4k_gemm(w_ptr, x_ptr, y_ptr, rows, n, k);
            },
            _ => {},
        }
        let w_f32 = self.qwen35_dequant_f32(qtype, w_ptr, n, k)?;
        self.ensure_cublas()?;
        let handle = self.cublas_handle.as_ref().expect("cublas initialized");
        // Column-major view: Yᵀ (n × rows, ld ldc) = W (k × n col-major, op T) · Xᵀ (k × rows).
        handle.gemm_f32(
            trueno_gpu::driver::GemmOp::Trans,
            trueno_gpu::driver::GemmOp::NoTrans,
            n as i32,
            rows as i32,
            k as i32,
            1.0,
            w_f32,
            k as i32,
            x_ptr,
            k as i32,
            0.0,
            y_ptr,
            ldc as i32,
        )
    }

    /// The cached FP16 copy of the `[n × k]` weight at `w_ptr`, made on first use by
    /// the f32 dequant this module already owns, then one f32→f16 conversion.
    /// Whether the f16 prefill GEMM may run: set after a complete prewarm, cleared
    /// when a prewarm is skipped or fails.
    pub(crate) fn set_qwen35_prefill_f16(&mut self, ready: bool) {
        self.qwen35_prefill_f16 = ready;
    }

    /// Whether the f16 prefill GEMM is armed on this executor.
    #[must_use]
    pub(crate) fn qwen35_prefill_f16(&self) -> bool {
        self.qwen35_prefill_f16
    }

    /// Drop fp16 cache entries (a failed prewarm's partial set).
    pub(crate) fn drop_fp16_weights(&mut self, ptrs: &[u64]) {
        for p in ptrs {
            self.fp16_weight_cache.remove(p);
        }
    }

    pub(crate) fn qwen35_fp16_weight(
        &mut self,
        qtype: WeightQuantType,
        w_ptr: u64,
        n: u32,
        k: u32,
    ) -> Result<u64, GpuError> {
        if let Some(buf) = self.fp16_weight_cache.get(&w_ptr) {
            return Ok(buf.as_ptr());
        }
        let w_f32 = self.qwen35_dequant_f32(qtype, w_ptr, n, k)?;
        let count = n as usize * k as usize;
        let buf = GpuBuffer::<u16>::new(&self.context, count)?;
        let ptr = buf.as_ptr();
        self.convert_f32_to_f16(w_f32, ptr, count as u32)?;
        self.fp16_weight_cache.insert(w_ptr, buf);
        Ok(ptr)
    }

    /// The FP16 twin of [`Self::qwen35_project_rows`]: the weight is dequantized to
    /// FP16 once and cached (`fp16_weight_cache`, keyed by its device pointer), the
    /// activation rows are rounded to FP16, and cuBLAS accumulates in FP32 on tensor
    /// cores. Every qtype [`Self::qwen35_dequant_f32`] handles takes this leg.
    #[allow(clippy::too_many_arguments)]
    fn qwen35_project_rows_f16(
        &mut self,
        qtype: WeightQuantType,
        w_ptr: u64,
        x_ptr: u64,
        y_ptr: u64,
        rows: u32,
        n: u32,
        k: u32,
        ldc: u32,
    ) -> Result<(), GpuError> {
        if self.cublas_f16_handle.is_none() {
            let handle = trueno_gpu::driver::CublasHandle::new_with_tensor_cores(&self.context)?;
            handle.set_stream(&self.stream)?;
            self.cublas_f16_handle = Some(handle);
        }
        let w_f16 = self.qwen35_fp16_weight(qtype, w_ptr, n, k)?;
        let count = rows as usize * k as usize;
        self.ensure_fp16_activation_scratch(count)?;
        let x_f16 = self
            .fp16_activation_scratch
            .as_ref()
            .expect("fp16 activation scratch just ensured")
            .as_ptr();
        self.convert_f32_to_f16(x_ptr, x_f16, count as u32)?;
        let handle = self
            .cublas_f16_handle
            .as_ref()
            .expect("f16 cublas initialized");
        handle.gemm_f16_to_f32(
            trueno_gpu::driver::GemmOp::Trans,
            trueno_gpu::driver::GemmOp::NoTrans,
            n as i32,
            rows as i32,
            k as i32,
            1.0,
            w_f16,
            k as i32,
            x_f16,
            k as i32,
            0.0,
            y_ptr,
            ldc as i32,
        )
    }

    /// Causal conv1d + SiLU over `rows` rows (the window in `state` is advanced).
    ///
    /// # Errors
    /// Compile/launch failure or a null pointer.
    pub(crate) fn qwen35_conv1d_rows(
        &mut self,
        input: u64,
        state: u64,
        weight: u64,
        output: u64,
        channels: u32,
        kernel_size: u32,
        rows: u32,
    ) -> Result<(), GpuError> {
        super::gdn_ops::gdn_conv1d_check_dims("qwen35_conv1d_rows", channels, kernel_size)?;
        if rows == 0 {
            return Err(GpuError::InvalidParameter(
                "qwen35_conv1d_rows: rows must be >= 1".to_string(),
            ));
        }
        let state = super::gdn_ops::gdn_conv1d_state_ptr(state, input, kernel_size);
        let kern = CausalConv1dSiluSeqKernel::new(channels, kernel_size, channels, channels);
        let key = format!("qp_conv_seq_{channels}_{kernel_size}");
        self.qp_prepare(&key, &kern)?;
        let (gx, _, _) = kern.grid();
        let (bx, _, _) = kern.block();
        let mut args = [input, state, weight, output, u64::from(rows)];
        self.qp_launch(
            &key,
            kern.name(),
            LaunchConfig::grid_2d(gx, 1, bx, 1),
            &mut args,
            4,
        )
    }

    /// Per-head L2 norm of `num_heads` heads in each of `rows` rows `row_stride` apart.
    ///
    /// # Errors
    /// Compile/launch failure or a null pointer.
    pub(crate) fn qwen35_l2_norm_rows(
        &mut self,
        x: u64,
        head_dim: u32,
        num_heads: u32,
        eps: f32,
        row_stride: u32,
        rows: u32,
    ) -> Result<(), GpuError> {
        let kern = PerHeadL2NormRowsKernel::new(head_dim, num_heads, eps, row_stride);
        let key = format!(
            "qp_l2_rows_{head_dim}_{num_heads}_{}_{row_stride}",
            eps.to_bits()
        );
        self.qp_prepare(&key, &kern)?;
        let (gx, gy, _) = kern.grid(rows);
        let (bx, _, _) = kern.block();
        let mut args = [x];
        self.qp_launch(
            &key,
            kern.name(),
            LaunchConfig::grid_2d(gx, gy, bx, 1),
            &mut args,
            1,
        )
    }

    /// The `dt`/`beta` gates over `rows` rows of `num_heads` value heads.
    ///
    /// # Errors
    /// Compile/launch failure or a null pointer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen35_gates_rows(
        &mut self,
        alpha: u64,
        dt_bias: u64,
        a: u64,
        beta_raw: u64,
        dt: u64,
        beta: u64,
        num_heads: u32,
        rows: u32,
    ) -> Result<(), GpuError> {
        let kern = GdnGatesRowsKernel::new(num_heads);
        let key = format!("qp_gates_rows_{num_heads}");
        self.qp_prepare(&key, &kern)?;
        let (gx, _, _) = kern.grid(rows);
        let (bx, _, _) = kern.block();
        let mut args = [
            alpha,
            dt_bias,
            a,
            beta_raw,
            dt,
            beta,
            u64::from(rows * num_heads),
        ];
        self.qp_launch(
            &key,
            kern.name(),
            LaunchConfig::grid_2d(gx, 1, bx, 1),
            &mut args,
            6,
        )
    }

    /// Causal conv1d + SiLU for one decode step of each of `slots` slots: slot `s`
    /// reads and writes its row `s * row_stride` and advances the window whose
    /// pointer is entry `s` of the u64 table at `states`.
    ///
    /// # Errors
    /// Compile/launch failure or a null pointer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen35_conv1d_slots(
        &mut self,
        input: u64,
        states: u64,
        weight: u64,
        output: u64,
        channels: u32,
        kernel_size: u32,
        row_stride: u32,
        slots: u32,
    ) -> Result<(), GpuError> {
        super::gdn_ops::gdn_conv1d_check_dims("qwen35_conv1d_slots", channels, kernel_size)?;
        if row_stride < channels || row_stride.checked_mul(4).is_none() || slots == 0 {
            return Err(GpuError::InvalidParameter(format!(
                "qwen35_conv1d_slots: invalid row_stride={row_stride} channels={channels} slots={slots}"
            )));
        }
        let states = super::gdn_ops::gdn_conv1d_state_ptr(states, input, kernel_size);
        let kern = CausalConv1dSiluSlotsKernel::new(channels, kernel_size, row_stride);
        let key = format!("qp_conv_slots_{channels}_{kernel_size}_{row_stride}");
        self.qp_prepare(&key, &kern)?;
        let (gx, gy, _) = kern.grid(slots);
        let (bx, _, _) = kern.block();
        let mut args = [input, states, weight, output];
        self.qp_launch(
            &key,
            kern.name(),
            LaunchConfig::grid_2d(gx, gy, bx, 1),
            &mut args,
            4,
        )
    }

    /// The delta-rule recurrence for one decode step of each of `slots` slots:
    /// slot `s` reads `q`/`k`/`v` at `s * qkv_stride` past slot 0's, its gates and
    /// output rows, and updates the state whose pointer is entry `s` of `states`.
    ///
    /// # Errors
    /// Compile/launch failure or a null pointer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen35_delta_rule_slots(
        &mut self,
        qkv: [u64; 3],
        beta: u64,
        gate: u64,
        states: u64,
        output: u64,
        heads: [u32; 4],
        qkv_stride: u32,
        slots: u32,
    ) -> Result<(), GpuError> {
        let [nk, dk, nv, dv] = heads;
        let kern = DeltaRuleSlotsKernel::new(nk, dk, nv, dv, qkv_stride);
        let key = format!("qp_delta_slots_{nk}_{dk}_{nv}_{dv}_{qkv_stride}");
        self.qp_prepare(&key, &kern)?;
        let (gx, gy, _) = kern.grid(slots);
        let (bx, _, _) = kern.block();
        let [q, k, v] = qkv;
        let mut args = [q, k, v, beta, gate, states, output];
        self.qp_launch(
            &key,
            kern.name(),
            LaunchConfig::grid_2d(gx, gy, bx, 1),
            &mut args,
            7,
        )
    }

    /// Partial NEOX RoPE over `rows` rows, row `t` at position `pos0 + t`.
    ///
    /// # Errors
    /// Compile/launch failure or a null pointer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen35_rope_rows(
        &mut self,
        x: u64,
        num_heads: u32,
        head_dim: u32,
        n_rot: u32,
        row_stride: u32,
        rows: u32,
        pos0: u32,
        theta_scale: f32,
    ) -> Result<(), GpuError> {
        let kern = PartialNeoxRopeRowsKernel::new(num_heads, head_dim, n_rot, row_stride);
        let key = format!("qp_rope_rows_{num_heads}_{head_dim}_{n_rot}_{row_stride}");
        self.qp_prepare(&key, &kern)?;
        let (gx, gy, _) = kern.grid(rows);
        let (bx, _, _) = kern.block();
        let mut args = [x, u64::from(pos0), u64::from(theta_scale.to_bits())];
        self.qp_launch(
            &key,
            kern.name(),
            LaunchConfig::grid_2d(gx, gy, bx, 1),
            &mut args,
            1,
        )
    }

    /// The gated delta-rule recurrence over `rows` tokens, state resident on chip.
    ///
    /// `q`/`k`/`v` point at their sections of the `[rows][qkv_row_stride]` conv output;
    /// `beta`/`gate` are `[rows][num_v_heads]`, `output` `[rows][num_v_heads * head_v_dim]`.
    ///
    /// # Errors
    /// Compile/launch failure or a null pointer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen35_delta_rule_scan(
        &mut self,
        q: u64,
        k: u64,
        v: u64,
        beta: u64,
        gate: u64,
        state: u64,
        output: u64,
        dims: (u32, u32, u32, u32),
        qkv_row_stride: u32,
        rows: u32,
    ) -> Result<(), GpuError> {
        let (nk, dk, nv, dv) = dims;
        let kern = DeltaRuleChunkScanKernel::new(nk, dk, nv, dv, qkv_row_stride, nv * dv);
        let key = format!("qp_scan_{nk}_{dk}_{nv}_{dv}_{qkv_row_stride}");
        self.qp_prepare(&key, &kern)?;
        let (gx, _, _) = kern.grid();
        let (bx, _, _) = kern.block();
        let config = LaunchConfig {
            grid: (gx, 1, 1),
            block: (bx, 1, 1),
            shared_mem: 0, // static: the kernel declares its k/q staging buffer
        };
        let mut args = [q, k, v, beta, gate, state, output, u64::from(rows)];
        self.qp_launch(&key, kern.name(), config, &mut args, 7)
    }

    /// Can this device run [`Self::qwen35_flash_prefill_attention`] for these heads?
    /// It needs `mma.sync.m16n8k16` (sm_80+), `head_dim == 256`, and a KV group whose
    /// warps fit the kernel's static shared memory.
    #[must_use]
    pub(crate) fn qwen35_flash_attention_supported(
        &self,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> bool {
        let sm = self
            .kernels
            .sm_target
            .trim_start_matches("sm_")
            .trim_end_matches(|c: char| !c.is_ascii_digit())
            .parse::<u32>()
            .unwrap_or(0);
        sm >= 80
            && head_dim == FLASH_HEAD_DIM
            && PrefillFlashAttention256Kernel::fits(num_heads, num_kv_heads)
    }

    /// Fused causal flash attention for `rows` query rows at `pos0..pos0+rows` over
    /// the resident KV cache — f16 inputs to the tensor cores, f32 accumulation and
    /// f32 online softmax (the #3596 ruling). No scores are materialised.
    ///
    /// # Errors
    /// Compile/launch failure or a null pointer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen35_flash_prefill_attention(
        &mut self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        rows: u32,
        pos0: u32,
        num_heads: u32,
        num_kv_heads: u32,
    ) -> Result<(), GpuError> {
        let kern = PrefillFlashAttention256Kernel::new(num_heads, num_kv_heads);
        let key = format!("qp_flash_attn_{num_heads}_{num_kv_heads}");
        self.qp_prepare(&key, &kern)?;
        let (gx, gy, _) = kern.grid(rows);
        let (bx, _, _) = kern.block();
        let config = LaunchConfig {
            grid: (gx, gy, 1),
            block: (bx, 1, 1),
            shared_mem: 0, // static: the kernel declares its tiles
        };
        let mut args = [q, k_cache, v_cache, out, u64::from(rows), u64::from(pos0)];
        self.qp_launch(&key, kern.name(), config, &mut args, 4)
    }

    /// Causal attention for `rows` query rows at positions `pos0..pos0+rows` over the
    /// resident KV cache rows `0..pos0+rows`.
    ///
    /// `q` is `[rows][num_heads * head_dim]` (normed and rotated), `k_cache`/`v_cache`
    /// are `[max_len][num_kv_heads * head_dim]` with this chunk's rows already written,
    /// `out` is `[rows][num_heads * head_dim]`. The query rows run in passes of at most
    /// `rows_per_pass`; a pass over rows `r0..r0+n` attends to keys `0..pos0+r0+n`, so
    /// `scores` must hold `heads_per_kv * rows_per_pass * (pos0 + rows)` floats (the KV
    /// groups go through it one after another).
    ///
    /// Query head `h` reads KV head `h / (num_heads / num_kv_heads)` — the grouping of
    /// the CPU reference and of `DecodeAttention256Kernel`.
    ///
    /// # Errors
    /// cuBLAS or launch failure, or a null pointer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen35_prefill_attention(
        &mut self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        scores: u64,
        rows: u32,
        rows_per_pass: u32,
        pos0: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> Result<(), GpuError> {
        for (p, name) in [
            (q, "q"),
            (k_cache, "k_cache"),
            (v_cache, "v_cache"),
            (out, "out"),
            (scores, "scores"),
        ] {
            validate_device_ptr(p, &format!("qwen35_prefill_attention {name}"))?;
        }
        let q_dim = u64::from(num_heads * head_dim);
        let f = std::mem::size_of::<f32>() as u64;
        let step = rows_per_pass.max(1);
        let mut r0 = 0u32;
        while r0 < rows {
            let n = step.min(rows - r0);
            self.qwen35_attention_pass(
                q + u64::from(r0) * q_dim * f,
                k_cache,
                v_cache,
                out + u64::from(r0) * q_dim * f,
                scores,
                n,
                pos0 + r0,
                num_heads,
                num_kv_heads,
                head_dim,
            )?;
            r0 += n;
        }
        Ok(())
    }

    /// One attention pass: `rows` query rows at positions `pos0..pos0+rows` over keys
    /// `0..pos0+rows`.
    #[allow(clippy::too_many_arguments)]
    fn qwen35_attention_pass(
        &mut self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        scores: u64,
        rows: u32,
        pos0: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> Result<(), GpuError> {
        let hpk = num_heads / num_kv_heads;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let total = pos0 + rows;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let per_head = i64::from(rows) * i64::from(total);
        self.ensure_cublas()?;
        if !self.modules.contains_key("causal_mask_softmax") {
            let module = self.compile_ptx(Self::CAUSAL_MASK_SOFTMAX_PTX)?;
            self.modules
                .insert("causal_mask_softmax".to_string(), module);
        }
        let f = std::mem::size_of::<f32>() as u64;
        for g in 0..num_kv_heads {
            let first = g * hpk;
            let k_g = k_cache + u64::from(g * head_dim) * f;
            let v_g = v_cache + u64::from(g * head_dim) * f;
            let q_g = q + u64::from(first * head_dim) * f;
            let o_g = out + u64::from(first * head_dim) * f;
            let handle = self.cublas_handle.as_ref().expect("cublas initialized");
            // scores[h][t][j] = (q_h[t] · k[j]) / sqrt(d): column-major C (total × rows).
            handle.gemm_f32_strided_batched(
                trueno_gpu::driver::GemmOp::Trans,
                trueno_gpu::driver::GemmOp::NoTrans,
                total as i32,
                rows as i32,
                head_dim as i32,
                scale,
                k_g,
                kv_dim as i32,
                0,
                q_g,
                q_dim as i32,
                i64::from(head_dim),
                0.0,
                scores,
                total as i32,
                per_head,
                hpk as i32,
            )?;
            // Mask keys past pos0 + t and softmax each row, in place.
            let module = self
                .modules
                .get_mut("causal_mask_softmax")
                .expect("just inserted");
            let config = LaunchConfig {
                grid: (hpk, rows, 1),
                block: (32, 1, 1),
                shared_mem: 0,
            };
            let (mut s_ptr, mut m_val, mut tl_val, mut base_val, mut nh_val) =
                (scores, rows, total, pos0, hpk);
            // SAFETY: `scores` holds hpk * rows * total floats (the caller's contract),
            // and the scalars match the kernel's u32 params in order.
            unsafe {
                self.stream.launch_kernel(
                    module,
                    "causal_mask_softmax",
                    &config,
                    &mut [
                        std::ptr::from_mut(&mut s_ptr).cast::<std::ffi::c_void>(),
                        std::ptr::from_mut(&mut m_val).cast::<std::ffi::c_void>(),
                        std::ptr::from_mut(&mut tl_val).cast::<std::ffi::c_void>(),
                        std::ptr::from_mut(&mut base_val).cast::<std::ffi::c_void>(),
                        std::ptr::from_mut(&mut nh_val).cast::<std::ffi::c_void>(),
                    ],
                )?;
            }
            // out_h[t] = sum_j p[h][t][j] v[j]: column-major C (head_dim × rows, ld q_dim).
            let handle = self.cublas_handle.as_ref().expect("cublas initialized");
            handle.gemm_f32_strided_batched(
                trueno_gpu::driver::GemmOp::NoTrans,
                trueno_gpu::driver::GemmOp::NoTrans,
                head_dim as i32,
                rows as i32,
                total as i32,
                1.0,
                v_g,
                kv_dim as i32,
                0,
                scores,
                total as i32,
                per_head,
                0.0,
                o_g,
                q_dim as i32,
                i64::from(head_dim),
                hpk as i32,
            )?;
        }
        Ok(())
    }
}

/// #3953 / #4952: the prefill dequants whose PTX bakes in no shape (`k` and `n` are
/// launch params), so one module per type serves every shape under a constant key;
/// `ensure_kernel_module` proves on every hit that the key is complete. Each runs on
/// grid `(n, ceil(k/256))`, 32 threads. `None`: no dequant for that type.
///
/// IQ2_S: Qwen3.5-0.8B-UD-IQ2_XXS's five type-22 `ffn_down` weights (#3953). IQ2_XXS,
/// IQ3_S, IQ3_XXS and Q2_K: the same model's weights of the four types that had a GEMV
/// but no dequant until #4952.
fn shape_free_dequant(
    qtype: WeightQuantType,
    k: u32,
    n: u32,
) -> Option<(&'static str, KernelType)> {
    Some(match qtype {
        WeightQuantType::IQ2S => ("qp_iq2s_dequant", KernelType::Iq2SDequant { k, n }),
        WeightQuantType::IQ2XXS => ("qp_iq2xxs_dequant", KernelType::Iq2XxsDequant { k, n }),
        WeightQuantType::IQ3S => ("qp_iq3s_dequant", KernelType::Iq3SDequant { k, n }),
        WeightQuantType::IQ3XXS => ("qp_iq3xxs_dequant", KernelType::Iq3XxsDequant { k, n }),
        WeightQuantType::Q2K => ("qp_q2k_dequant", KernelType::Q2KDequant { k, n }),
        WeightQuantType::Q3K => ("qp_q3k_dequant", KernelType::Q3KDequant { k, n }),
        _ => return None,
    })
}

/// Which GEMM the Qwen3.5 prefill projections run (#4313), from
/// `APR_QWEN35_PREFILL_GEMM` = `f16` (default) | `f32` | `dp4a`. Read once. `f16`
/// runs only on an executor whose fp16 set was prewarmed completely
/// (`set_qwen35_prefill_f16`); elsewhere the f32 path runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Qwen35PrefillGemm {
    F32,
    F16,
    Dp4a,
}

pub(crate) fn qwen35_prefill_gemm_mode() -> Qwen35PrefillGemm {
    #[cfg(test)]
    if let Some(m) = QWEN35_PREFILL_GEMM_OVERRIDE.with(std::cell::Cell::get) {
        return m;
    }
    static MODE: std::sync::OnceLock<Qwen35PrefillGemm> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("APR_QWEN35_PREFILL_GEMM").as_deref() {
            Ok("f32") => Qwen35PrefillGemm::F32,
            Ok("dp4a") => Qwen35PrefillGemm::Dp4a,
            Ok("f16") | Err(_) => Qwen35PrefillGemm::F16,
            Ok(other) => {
                eprintln!(
                    "[qwen35] APR_QWEN35_PREFILL_GEMM={other:?} is not f16|f32|dp4a; using f16"
                );
                Qwen35PrefillGemm::F16
            },
        },
    )
}

#[cfg(test)]
thread_local! {
    /// Tests pin the prefill GEMM; production reads `APR_QWEN35_PREFILL_GEMM`.
    pub(crate) static QWEN35_PREFILL_GEMM_OVERRIDE: std::cell::Cell<Option<Qwen35PrefillGemm>> =
        const { std::cell::Cell::new(None) };
}

/// #3715 / #4621: model-free device tests for the dequant dispatch. The mutants-cuda
/// shard runs on a GPU runner with no model files, so the kill tests for
/// `qwen35_dequant_f32` cannot live only in the Qwen3.5-0.8B parity suite.
#[cfg(test)]
#[allow(clippy::expect_used)]
mod dequant_dispatch_tests_4621 {
    use super::*;

    /// No device → the test cannot run; under mutation a skip survives and the
    /// shard is RED, so it never passes vacuously there.
    fn executor() -> Option<CudaExecutor> {
        CudaExecutor::new(0).ok()
    }

    #[test]
    fn f32_weight_is_returned_as_it_is() {
        let Some(mut exec) = executor() else { return };
        let w = GpuBuffer::from_host(&exec.context, &[1.0f32; 64]).expect("w");
        let p = exec
            .qwen35_dequant_f32(WeightQuantType::F32, w.as_ptr(), 2, 32)
            .expect("f32 is a pass-through");
        assert_eq!(p, w.as_ptr(), "an f32 weight needs no scratch copy");
    }

    #[test]
    fn f16_weight_dequantizes_on_the_device() {
        let Some(mut exec) = executor() else { return };
        let (n, k) = (2u32, 64u32);
        // Exactly representable in f16, distinct per element, signed.
        let want: Vec<f32> = (0..n * k).map(|i| i as f32 * 0.5 - 16.0).collect();
        let bytes: Vec<u8> = want
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let w = GpuBuffer::from_host(&exec.context, &bytes).expect("w");
        let p = exec
            .qwen35_dequant_f32(WeightQuantType::F16, w.as_ptr(), n, k)
            .expect("F16 has a dequant kernel (#3715)");
        exec.stream.synchronize().expect("sync");
        let scratch = exec.dequant_scratch.as_ref().expect("scratch");
        assert_eq!(p, scratch.as_ptr(), "the result is the dequant scratch");
        let mut got = vec![0.0f32; scratch.len()];
        scratch.copy_to_host(&mut got).expect("readback");
        assert_eq!(&got[..want.len()], &want[..]);
    }

    /// #3953: IQ2_S against the CPU oracle, BIT-EXACT. `d` varies per block (the
    /// synthetic generator fixes it at 1.0, which a kernel that ignored `d` would
    /// pass); k=3584 is the real model's 14-block row; k=300 ends in a partial
    /// block whose columns past `k` must not be stored. The scratch is pre-filled
    /// with NaN, so an output the kernel never writes fails, and so does a store
    /// past the last row.
    #[test]
    fn iq2_s_weight_dequantizes_bit_exactly_on_the_device() {
        use crate::quantize::iq2_s::{dequantize_iq2_s, IQ2_S_BLOCK_BYTES};
        use crate::quantize::iq2_s_geometry_tests::iq2_s_weights;
        let Some(mut exec) = executor() else { return };
        let guard = 512usize;
        for (n, k) in [(3usize, 512usize), (4, 3584), (5, 300)] {
            let mut bytes = iq2_s_weights(n, k);
            for (i, blk) in bytes.chunks_exact_mut(IQ2_S_BLOCK_BYTES).enumerate() {
                let d = half::f16::from_f32(0.000_7 * (i % 11) as f32 + 0.000_3);
                blk[..2].copy_from_slice(&d.to_le_bytes());
            }
            let row_bytes = k.div_ceil(256) * IQ2_S_BLOCK_BYTES;
            let mut want = Vec::with_capacity(n * k);
            for row in bytes.chunks_exact(row_bytes) {
                want.extend_from_slice(&dequantize_iq2_s(row).expect("oracle")[..k]);
            }
            let nan = vec![f32::NAN; n * k + guard];
            exec.dequant_scratch =
                Some(GpuBuffer::from_host(&exec.context, &nan).expect("scratch"));
            exec.dequant_scratch_size = nan.len();
            let w = GpuBuffer::from_host(&exec.context, &bytes).expect("w");
            let p = exec
                .qwen35_dequant_f32(WeightQuantType::IQ2S, w.as_ptr(), n as u32, k as u32)
                .expect("IQ2_S has a dequant kernel (#3953)");
            exec.stream.synchronize().expect("sync");
            let scratch = exec.dequant_scratch.as_ref().expect("scratch");
            assert_eq!(p, scratch.as_ptr(), "the result is the dequant scratch");
            let mut got = vec![0.0f32; scratch.len()];
            scratch.copy_to_host(&mut got).expect("readback");
            let bad: Vec<usize> = (0..n * k)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .collect();
            assert!(
                bad.is_empty(),
                "#3953 n={n} k={k}: {} of {} outputs differ from the CPU oracle; first at {}: \
                 GPU {} vs CPU {}",
                bad.len(),
                n * k,
                bad[0],
                got[bad[0]],
                want[bad[0]]
            );
            assert!(
                got[n * k..].iter().all(|v| v.is_nan()),
                "#3953 n={n} k={k}: the kernel stored past the last row"
            );
        }
    }

    /// #4952: `n` rows of `ceil(k/256)` super-blocks of deterministic pseudo-random
    /// bytes -- every index, sign and scale field takes values across its whole range --
    /// with the f16 at each offset in `f16_at` overwritten by a finite value that varies
    /// from block to block, so a kernel that ignored one of them fails.
    fn random_blocks(n: usize, k: usize, block_bytes: usize, f16_at: &[usize]) -> Vec<u8> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut bytes: Vec<u8> = (0..n * k.div_ceil(256) * block_bytes)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect();
        for (i, blk) in bytes.chunks_exact_mut(block_bytes).enumerate() {
            for (j, &at) in f16_at.iter().enumerate() {
                let v = half::f16::from_f32(0.000_7 * ((i + 3 * j) % 11) as f32 + 0.000_3);
                blk[at..at + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        bytes
    }

    /// #4952: `qtype`'s dequant against the CPU oracle, BIT-EXACT, at k=512, at the
    /// real model's 14-block k=3584, and at k=300, which ends in a partial block whose
    /// columns past `k` must not be stored. `row_oracle` decodes one row's blocks. The
    /// scratch is pre-filled with NaN, so an output the kernel never writes fails, and
    /// so does a store past the last row.
    fn assert_dequant_bit_exact(
        qtype: WeightQuantType,
        block_bytes: usize,
        f16_at: &[usize],
        row_oracle: impl Fn(&[u8]) -> Vec<f32>,
    ) {
        let Some(mut exec) = executor() else { return };
        let guard = 512usize;
        for (n, k) in [(3usize, 512usize), (4, 3584), (5, 300)] {
            let bytes = random_blocks(n, k, block_bytes, f16_at);
            let row_bytes = k.div_ceil(256) * block_bytes;
            let mut want = Vec::with_capacity(n * k);
            for row in bytes.chunks_exact(row_bytes) {
                want.extend_from_slice(&row_oracle(row)[..k]);
            }
            assert!(
                want.iter().any(|v| *v != 0.0) && want.iter().all(|v| v.is_finite()),
                "#4952 {qtype:?} n={n} k={k}: the oracle output is degenerate"
            );
            let nan = vec![f32::NAN; n * k + guard];
            exec.dequant_scratch =
                Some(GpuBuffer::from_host(&exec.context, &nan).expect("scratch"));
            exec.dequant_scratch_size = nan.len();
            let w = GpuBuffer::from_host(&exec.context, &bytes).expect("w");
            let p = exec
                .qwen35_dequant_f32(qtype, w.as_ptr(), n as u32, k as u32)
                .unwrap_or_else(|e| panic!("#4952: {qtype:?} has a dequant kernel: {e}"));
            exec.stream.synchronize().expect("sync");
            let scratch = exec.dequant_scratch.as_ref().expect("scratch");
            assert_eq!(p, scratch.as_ptr(), "the result is the dequant scratch");
            let mut got = vec![0.0f32; scratch.len()];
            scratch.copy_to_host(&mut got).expect("readback");
            let bad: Vec<usize> = (0..n * k)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .collect();
            assert!(
                bad.is_empty(),
                "#4952 {qtype:?} n={n} k={k}: {} of {} outputs differ from the CPU oracle; \
                 first at {}: GPU {} vs CPU {}",
                bad.len(),
                n * k,
                bad[0],
                got[bad[0]],
                want[bad[0]]
            );
            assert!(
                got[n * k..].iter().all(|v| v.is_nan()),
                "#4952 {qtype:?} n={n} k={k}: the kernel stored past the last row"
            );
        }
    }

    /// One row through the per-block IQ oracle `quantize::iq_dispatch`.
    fn iq_row_oracle(ggml_type: u32, block_bytes: usize) -> impl Fn(&[u8]) -> Vec<f32> {
        move |row: &[u8]| {
            let mut out = vec![0.0f32; row.len() / block_bytes * 256];
            for (blk, o) in row.chunks_exact(block_bytes).zip(out.chunks_exact_mut(256)) {
                crate::quantize::iq_dispatch::dequantize_iq_block(ggml_type, blk, o)
                    .expect("oracle");
            }
            out
        }
    }

    #[test]
    fn iq2_xxs_weight_dequantizes_bit_exactly_on_the_device() {
        use crate::quantize::iq2_xxs::{GGML_TYPE_IQ2_XXS, IQ2_XXS_BLOCK_BYTES};
        assert_dequant_bit_exact(
            WeightQuantType::IQ2XXS,
            IQ2_XXS_BLOCK_BYTES,
            &[0],
            iq_row_oracle(GGML_TYPE_IQ2_XXS, IQ2_XXS_BLOCK_BYTES),
        );
    }

    #[test]
    fn iq3_s_weight_dequantizes_bit_exactly_on_the_device() {
        use crate::quantize::iq3_s::{GGML_TYPE_IQ3_S, IQ3_S_BLOCK_BYTES};
        assert_dequant_bit_exact(
            WeightQuantType::IQ3S,
            IQ3_S_BLOCK_BYTES,
            &[0],
            iq_row_oracle(GGML_TYPE_IQ3_S, IQ3_S_BLOCK_BYTES),
        );
    }

    #[test]
    fn iq3_xxs_weight_dequantizes_bit_exactly_on_the_device() {
        use crate::quantize::iq3_xxs::{GGML_TYPE_IQ3_XXS, IQ3_XXS_BLOCK_BYTES};
        assert_dequant_bit_exact(
            WeightQuantType::IQ3XXS,
            IQ3_XXS_BLOCK_BYTES,
            &[0],
            iq_row_oracle(GGML_TYPE_IQ3_XXS, IQ3_XXS_BLOCK_BYTES),
        );
    }

    /// Q2_K's `d` is at +80 and `dmin` at +82; both vary per block.
    #[test]
    fn q2_k_weight_dequantizes_bit_exactly_on_the_device() {
        assert_dequant_bit_exact(WeightQuantType::Q2K, 84, &[80, 82], |row| {
            crate::quantize::dequantize_q2_k(row).expect("oracle")
        });
    }
}
