
/// CUDA kernel types supported by realizar
#[derive(Debug, Clone)]
#[allow(missing_docs)]
pub enum KernelType {
    /// Naive GEMM (simple, for reference)
    GemmNaive {
        m: u32,
        n: u32,
        k: u32,
    },
    /// Tiled GEMM with shared memory
    GemmTiled {
        m: u32,
        n: u32,
        k: u32,
        tile_size: u32,
    },
    /// Tiled C[m, n] = A[m, k] @ B^T with B row-major `[n, k]` — a weight in the
    /// `[out, in]` layout, used as-is (#3975). Emitted by trueno's
    /// `GemmBackwardAKernel` bound as (M, N, K) = (m, k, n).
    GemmBtTiled {
        m: u32,
        n: u32,
        k: u32,
        tile_size: u32,
    },
    /// Tensor Core GEMM (fp16)
    GemmTensorCore {
        m: u32,
        n: u32,
        k: u32,
    },
    /// GEMV (General Matrix-Vector Multiply) - optimized for M=1 (single token generation)
    Gemv {
        k: u32,
        n: u32,
    },
    /// Coalesced GEMV - high-bandwidth M=1 kernel with memory coalescing
    CoalescedGemv {
        k: u32,
        n: u32,
    },
    /// Numerically stable softmax
    Softmax {
        dim: u32,
    },
    /// Layer normalization
    LayerNorm {
        hidden_size: u32,
        epsilon: f32,
        affine: bool,
    },
    /// FlashAttention-style attention (single head)
    Attention {
        seq_len: u32,
        head_dim: u32,
        causal: bool,
    },
    /// Multi-head attention with parallel head processing (PARITY-043)
    MultiHeadAttention {
        seq_len: u32,
        head_dim: u32,
        n_heads: u32,
        causal: bool,
    },
    /// Tensor Core FlashAttention (FP16 WMMA) - REALIZAR-PARITY-001.3
    AttentionTensorCore {
        seq_len: u32,
        head_dim: u32,
        n_heads: u32,
        causal: bool,
    },
    /// Q4_K quantized GEMM (fused dequantization) - simplified format
    QuantizedGemm {
        m: u32,
        n: u32,
        k: u32,
    },
    /// Q4_K quantized GEMM (fused dequantization) - GGML super-block format (PARITY-041)
    QuantizedGemmGgml {
        m: u32,
        n: u32,
        k: u32,
    },
    /// GH-182: Tiled Q4_K GEMM — weight reuse across tile_m rows for prefill
    QuantizedGemmGgmlTiled {
        m: u32,
        n: u32,
        k: u32,
        tile_m: u32,
    },
    /// Q5_K quantized GEMM (fused dequantization) - GGML super-block format (PARITY-116)
    Q5KQuantizedGemm {
        m: u32,
        n: u32,
        k: u32,
    },
    /// Q6_K quantized GEMM (fused dequantization) - GGML super-block format (PARITY-117)
    Q6KQuantizedGemm {
        m: u32,
        n: u32,
        k: u32,
    },
    /// Optimized GEMM with register blocking (IMP-900a)
    GemmOptimized {
        m: u32,
        n: u32,
        k: u32,
        tile_size: u32,
        reg_block: u32,
    },
    /// Fused GEMM + bias + activation (IMP-900b)
    GemmBiasActivation {
        m: u32,
        n: u32,
        k: u32,
        activation: u32,
    },
    /// Element-wise bias + activation epilogue (IMP-1000)
    BiasActivation {
        n: u32,
        bias_size: u32,
        activation: u32,
    },
    /// FP16 Tensor Core GEMM with WMMA intrinsics (IMP-1000a)
    GemmFp16TensorCore {
        m: u32,
        n: u32,
        k: u32,
    },
    /// Fused Q4_K × Q8_0 dot product kernel (PARITY-073)
    FusedQ4Q8Dot {
        n: u32,
    },
    /// Q4_K quantized GEMV (fused dequantization) - PAR-003
    Q4KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-041: Tiled Q4_K GEMV with shared memory input caching
    TiledQ4KGemv {
        k: u32,
        n: u32,
        outputs_per_block: u32,
    },
    /// PAR-056: Chunked Tiled Q4_K GEMV for large K dimensions
    ChunkedTiledQ4KGemv {
        k: u32,
        n: u32,
        outputs_per_block: u32,
    },
    /// PAR-062: Coalesced Q4_K GEMV with bandwidth-optimized memory access
    CoalescedQ4KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-132: Wide Q4_K GEMV with 256 threads (8 warps) per output
    WideQ4KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-069: Vectorized Q4_K GEMV with coalesced u32 weight loads
    VectorizedQ4KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-082-V2: Multi-warp Vectorized Q4_K GEMV
    MwvQ4KGemv {
        k: u32,
        n: u32,
        num_warps: u32,
    },
    /// #5303: MWV Q4_K GEMV over `m` activation rows, each row bitwise equal
    /// to [`KernelType::MwvQ4KGemv`] on that row alone
    BatchedMwvQ4KGemv {
        k: u32,
        n: u32,
        m: u32,
        num_warps: u32,
    },
    /// PAR-082-V4: Multi-warp DP4A Q4_K GEMV with Q8_1-quantized activations
    MwvDp4aQ4KGemv {
        k: u32,
        n: u32,
        num_warps: u32,
    },
    /// GH-176: Half-warp DP4A Q4_K GEMV (16 threads/SB, 1.77x fewer thread-insn)
    HwDp4aQ4KGemv {
        k: u32,
        n: u32,
        num_warps: u32,
    },
    /// PAR-063: DP4A-based Q4_K GEMV with 4x instruction reduction
    Dp4aQ4KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-063-V2: generates the SAME PTX as `Dp4aQ4KGemv` (`Dp4aQ4KGemvKernel`),
    /// so its entry is `dp4a_q4k_gemv` (#3976). No executor path launches it.
    Dp4aSIMDQ4KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-063-V4: Q8 Quantization kernel for activations
    Q8Quantize {
        n: u32,
    },
    /// PAR-063-V5: Q4K × Q8 dot product kernel using integer arithmetic
    Q4KQ8Dot {
        k: u32,
        n: u32,
    },
    /// PAR-063-V6: Packed DP4A Q4K×Q8 kernel with true dp4a.u32.s32 instruction
    PackedDp4aQ4KQ8 {
        k: u32,
        n: u32,
    },
    /// PAR-063-V3: True DP4A Q4K GEMV with proper nibble expansion
    TrueDp4aQ4KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-094: Tensor Core Q4K GEMM for batched speculative decode
    TensorCoreQ4KGemm {
        m: u32,
        k: u32,
        n: u32,
    },
    /// PMAT-045: Multi-Warp Tensor Core Q4K GEMM (4 warps, 32×32 tiles)
    MultiWarpTensorCoreQ4KGemm {
        m: u32,
        k: u32,
        n: u32,
    },
    /// PMAT-091: Coalesced WMMA Q4K GEMM with interleaved weights
    InterleavedWmmaQ4KGemm {
        m: u32,
        k: u32,
        n: u32,
    },
    /// PMAT-054B: W4A16 WMMA Q4K GEMM with pre-computed FP16 scales
    W4a16WmmaQ4KGemm {
        m: u32,
        k: u32,
        n: u32,
    },
    /// PMAT-066: DP4A Q4K×Q8 GEMM — dequant-free prefill via int8 dot product
    Dp4aQ4KGemm {
        m: u32,
        n: u32,
        k: u32,
    },
    /// PAR-108: Batched Q4_K GEMV via shared dequantization (the throughput target is PAR-108's)
    BatchedQ4KGemv {
        m: u32,
        k: u32,
        n: u32,
    },
    /// PAR-129: Multi-warp batched Q4_K GEMV for M=16/32
    MultiWarpBatchedQ4KGemv {
        k: u32,
        n: u32,
        warps: u32,
    },
    /// GH-141: Batched HW DP4A Q4_K GEMV for M=2..8
    /// Reads Q4K weights once, M Q8_1 activations per SB. 4.7x less BW than cuBLAS SGEMM.
    BatchedHwDp4aQ4KGemv {
        k: u32,
        n: u32,
        m: u32,
        num_warps: u32,
    },
    /// PMAT-293: Fused FP32-input Q4K GEMV (no Q8 pre-quantize)
    /// Reads FP32 activations directly, dequants Q4K to FP32, FMA accumulate.
    /// Eliminates Q8 quantize launch — 1 kernel instead of 2 per projection.
    FusedFp32Q4KGemv {
        k: u32,
        n: u32,
        m: u32,
        num_warps: u32,
    },
    /// PMAT-295: Inline Q8 DP4A Q4K GEMV (fuses Q8 quantize into DP4A)
    /// Reads FP32 input, quantizes to INT8 in-register per-thread, then DP4A.
    /// Saves 1 launch per projection (no separate Q8 quantize kernel).
    InlineQ8Dp4aQ4KGemv {
        k: u32,
        n: u32,
        m: u32,
        num_warps: u32,
    },
    /// Q5_K quantized GEMV (fused dequantization) - PAR-003
    Q5KGemv {
        k: u32,
        n: u32,
    },
    /// #5279: Q5_K GEMV over `m` activation rows, each row bitwise equal to
    /// [`KernelType::Q5KGemv`] on that row alone
    BatchedQ5KGemv {
        k: u32,
        n: u32,
        m: u32,
    },
    /// Q6_K quantized GEMV (fused dequantization) - PAR-003
    Q6KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-066: Coalesced Q6_K GEMV with vectorized scale loading
    CoalescedQ6KGemv {
        k: u32,
        n: u32,
    },
    /// PAR-130: Batched Q6_K GEMV for M>1 batch processing
    BatchedQ6KGemv {
        k: u32,
        n: u32,
        m: u32,
    },
    /// GH-118: Multi-warp Q6_K GEMV for Orin decode throughput (Design by Contract)
    ///
    /// Contracts:
    /// - Precondition: k % 256 == 0 (Q6K super-block alignment)
    /// - Precondition: num_warps in {1,2,3,4,6,8}
    /// - Postcondition: output identical to Q6KGemv (parity contract)
    /// - Invariant: PARITY-114 barrier safety (all threads reach bar.sync)
    MwvQ6KGemv {
        k: u32,
        n: u32,
        num_warps: u32,
    },
    /// #5303: MWV Q6_K GEMV over `m` activation rows, each row bitwise equal
    /// to [`KernelType::MwvQ6KGemv`] on that row alone
    BatchedMwvQ6KGemv {
        k: u32,
        n: u32,
        m: u32,
        num_warps: u32,
    },
    /// DP4A Q6_K GEMV with vectorized int32 loads and dp4a.u32.s32
    ///
    /// ~4x instruction reduction vs MWV Q6K. Pre-quantizes activations to Q8_1.
    /// Enable with `DP4A_Q6K=1` env var.
    Dp4aQ6KGemv {
        k: u32,
        n: u32,
        num_warps: u32,
    },
    /// PMAT-030: Half-warp DP4A Q6K GEMV — 16 threads/SB, direct scale loads
    HwDp4aQ6KGemv {
        k: u32,
        n: u32,
        num_warps: u32,
    },
    /// #5279: HW DP4A Q6_K GEMV over `m` Q8_1 activation rows, each row
    /// bitwise equal to [`KernelType::HwDp4aQ6KGemv`] on that row alone
    BatchedHwDp4aQ6KGemv {
        k: u32,
        n: u32,
        m: u32,
        num_warps: u32,
    },
    /// PAR-053: FP16 Q4_K GEMV - 2x bandwidth savings vs FP32
    Fp16Q4KGemv {
        k: u32,
        n: u32,
    },
    /// Q8_0 quantized GEMV (fused dequantization) - PAR-058
    Q8_0Gemv {
        k: u32,
        n: u32,
    },
    /// #5279: Q8_0 GEMV over activation rows on grid y, each row bitwise
    /// equal to [`KernelType::Q8_0Gemv`] on that row alone
    BatchedQ8_0Gemv {
        k: u32,
        n: u32,
    },
    /// Q5_0 quantized GEMV (fused dequantization) - PAR-058
    Q5_0Gemv {
        k: u32,
        n: u32,
    },
    /// Q4_0 quantized GEMV (fused dequantization) - PAR-058
    Q4_0Gemv {
        k: u32,
        n: u32,
    },
    /// Q4_1 quantized GEMV (fused dequantization) - PAR-058
    Q4_1Gemv {
        k: u32,
        n: u32,
    },
    /// F16 GEMV (converting load, no dequantization) - #3477
    F16Gemv {
        k: u32,
        n: u32,
    },
    /// BF16 GEMV (exact widening load, no dequantization) - #3908
    Bf16Gemv {
        k: u32,
        n: u32,
    },
    /// IQ4_XS GEMV (codebook + split 6-bit scales) - #3477
    Iq4XsGemv {
        k: u32,
        n: u32,
    },
    /// IQ4_NL GEMV (same codebook, one f16 scale per 32-element block) - #3869
    Iq4NlGemv {
        k: u32,
        n: u32,
    },
    /// IQ3_S GEMV (9-bit grid indices, sign bytes, paired 4-bit scales) - #3884
    Iq3SGemv {
        k: u32,
        n: u32,
    },
    /// Q2_K GEMV (affine 2-bit K-quant: 4-bit scale + 4-bit min per 16 values) - #3960
    Q2KGemv {
        k: u32,
        n: u32,
    },
    /// Q3_K GEMV (3-bit K-quant: 2-bit low + 1-bit hmask + 6-bit scale per 16 values) - #8025
    Q3KGemv {
        k: u32,
        n: u32,
    },
    /// IQ2_XXS GEMV (8-bit grid indices, 7-bit sign codes, 4-bit scale) - #3950
    Iq2XxsGemv {
        k: u32,
        n: u32,
    },
    /// IQ2_S GEMV (10-bit grid indices, sign bytes, two 4-bit scales per sub-block) - #3953
    Iq2SGemv {
        k: u32,
        n: u32,
    },
    /// IQ2_S -> f32 dequant of a row-major `[n x k]` weight, for the Qwen3.5 batched
    /// prefill's GEMM path - #3953
    Iq2SDequant {
        k: u32,
        n: u32,
    },
    /// IQ2_XXS -> f32 dequant of a row-major `[n x k]` weight, for the Qwen3.5 batched
    /// prefill's GEMM path - #4952
    Iq2XxsDequant {
        k: u32,
        n: u32,
    },
    /// IQ3_S -> f32 dequant of a row-major `[n x k]` weight, for the Qwen3.5 batched
    /// prefill's GEMM path - #4952
    Iq3SDequant {
        k: u32,
        n: u32,
    },
    /// IQ3_XXS -> f32 dequant of a row-major `[n x k]` weight, for the Qwen3.5 batched
    /// prefill's GEMM path - #4952
    Iq3XxsDequant {
        k: u32,
        n: u32,
    },
    /// Q2_K -> f32 dequant of a row-major `[n x k]` weight, for the Qwen3.5 batched
    /// prefill's GEMM path - #4952
    Q2KDequant {
        k: u32,
        n: u32,
    },
    /// Q3_K -> f32 dequant of a row-major `[n x k]` weight, for batched prefill - #8025
    Q3KDequant {
        k: u32,
        n: u32,
    },
    /// IQ3_XXS GEMV (8-bit indices into a 4-magnitude grid, 7-bit sign codes) - #3963
    Iq3XxsGemv {
        k: u32,
        n: u32,
    },
    /// Q5_1 GEMV (affine 32-element block: w = q*d + m, 5th bit in qh) - #3885
    Q5_1Gemv {
        k: u32,
        n: u32,
    },
    /// Incremental attention for M=1 autoregressive decoding (PAR-020 + PAR-021)
    IncrementalAttention {
        max_seq_len: u32,
        head_dim: u32,
        n_heads: u32,
        n_kv_heads: u32,
        indirect: bool,
    },
    /// PAR-070: Multi-warp incremental attention for decode phase
    MultiWarpAttention {
        max_seq_len: u32,
        head_dim: u32,
        n_heads: u32,
        n_kv_heads: u32,
        num_warps_per_head: u32,
        indirect: bool,
    },
    /// PAR-052: KV Cache Scatter kernel
    KvCacheScatter {
        num_kv_heads: u32,
        head_dim: u32,
        max_len: u32,
    },
    /// PAR-054: KV Cache Scatter with Indirect Position (CUDA Graph Compatible)
    KvCacheScatterIndirect {
        num_kv_heads: u32,
        head_dim: u32,
        max_len: u32,
    },
    /// PAR-023: RMSNorm kernel (Root Mean Square Layer Normalization)
    RmsNorm {
        hidden_size: u32,
        epsilon: f32,
    },
    /// PAR-081: Vectorized RMSNorm kernel with 256 threads
    VectorizedRmsNorm {
        hidden_size: u32,
        epsilon: f32,
    },
    /// #5279: `RmsNorm` or `VectorizedRmsNorm` over m rows, row on grid y
    RowsRmsNorm {
        hidden_size: u32,
        epsilon: f32,
        vectorized: bool,
    },
    /// PAR-112: Batched Vectorized RMSNorm kernel
    BatchedVectorizedRmsNorm {
        hidden_size: u32,
        batch_size: u32,
        epsilon: f32,
    },
    /// PMAT-092: Batched fused residual add + RMSNorm kernel
    BatchedFusedResidualRmsNorm {
        hidden_size: u32,
        batch_size: u32,
        epsilon: f32,
    },
    /// CORRECTNESS-013: High-precision RMSNorm kernel for CPU/GPU bit-exactness
    PreciseRmsNorm {
        hidden_size: u32,
        epsilon: f32,
    },
    /// GH-559: Shared-memory RMSNorm (no warp shuffles) for Blackwell sm_121
    SharedMemRmsNorm {
        hidden_size: u32,
        epsilon: f32,
    },
    /// GH-280: Per-head QK RMSNorm (Qwen3)
    PerHeadRmsNorm {
        head_dim: u32,
        num_heads: u32,
        epsilon: f32,
    },
    /// #3413 B: Batched per-head QK RMSNorm (Qwen3 prefill).
    ///
    /// Grid (num_heads, batch, 1): block (seq_idx, head_idx) normalizes
    /// `input[(seq_idx * num_heads + head_idx) * head_dim ..][..head_dim]`.
    /// `batch` is a grid dimension only — the PTX does not depend on it.
    BatchedPerHeadRmsNorm {
        head_dim: u32,
        num_heads: u32,
        batch: u32,
        epsilon: f32,
    },
    /// PAR-114: Batched RoPE kernel
    BatchedRope {
        num_heads: u32,
        head_dim: u32,
        batch_size: u32,
        theta: f32,
    },
    /// PAR-114: Batched Residual Add kernel
    BatchedResidualAdd {
        n: u32,
        batch_size: u32,
    },
    /// PAR-114: Batched SwiGLU kernel
    BatchedSwiglu {
        n: u32,
        batch_size: u32,
    },
    /// PAR-023: Residual Add kernel for async pipeline
    ResidualAdd {
        n: u32,
    },
    /// PAR-023: Fused Residual Add + RMSNorm kernel
    FusedResidualRmsNorm {
        hidden_size: u32,
        epsilon: f32,
    },
    /// PAR-076: Fused RMSNorm + Q4K GEMV kernel
    FusedRmsNormQ4KGemv {
        k: u32,
        n: u32,
        epsilon: f32,
    },

    /// PAR-077: Fused gate + up Q4K GEMV kernel
    FusedGateUpQ4KGemv {
        k: u32,
        n: u32,
    },

    /// CCG-1.3a: Qwen4 PLE signed-sqrt sigmoid gate-value kernel
    Qwen4PleGateVal { c: u32, h: u32 },

    /// CCG-1.3a: Qwen4 PLE dilated causal conv1d + SiLU + residual kernel
    Qwen4PleDilatedConv1d { ch: u32, k: u32, dil: u32 },

    /// PMAT-034: Fused gate + up + SwiGLU HW DP4A Q4K GEMV kernel
    /// Eliminates 2 kernel launches + 4 intermediate buffer passes
    FusedGateUpSwigluHwDp4aQ4KGemv {
        k: u32,
        n: u32,
    },

    /// QWEN-009: 3-way fused kernel: RMSNorm → Gate/Up Q4K GEMV → SwiGLU
    FusedRmsNormGateUpSwigluQ4K {
        k: u32,
        n: u32,
        epsilon: f32,
    },

    // =========================================================================
    // PAR-023: Activation and Element-wise Kernels for GPU-Resident Pipeline
    // =========================================================================
    /// SiLU activation: output = x * sigmoid(x)
    Silu {
        n: u32,
    },

    /// GELU activation: output ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
    Gelu {
        n: u32,
    },

    /// Element-wise multiply: output = input1 * input2
    ElementwiseMul {
        n: u32,
    },

    /// Fused SwiGLU: output = silu(gate) * up
    FusedSwiglu {
        n: u32,
    },

    /// PMAT-PERF-009: Fused Q/K/V projection kernel
    FusedQKV {
        hidden_size: u32,
        kv_dim: u32,
    },

    /// PMAT-PERF-009: Fused Gate+Up FFN kernel with SwiGLU
    FusedGateUp {
        hidden_size: u32,
        intermediate_size: u32,
    },

    /// PAR-060: RoPE (Rotary Position Embedding) kernel
    Rope {
        num_heads: u32,
        head_dim: u32,
        theta: f32,
    },
    /// PAR-054: RoPE with Indirect Position (CUDA Graph Compatible)
    RopeIndirect {
        num_heads: u32,
        head_dim: u32,
        theta: f32,
    },
    /// CORRECTNESS-011: RoPE NEOX style (split halves)
    RopeNeox {
        num_heads: u32,
        head_dim: u32,
        theta: f32,
    },
    /// CORRECTNESS-011: RoPE NEOX Indirect (CUDA Graph compatible)
    RopeNeoxIndirect {
        num_heads: u32,
        head_dim: u32,
        theta: f32,
    },
    /// CORRECTNESS-013: Precise RoPE NEOX Indirect (no .approx trig)
    PreciseRopeNeoxIndirect {
        num_heads: u32,
        head_dim: u32,
        theta: f32,
    },
    /// PAR-062: ArgMax block reduction kernel
    ArgMax {
        length: u32,
    },
    /// PAR-062: ArgMax final reduction kernel
    ArgMaxFinal {
        num_blocks: u32,
    },
    /// #5279: [`Self::ArgMax`] over `m` rows, one per `%ctaid.y`.
    ArgMaxRows { length: u32 },
    /// #5279: [`Self::ArgMaxFinal`] over `m` rows, one per `%ctaid.y`.
    ArgMaxFinalRows { num_blocks: u32 },
    /// QWEN-007: Q8 dequantization kernel for KV cache
    Q8Dequant {
        n: u32,
    },
    /// PMAT-024: Q4K dequantization kernel for cuBLAS GEMM prefill
    Q4KDequant {
        k: u32,
        n: u32,
    },
    /// PMAT-026: Q6K dequantization kernel for cuBLAS GEMM prefill
    Q6KDequant {
        k: u32,
        n: u32,
    },
    /// PMAT-065: Q4K → FP16 direct dequantization (no F32 intermediate)
    Q4KDequantFp16 {
        k: u32,
        n: u32,
    },
    /// PMAT-3477 (#3090): fused causal depthwise conv1d + SiLU, one decode step.
    GdnCausalConv1dSilu { channels: u32, kernel_size: u32 },
    /// PMAT-3477 (#3090): per-head L2 normalisation of Gated `DeltaNet` q/k, in place.
    GdnPerHeadL2Norm {
        head_dim: u32,
        num_heads: u32,
        epsilon: f32,
    },
    /// PMAT-3477 (#3090): the Gated `DeltaNet` per-head `dt`/`beta` gates.
    GdnGates { num_heads: u32 },
    /// PMAT-3477 (#3090, #3346/#3510): the gated delta-rule recurrence, one token.
    /// `num_k_heads`/`head_k_dim` are APPENDED (never reordered — a line-keyed guard
    /// baseline points into this file); value head `h` reads key head `h % num_k_heads`.
    GdnDeltaRule {
        num_v_heads: u32,
        head_v_dim: u32,
        num_k_heads: u32,
        head_k_dim: u32,
    },
    /// PMAT-3477 (#3090): gated RMSNorm — the Gated `DeltaNet` output norm.
    GdnGatedRmsNorm {
        head_dim: u32,
        num_heads: u32,
        epsilon: f32,
    },
    /// PMAT-3477 (#3090): `x *= sigmoid(gate)`, the full-attention output gate.
    GdnSigmoidGate { n: u32 },
    /// PMAT-3477 (#3090): de-interleave the joint `[q | gate]` Q projection.
    GdnSplitInterleaved { num_heads: u32, head_dim: u32 },
    /// PMAT-3477 (#3090): partial NEOX RoPE over the first `n_rot` dimensions.
    GdnPartialNeoxRope {
        num_heads: u32,
        head_dim: u32,
        n_rot: u32,
    },
    /// PMAT-3477 (#3090): single-query decode attention, `head_dim <= 256`.
    GdnDecodeAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    },
    /// aprender#4233: [`Self::GdnPartialNeoxRope`] reading `position` from a
    /// device `u32`, so a captured decode graph replays at any position.
    GdnPartialNeoxRopeIndirect {
        num_heads: u32,
        head_dim: u32,
        n_rot: u32,
    },
    /// #5279: [`Self::GdnPartialNeoxRopeIndirect`] over m decode slots, row
    /// `r` at the device position `pos[r]`.
    GdnPartialNeoxRopeSlots {
        num_heads: u32,
        head_dim: u32,
        n_rot: u32,
    },
    /// aprender#4233: [`Self::GdnDecodeAttention`] with `seq_len = *pos + 1`
    /// read on the device.
    GdnDecodeAttentionIndirect {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    },
    /// aprender#4233: `cache[*pos * row ..][..row] = src`, the graph-safe KV append.
    GdnKvRowScatterIndirect { row: u32 },
    /// #5279: the KV append for `m` slots, row `r` of `src` into the cache
    /// named by `table[r]` at `pos[r]`.
    GdnKvRowScatterSlots { row: u32 },
    /// aprender#4273: decode attention split over the sequence, one block per
    /// (head, `split_len` positions); writes per-split partials.
    GdnDecodeAttentionSplit {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        split_len: u32,
    },
    /// aprender#4273: combine the partials of [`Self::GdnDecodeAttentionSplit`].
    GdnDecodeAttentionReduce {
        num_heads: u32,
        head_dim: u32,
        split_len: u32,
    },
    /// #5279: [`Self::GdnDecodeAttentionSplit`] for m decode slots in one launch.
    GdnDecodeAttentionSplitSlots {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        split_len: u32,
    },
    /// #5279: [`Self::GdnDecodeAttentionReduce`] for m decode slots in one launch.
    GdnDecodeAttentionReduceSlots {
        num_heads: u32,
        head_dim: u32,
        split_len: u32,
    },
}
