impl Default for CudaKernels {
    fn default() -> Self {
        Self::new()
    }
}

/// BUG-GGUF-001 FIX: Generate Q4_0 GEMV PTX with correct candle layout
///
/// The GGUF Q4_0 format uses "candle layout" where:
/// - 16 bytes contain 32 nibbles for 32 weights
/// - Low nibbles (byte & 0x0F) map to positions 0-15
/// - High nibbles (byte >> 4) map to positions 16-31
///
/// The trueno Q4_0GemvKernel incorrectly uses interleaved layout where:
/// - Thread 0 → byte 0 low nibble (position 0)
/// - Thread 1 → byte 0 high nibble (position 1)
/// - Thread 2 → byte 1 low nibble (position 2)
/// - etc.
///
/// This function generates correct PTX for GGUF Q4_0 models.
fn generate_q4_0_candle_ptx(k: u32, n: u32) -> String {
    // k and n are used for grid size configuration in the caller, not embedded in PTX
    let _ = (k, n);

    // Note: num_blocks is computed dynamically in PTX from k_dim parameter
    // This allows the same kernel to work for any K dimension
    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// BUG-GGUF-001 FIX: Q4_0 GEMV with candle nibble layout
// Each warp (32 threads) computes one output element
// Thread 0-15: use low nibbles from bytes 0-15
// Thread 16-31: use high nibbles from bytes 0-15
.visible .entry q4_0_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<32>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h<4>;
    .reg .pred %p<8>;

    // r0=tid, r1=ctaid, r2=n_dim, r3=k_dim
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    // Bounds check: if ctaid >= n_dim, exit
    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_exit;

    // f0 = accumulator
    mov.f32 %f0, 0f00000000;

    // r4 = num_blocks = ceil(k_dim / 32)
    add.u32 %r4, %r3, 31;
    shr.u32 %r4, %r4, 5;

    // rd3 = row_base = w_ptr + ctaid * num_blocks * 18
    mul.lo.u32 %r5, %r4, 18;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // r6 = blk_idx (loop counter)
    mov.u32 %r6, 0;

$L_blk_loop:
    setp.ge.u32 %p1, %r6, %r4;
    @%p1 bra $L_blk_loop_end;

    // rd4 = blk_addr = row_base + blk_idx * 18
    mul.wide.u32 %rd4, %r6, 18;
    add.u64 %rd4, %rd3, %rd4;

    // f1 = scale d (fp16 at offset 0) - use b16 register for f16 conversion
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    // rd5 = qs_base = blk_addr + 2
    add.u64 %rd5, %rd4, 2;

    // CANDLE LAYOUT:
    // Thread 0-15 read bytes 0-15 (low nibbles -> positions 0-15)
    // Thread 16-31 read bytes 0-15 (high nibbles -> positions 16-31)
    // r8 = byte_idx = tid < 16 ? tid : tid - 16
    setp.ge.u32 %p2, %r0, 16;
    mov.u32 %r8, %r0;
    @%p2 sub.u32 %r8, %r0, 16;

    // Load byte from qs[byte_idx]
    cvt.u64.u32 %rd6, %r8;
    add.u64 %rd6, %rd5, %rd6;
    ld.global.u8 %r9, [%rd6];

    // r10 = nibble value
    // Threads 0-15: low nibble (byte & 0xF)
    // Threads 16-31: high nibble (byte >> 4)
    mov.u32 %r10, %r9;
    @%p2 shr.u32 %r10, %r9, 4;
    and.b32 %r10, %r10, 15;

    // r11 = centered value = nibble - 8 (as signed)
    sub.u32 %r11, %r10, 8;

    // f2 = dequantized = d * centered
    cvt.rn.f32.s32 %f2, %r11;
    mul.f32 %f2, %f1, %f2;

    // r12 = x_idx = blk_idx * 32 + tid
    shl.b32 %r12, %r6, 5;
    add.u32 %r12, %r12, %r0;

    // Bounds check for last block
    setp.ge.u32 %p3, %r12, %r3;
    @%p3 bra $L_skip_mul;

    // f3 = x[x_idx]
    cvt.u64.u32 %rd7, %r12;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd2, %rd7;
    ld.global.f32 %f3, [%rd7];

    // f0 += f2 * f3
    fma.rn.f32 %f0, %f2, %f3, %f0;

$L_skip_mul:
    add.u32 %r6, %r6, 1;
    bra $L_blk_loop;

$L_blk_loop_end:
    // Warp reduction using shfl.sync.down
    shfl.sync.down.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.down.b32 %f5, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f5;
    shfl.sync.down.b32 %f6, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f6;
    shfl.sync.down.b32 %f7, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f7;
    shfl.sync.down.b32 %f8, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f8;

    // Thread 0 writes result
    setp.ne.u32 %p4, %r0, 0;
    @%p4 bra $L_exit;

    // y[ctaid] = f0
    mul.wide.u32 %rd8, %r1, 4;
    add.u64 %rd8, %rd0, %rd8;
    st.global.f32 [%rd8], %f0;

$L_exit:
    ret;
}
",
    )
}

/// PMAT-782 FIX: Generate Q4_1 GEMV PTX with correct candle (GGML) layout.
///
/// The GGUF Q4_1 format uses the same interleaved "candle layout" as Q4_0:
/// - 16 bytes contain 32 nibbles for 32 weights
/// - Low nibbles (byte & 0x0F) map to positions 0-15
/// - High nibbles (byte >> 4) map to positions 16-31
///
/// Q4_1 differs from Q4_0 only in dequantization: it is AFFINE, `val = d*nibble + m`
/// (a per-block fp16 min `m` at byte offset 2), with NO `- 8` centering. The block is
/// 20 bytes: `d` (fp16 @0) + `m` (fp16 @2) + 16 packed nibble bytes (@4).
///
/// The trueno `Q4_1GemvKernel` incorrectly used CONSECUTIVE layout (byte = tid/2,
/// nibble = tid&1), so every value index ≥1 mapped to the wrong nibble → garbage
/// logits for any Q4_1 tensor (e.g. Qwen2-0.5B FFN-down). This is the same defect
/// class BUG-GGUF-001/002 fixed for Q4_0/Q5_0; Q4_1 was simply never routed to a
/// candle generator. This function generates correct PTX for GGUF Q4_1 weights.
fn generate_q4_1_candle_ptx(k: u32, n: u32) -> String {
    // k and n are used for grid size configuration in the caller, not embedded in PTX
    let _ = (k, n);

    // Q4_1 block: 2 bytes (d fp16) + 2 bytes (m fp16) + 16 bytes (qs) = 20 bytes
    // Note: num_blocks is computed dynamically in PTX from k_dim parameter
    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// PMAT-782 FIX: Q4_1 GEMV with candle nibble layout (affine dequant d*q + m)
// Each warp (32 threads) computes one output element
// Thread 0-15: use low nibbles from bytes 0-15
// Thread 16-31: use high nibbles from bytes 0-15
.visible .entry q4_1_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<32>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h<4>;
    .reg .pred %p<8>;

    // r0=tid, r1=ctaid, r2=n_dim, r3=k_dim
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    // Bounds check: if ctaid >= n_dim, exit
    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_exit;

    // f0 = accumulator
    mov.f32 %f0, 0f00000000;

    // r4 = num_blocks = ceil(k_dim / 32)
    add.u32 %r4, %r3, 31;
    shr.u32 %r4, %r4, 5;

    // rd3 = row_base = w_ptr + ctaid * num_blocks * 20
    mul.lo.u32 %r5, %r4, 20;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // r6 = blk_idx (loop counter)
    mov.u32 %r6, 0;

$L_blk_loop:
    setp.ge.u32 %p1, %r6, %r4;
    @%p1 bra $L_blk_loop_end;

    // rd4 = blk_addr = row_base + blk_idx * 20
    mul.wide.u32 %rd4, %r6, 20;
    add.u64 %rd4, %rd3, %rd4;

    // f1 = scale d (fp16 at offset 0)
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    // f4 = min m (fp16 at offset 2)
    add.u64 %rd5, %rd4, 2;
    ld.global.b16 %h1, [%rd5];
    cvt.f32.f16 %f4, %h1;

    // rd6 = qs_base = blk_addr + 4
    add.u64 %rd6, %rd4, 4;

    // CANDLE LAYOUT:
    // Thread 0-15 read bytes 0-15 (low nibbles -> positions 0-15)
    // Thread 16-31 read bytes 0-15 (high nibbles -> positions 16-31)
    // r8 = byte_idx = tid < 16 ? tid : tid - 16
    setp.ge.u32 %p2, %r0, 16;
    mov.u32 %r8, %r0;
    @%p2 sub.u32 %r8, %r0, 16;

    // Load byte from qs[byte_idx]
    cvt.u64.u32 %rd7, %r8;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r9, [%rd7];

    // r10 = nibble value
    // Threads 0-15: low nibble (byte & 0xF)
    // Threads 16-31: high nibble (byte >> 4)
    mov.u32 %r10, %r9;
    @%p2 shr.u32 %r10, %r9, 4;
    and.b32 %r10, %r10, 15;

    // Q4_1 affine dequant: f2 = d * nibble + m (no centering)
    cvt.rn.f32.u32 %f2, %r10;
    fma.rn.f32 %f2, %f1, %f2, %f4;

    // r12 = x_idx = blk_idx * 32 + tid
    shl.b32 %r12, %r6, 5;
    add.u32 %r12, %r12, %r0;

    // Bounds check for last block
    setp.ge.u32 %p3, %r12, %r3;
    @%p3 bra $L_skip_mul;

    // f3 = x[x_idx]
    cvt.u64.u32 %rd8, %r12;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.f32 %f3, [%rd8];

    // f0 += f2 * f3
    fma.rn.f32 %f0, %f2, %f3, %f0;

$L_skip_mul:
    add.u32 %r6, %r6, 1;
    bra $L_blk_loop;

$L_blk_loop_end:
    // Warp reduction using shfl.sync.down
    shfl.sync.down.b32 %f5, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f5;
    shfl.sync.down.b32 %f6, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f6;
    shfl.sync.down.b32 %f7, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f7;
    shfl.sync.down.b32 %f8, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f8;
    shfl.sync.down.b32 %f9, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f9;

    // Thread 0 writes result
    setp.ne.u32 %p4, %r0, 0;
    @%p4 bra $L_exit;

    // y[ctaid] = f0
    mul.wide.u32 %rd9, %r1, 4;
    add.u64 %rd9, %rd0, %rd9;
    st.global.f32 [%rd9], %f0;

$L_exit:
    ret;
}
",
    )
}

/// #3477 / "no model left behind": IQ4_XS (GGML type 23) GEMV, row-major.
///
/// `Qwen3.5-4B-UD-Q4_K_XL` stores `ffn_gate`/`ffn_up` in blk.12, 13, 16 … as
/// IQ4_XS. These are the large tensors — `[2560, 9216]` — so this is the kernel
/// that decides whether the model generates, not merely whether it loads.
///
/// PORT OF A VERIFIED REFERENCE, not a fresh transcription. The layout below is
/// `quantize::iq4_xs::dequantize_iq4_xs_block`, which its own header records as
/// transcribed from llama.cpp `ggml-quants.c` @ df03399 and independently
/// confirmed against gguf-py's numpy dequantizers at 50 random blocks per type.
/// Any disagreement between this kernel and that function is this kernel's bug.
///
/// Super-block: 136 bytes / 256 elements (4.25 bits per weight).
/// ```text
///   [0..2)    d         f16 super-block scale
///   [2..4)    scales_h  u16, two high bits of each sub-block scale
///   [4..8)    scales_l  4 bytes, four bits of each sub-block scale
///   [8..136)  qs        128 bytes = 8 sub-blocks x 16 bytes, two 4-bit
///                       indices per byte into the 16 non-linear IQ4_NL levels
/// ```
/// Per sub-block `ib`: `ls = (scales_l[ib/2] >> (4*(ib%2))) & 0xf | ((scales_h >> (2*ib)) & 3) << 4`
/// (6 bits), then `dl = d * (ls - 32)`, and element `j` of the low half is
/// `dl * KVALUES_IQ4NL[byte & 0xf]`, the high half `dl * KVALUES_IQ4NL[byte >> 4]`.
///
/// THREAD MAPPING. One warp per output row. Element `e = tid + 32*m` for
/// `m` in 0..8, and because `tid < 32` this gives `ib == m` and `jj == tid`
/// exactly — so each thread handles precisely one element of each sub-block and
/// the per-sub-block scale is computed once per iteration rather than per
/// element. `tid >> 4` selects the high or low nibble; `tid & 15` is the byte.
///
/// LAYOUT-001: row `i` starts at `w_ptr + i * nb * 136` and runs contiguously.
/// Row-major, no transpose, no `*_colmajor` kernel in reach.
///
/// ALIGNMENT: 136 is even and `w_ptr` is device-aligned, so every block address
/// is even and the two 16-bit loads (`d` at +0, `scales_h` at +2) are aligned.
/// `scales_l` and `qs` are read as bytes, which needs no alignment at all.
/// Threads per block (4 warps) for `iq4_xs_gemv_warp_reduce`.
pub const IQ4_XS_GEMV_BLOCK_THREADS: u32 = 128;

/// Validate pointer alignment for `iq4_xs_gemv_warp_reduce` (`w_ptr` 4B for `ld.global.u32`,
/// `x_ptr` 16B for `ld.global.v4.f32`).
pub fn validate_iq4_xs_gemv_alignment(weight_ptr: u64, input_ptr: u64) -> Result<(), String> {
    if !weight_ptr.is_multiple_of(4) {
        return Err(format!(
            "iq4_xs_gemv_into: w_ptr 0x{weight_ptr:x} not 4-byte aligned"
        ));
    }
    if !input_ptr.is_multiple_of(16) {
        return Err(format!(
            "iq4_xs_gemv_into: x_ptr 0x{input_ptr:x} not 16-byte aligned"
        ));
    }
    Ok(())
}

/// 4-warp coalesced IQ4_XS GEMV: 128-byte coalesced `u32` `qs` loads, `v4.f32` `x` loads,
/// shared-memory `f32` codebook (`s_lut[16]`), and 4-warp K-strided reduction (`s_warp[4]`).
/// ALIGNMENT: requires 4-byte aligned `w_ptr` (satisfied by device `cuMemAlloc` buffers;
/// `136 % 4 == 0` keeps `d|scales_h` (+0), `scales_l` (+4), and `qs` (+8) 4-byte aligned)
/// and 16-byte aligned `x_ptr` for full-super-block `ld.global.v4.f32`.
fn generate_iq4_xs_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);
    let mut ptx = String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

.global .align 4 .s32 kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

.visible .entry iq4_xs_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .shared .align 4 .f32 s_lut[16];
    .shared .align 4 .f32 s_warp[4];
    .reg .u32 %r<24>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<20>;
    .reg .b16 %h<2>;
    .reg .pred %p<12>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_iq_exit;

    mov.u64 %rd10, s_lut;
    setp.lt.u32 %p1, %r0, 16;
    @!%p1 bra $L_iq_lut_done;
    mov.u64 %rd11, kvalues_iq4nl;
    mul.wide.u32 %rd12, %r0, 4;
    add.u64 %rd11, %rd11, %rd12;
    ld.global.s32 %r4, [%rd11];
    cvt.rn.f32.s32 %f1, %r4;
    add.u64 %rd13, %rd10, %rd12;
    st.shared.f32 [%rd13], %f1;
$L_iq_lut_done:
    bar.sync 0;

    add.u32 %r4, %r3, 255;
    shr.u32 %r4, %r4, 8;
    shr.u32 %r5, %r3, 8;
    shr.u32 %r6, %r0, 5;
    and.b32 %r7, %r0, 31;
    shr.u32 %r8, %r7, 2;
    and.b32 %r9, %r7, 3;
    shl.b32 %r9, %r9, 2;
    shl.b32 %r10, %r8, 2;
    shl.b32 %r11, %r8, 1;
    shl.b32 %r12, %r8, 5;
    add.u32 %r12, %r12, %r9;

    mul.lo.u32 %r14, %r4, 136;
    mul.wide.u32 %rd3, %r1, %r14;
    add.u64 %rd3, %rd1, %rd3;
    mul.wide.u32 %rd14, %r7, 4;
    add.u64 %rd14, %rd14, 8;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r13, %r6;

$L_iq_blk:
    setp.ge.u32 %p2, %r13, %r4;
    @%p2 bra $L_iq_blk_end;

    mul.wide.u32 %rd4, %r13, 136;
    add.u64 %rd4, %rd3, %rd4;
    ld.global.u32 %r14, [%rd4];
    mov.b32 {%h0, %h1}, %r14;
    cvt.f32.f16 %f1, %h0;
    shr.u32 %r15, %r14, 16;
    ld.global.u32 %r16, [%rd4+4];
    shr.u32 %r17, %r16, %r10;
    and.b32 %r17, %r17, 15;
    shr.u32 %r18, %r15, %r11;
    and.b32 %r18, %r18, 3;
    shl.b32 %r18, %r18, 4;
    or.b32 %r17, %r17, %r18;
    cvt.rn.f32.u32 %f2, %r17;
    sub.f32 %f2, %f2, 0f42000000;
    mul.f32 %f2, %f1, %f2;

    add.u64 %rd5, %rd4, %rd14;
    ld.global.u32 %r19, [%rd5];

    shl.b32 %r20, %r13, 8;
    add.u32 %r20, %r20, %r12;
    setp.lt.u32 %p3, %r13, %r5;
    @!%p3 bra $L_iq_tail_x;
    mul.wide.u32 %rd6, %r20, 4;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6];
    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd6+64];
    bra $L_iq_dot;

$L_iq_tail_x:
",
    );
    for (i, off) in [
        (4, 0),
        (5, 1),
        (6, 2),
        (7, 3),
        (8, 16),
        (9, 17),
        (10, 18),
        (11, 19),
    ] {
        ptx.push_str(&format!(
            concat!(
                "    mov.f32 %f{i}, 0f00000000;\n",
                "    add.u32 %r21, %r20, {off};\n",
                "    setp.lt.u32 %p4, %r21, %r3;\n",
                "    @!%p4 bra $L_iq_tx_{i};\n",
                "    mul.wide.u32 %rd6, %r21, 4;\n",
                "    add.u64 %rd6, %rd2, %rd6;\n",
                "    ld.global.f32 %f{i}, [%rd6];\n",
                "$L_iq_tx_{i}:\n",
            ),
            i = i,
            off = off,
        ));
    }
    ptx.push_str("$L_iq_dot:\n    mov.f32 %f3, 0f00000000;\n");
    for b in 0..4u32 {
        let (sl, sh, fl, fh) = (b * 8, b * 8 + 4, 4 + b, 8 + b);
        ptx.push_str(&format!(
            concat!(
                "    shr.u32 %r21, %r19, {sl};\n",
                "    and.b32 %r21, %r21, 15;\n",
                "    mul.wide.u32 %rd7, %r21, 4;\n",
                "    add.u64 %rd7, %rd10, %rd7;\n",
                "    ld.shared.f32 %f12, [%rd7];\n",
                "    fma.rn.f32 %f3, %f12, %f{fl}, %f3;\n",
                "    shr.u32 %r22, %r19, {sh};\n",
                "    and.b32 %r22, %r22, 15;\n",
                "    mul.wide.u32 %rd8, %r22, 4;\n",
                "    add.u64 %rd8, %rd10, %rd8;\n",
                "    ld.shared.f32 %f13, [%rd8];\n",
                "    fma.rn.f32 %f3, %f13, %f{fh}, %f3;\n",
            ),
            sl = sl,
            sh = sh,
            fl = fl,
            fh = fh,
        ));
    }
    ptx.push_str(
        r"    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r13, %r13, 4;
    bra $L_iq_blk;

$L_iq_blk_end:
    shfl.sync.down.b32 %f14, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;
    shfl.sync.down.b32 %f14, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;
    shfl.sync.down.b32 %f14, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;
    shfl.sync.down.b32 %f14, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;
    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;

    setp.eq.u32 %p5, %r7, 0;
    @!%p5 bra $L_iq_wr_done;
    mov.u64 %rd11, s_warp;
    mul.wide.u32 %rd12, %r6, 4;
    add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;
$L_iq_wr_done:
    bar.sync 0;

    setp.ne.u32 %p6, %r0, 0;
    @%p6 bra $L_iq_exit;
    mov.u64 %rd11, s_warp;
    ld.shared.f32 %f14, [%rd11];
    ld.shared.f32 %f15, [%rd11+4];
    ld.shared.f32 %f16, [%rd11+8];
    ld.shared.f32 %f17, [%rd11+12];
    add.f32 %f14, %f14, %f15;
    add.f32 %f16, %f16, %f17;
    add.f32 %f0, %f14, %f16;

    mul.wide.u32 %rd12, %r1, 4;
    add.u64 %rd12, %rd0, %rd12;
    st.global.f32 [%rd12], %f0;

$L_iq_exit:
    ret;
}
",
    );
    ptx
}

/// #3885: Q5_1 (GGML type 7) GEMV, row-major.
///
/// The simplest kernel in this file and the last blocker on
/// `Qwen2.5-0.5B-Instruct-IQ4_XS`, which carries 24 Q5_1 tensors among 290.
/// A legacy 32-element block in 24 bytes: `d` f16 at +0, `m` f16 at +2, `qh`
/// u32 at +4, `qs[16]` at +8. No codebook, no sign bytes, no sub-block scales.
///
/// The one subtlety is the 5th bit, which is what distinguishes Q5_1 from Q4_1:
/// the low nibble of byte `j` takes bit `j` of `qh` and the high nibble takes
/// bit `j + 16`, each contributing 16 to the quantized value. Both nibbles of a
/// byte are 16 elements apart in the output, NOT adjacent - the reference's
/// `y[j]` / `y[j + QK5_1/2]` split, the same shape as IQ4_NL's.
///
/// Q5_1 is AFFINE, unlike every other kernel here: `w = q * d + m`. The min is
/// per-block and added after scaling, so a kernel that drops it produces values
/// with the right spread and the wrong centre.
///
/// LAYOUT-001: row-major. Row `ctaid` starts at `w_ptr + ctaid * ceil(k/32) * 24`.
fn generate_q5_1_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);

    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

.visible .entry q5_1_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<40>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<20>;
    .reg .b16 %h<4>;
    .reg .pred %p<10>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_q51_exit;

    mov.f32 %f0, 0f00000000;

    // nb = ceil(k_dim / 32)
    add.u32 %r4, %r3, 31;
    shr.u32 %r4, %r4, 5;

    // row_base = w_ptr + ctaid * nb * 24
    mul.lo.u32 %r5, %r4, 24;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // jlow = tid & 15 (byte index), jhalf = tid >> 4 (nibble select)
    and.b32 %r7, %r0, 15;
    shr.u32 %r6, %r0, 4;

    // nibble shift = jhalf * 4
    shl.b32 %r19, %r6, 2;
    // qh bit index = jlow + 16*jhalf
    shl.b32 %r23, %r6, 4;
    add.u32 %r23, %r23, %r7;

    mov.u32 %r8, 0;

$L_q51_blk:
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra $L_q51_blk_end;

    // blk_addr = row_base + blk * 24
    mul.wide.u32 %rd4, %r8, 24;
    add.u64 %rd4, %rd3, %rd4;

    // d (f16 at +0), m (f16 at +2)
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;
    ld.global.b16 %h1, [%rd4+2];
    cvt.f32.f16 %f2, %h1;

    // qh (u32 at +4)
    ld.global.u32 %r24, [%rd4+4];

    // byte = qs[jlow], qs starts at +8
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd7, %rd4, %rd7;
    add.u64 %rd7, %rd7, 8;
    ld.global.u8 %r18, [%rd7];

    // nib = (byte >> (4*jhalf)) & 0xf
    shr.u32 %r20, %r18, %r19;
    and.b32 %r20, %r20, 15;

    // hb = (qh >> (jlow + 16*jhalf)) & 1, placed at bit 4
    shr.u32 %r25, %r24, %r23;
    and.b32 %r25, %r25, 1;
    shl.b32 %r25, %r25, 4;
    or.b32 %r20, %r20, %r25;

    // w = q * d + m
    cvt.rn.f32.u32 %f4, %r20;
    fma.rn.f32 %f5, %f4, %f1, %f2;

    // x_idx = blk*32 + tid
    shl.b32 %r22, %r8, 5;
    add.u32 %r22, %r22, %r0;

    setp.ge.u32 %p3, %r22, %r3;
    @%p3 bra $L_q51_skip;

    mul.wide.u32 %rd9, %r22, 4;
    add.u64 %rd9, %rd2, %rd9;
    ld.global.f32 %f6, [%rd9];
    fma.rn.f32 %f0, %f5, %f6, %f0;

$L_q51_skip:
    add.u32 %r8, %r8, 1;
    bra $L_q51_blk;

$L_q51_blk_end:
    shfl.sync.down.b32 %f10, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f10;
    shfl.sync.down.b32 %f11, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.down.b32 %f12, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f12;
    shfl.sync.down.b32 %f13, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;

    setp.ne.u32 %p4, %r0, 0;
    @%p4 bra $L_q51_exit;

    mul.wide.u32 %rd11, %r1, 4;
    add.u64 %rd11, %rd0, %rd11;
    st.global.f32 [%rd11], %f0;

$L_q51_exit:
    ret;
}
",
    )
}

/// #3884: IQ3_S (GGML type 21) GEMV, row-major.
///
/// The most intricate codebook type here: 3.4375 bits/weight as 9-bit indices
/// into a 512-entry grid (8 bits in `qs`, the 9th in `qh`), explicit sign bytes,
/// and 4-bit scales each shared by two sub-blocks. 110 bytes per 256-element
/// super-block: `d` f16 at +0, `qs[64]` at +2, `qh[8]` at +66, `signs[32]` at
/// +74, `scales[4]` at +106.
///
/// THREAD MAPPING: 8 sub-blocks x 4 groups is exactly 32, so `ib = tid >> 2` and
/// `l = tid & 3` gives one warp lane per (sub-block, group) pair, each owning 8
/// consecutive outputs at `32*ib + 8*l`. No lane does two groups and none idles.
///
/// Two simplifications over the reference, both verified equivalent rather than
/// assumed. `KMASK_IQ2XS` is `[1,2,4,8,16,32,64,128]`, so `sign_byte & KMASK[j]`
/// is just bit `j`. And ggml's `(qh << (8-2l)) & 256` / `(qh << (7-2l)) & 256`
/// select bits `2l` and `2l+1` of `qh`, so they become `((qh >> 2l) & 1) << 8`.
///
/// The scale pairing is the part a port gets wrong: the reference walks
/// `ib32` in steps of 2 with an inner `half`, indexing `scales[ib32/2]` and
/// taking the low nibble for `half == 0`. For a flat `ib` that is
/// `scales[ib >> 1]`, low nibble when `ib & 1 == 0` — the same byte serves two
/// consecutive sub-blocks.
///
/// LAYOUT-001: row-major. Row `ctaid` starts at `w_ptr + ctaid * ceil(k/256) * 110`.
fn generate_iq3_s_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);

    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// IQ3S_GRID: quantize::iq_grids::IQ3S_GRID, 512 packed 4-byte codebook entries.
.global .align 4 .u32 iq3s_grid_g[512] = {
    16843009, 16843011, 16843013, 16843019, 16843023, 16843521, 16843523, 16843525,
    16843529, 16843533, 16844033, 16844035, 16844043, 16844551, 16845057, 16845061,
    16845067, 16845071, 16845571, 16845575, 16846081, 16846085, 16846595, 16846601,
    16846607, 16974081, 16974083, 16974085, 16974089, 16974593, 16974595, 16974603,
    16975105, 16975111, 16975119, 16975619, 16975627, 16976137, 16977155, 16977163,
    16977669, 17105153, 17105155, 17105163, 17105167, 17105665, 17105671, 17105677,
    17106179, 17106187, 17106689, 17106697, 17107205, 17107211, 17107215, 17107715,
    17107719, 17108737, 17108743, 17236231, 17236739, 17236747, 17237249, 17237253,
    17237763, 17237767, 17237773, 17238281, 17238785, 17238789, 17239311, 17239811,
    17239819, 17367297, 17367815, 17367823, 17368323, 17368329, 17368837, 17369345,
    17369351, 17369859, 17370881, 17498373, 17498377, 17499393, 17499397, 17499405,
    17499911, 17500419, 17500427, 17500431, 17501453, 17501959, 17629453, 17629955,
    17629959, 17630979, 17632005, 17633027, 17760513, 17760517, 17760521, 17761537,
    17761541, 17761549, 17762055, 17763073, 17763081, 50397441, 50397443, 50397445,
    50397449, 50397953, 50397955, 50397959, 50397963, 50397967, 50398465, 50398469,
    50398979, 50398985, 50398989, 50400009, 50400013, 50400515, 50401029, 50528513,
    50528515, 50528519, 50528525, 50529025, 50529033, 50529539, 50530049, 50530055,
    50530563, 50531073, 50531077, 50532097, 50532109, 50659585, 50660101, 50660107,
    50660111, 50660609, 50660617, 50661125, 50661633, 50661639, 50662155, 50662657,
    50663173, 50790659, 50790665, 50790671, 50791169, 50791175, 50791683, 50791695,
    50792193, 50792201, 50792707, 50793733, 50794241, 50921735, 50921739, 50922245,
    50922249, 50923267, 50923271, 50923781, 50923789, 50924289, 50924297, 51052803,
    51053313, 51053319, 51053827, 51054337, 51054341, 51055363, 51184897, 51184905,
    51184911, 51185929, 51185933, 51314947, 51314951, 51315457, 51315461, 51315971,
    51316491, 51316995, 51318021, 51318529, 83951873, 83951875, 83951879, 83951883,
    83951887, 83952385, 83952389, 83952393, 83952397, 83952899, 83952903, 83952911,
    83953409, 83953413, 83953923, 83953927, 83953931, 83954433, 83954437, 83954959,
    83955457, 83955463, 83955467, 84082945, 84082949, 84083457, 84083463, 84083471,
    84083973, 84083979, 84084483, 84084489, 84084997, 84085507, 84214019, 84214025,
    84214031, 84215043, 84215047, 84215553, 84215567, 84216067, 84216583, 84216591,
    84217603, 84217609, 84345089, 84345093, 84345099, 84345603, 84346117, 84346121,
    84346627, 84346631, 84347141, 84347649, 84348173, 84476163, 84476175, 84477185,
    84477191, 84477701, 84477707, 84478211, 84479749, 84479755, 84607241, 84607747,
    84608261, 84608783, 84609281, 84609799, 84610817, 84738305, 84738309, 84738319,
    84739331, 84740875, 84741379, 84869387, 84869891, 84870413, 84870913, 84871431,
    84871937, 117506309, 117506819, 117506823, 117506827, 117506831, 117507333, 117507843,
    117507847, 117507851, 117508357, 117508361, 117508367, 117508867, 117509383, 117509891,
    117637379, 117637383, 117637387, 117637897, 117638403, 117638407, 117639425, 117640449,
    117640965, 117640973, 117768449, 117768965, 117769473, 117769989, 117769993, 117771009,
    117899523, 117900033, 117900041, 117900547, 117900551, 117900559, 117901057, 117901571,
    117901575, 117901583, 117902091, 117903111, 118030599, 118031107, 118031117, 118031621,
    118032131, 118033157, 118033665, 118033673, 118161667, 118162177, 118162181, 118162699,
    118163205, 118163721, 118164237, 118165255, 118293261, 118294787, 118423811, 118423815,
    118424833, 118424837, 118425355, 151060737, 151060745, 151061253, 151061761, 151061769,
    151061775, 151062277, 151062787, 151063297, 151064321, 151191813, 151191823, 151192323,
    151192327, 151192837, 151193345, 151193355, 151193863, 151194371, 151194379, 151322883,
    151322887, 151323393, 151323403, 151323907, 151324423, 151324929, 151325455, 151325957,
    151326465, 151453961, 151454467, 151454471, 151454977, 151454981, 151455491, 151455499,
    151585025, 151585029, 151586057, 151586575, 151587073, 151588611, 151716107, 151716111,
    151717123, 151719173, 151847687, 151848713, 151850241, 151978753, 151978763, 151979777,
    151980295, 151980803, 184615173, 184615681, 184615689, 184616197, 184617217, 184617225,
    184617231, 184617733, 184618253, 184618761, 184746243, 184746247, 184746251, 184746757,
    184747267, 184747781, 184749829, 184877313, 184877827, 184878343, 184878849, 184878861,
    184879879, 185008389, 185008399, 185008897, 185009423, 185010441, 185010947, 185011467,
    185011975, 185139459, 185139465, 185140481, 185140997, 185141517, 185271045, 185271565,
    185273091, 185273095, 185403653, 185532677, 185532681, 185533701, 218170115, 218170119,
    218170123, 218171139, 218171143, 218172673, 218300673, 218301697, 218301711, 218303753,
    218432261, 218433289, 218433797, 218434315, 218434821, 218435329, 218562817, 218563337,
    218563843, 218564865, 218694923, 218695943, 218696965, 218824961, 218824967, 218826505,
    218828033, 218956043, 218958081, 219087619, 219087623, 251724033, 251724041, 251724047,
    251725057, 251725061, 251725581, 251726081, 251726601, 251727109, 251855109, 251855619,
    251856137, 251857159, 251857163, 251986179, 251986185, 251986689, 251986701, 251987203,
    251987713, 251988739, 252117253, 252118789, 252118795, 252119815, 252248323, 252248331,
    252248839, 252249345, 252250881, 252380421, 252381445, 252510469, 252512003, 252641537
};

.visible .entry iq3_s_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<48>;
    .reg .u64 %rd<32>;
    .reg .f32 %f<24>;
    .reg .b16 %h<4>;
    .reg .pred %p<12>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_s3_exit;

    mov.f32 %f0, 0f00000000;

    // nb = ceil(k_dim / 256)
    add.u32 %r4, %r3, 255;
    shr.u32 %r4, %r4, 8;

    // row_base = w_ptr + ctaid * nb * 110
    mul.lo.u32 %r5, %r4, 110;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // ib = tid >> 2   (0..8),  l = tid & 3   (0..4)
    shr.u32 %r6, %r0, 2;
    and.b32 %r7, %r0, 3;

    mov.u64 %rd10, iq3s_grid_g;

    mov.u32 %r8, 0;                      // blk

$L_s3_blk:
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra $L_s3_blk_end;

    mul.wide.u32 %rd4, %r8, 110;
    add.u64 %rd4, %rd3, %rd4;

    // d (f16 at +0)
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    // sc = scales[ib >> 1]   (scales at +106)
    shr.u32 %r9, %r6, 1;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd5, %rd4, %rd5;
    add.u64 %rd5, %rd5, 106;
    ld.global.u8 %r10, [%rd5];

    // nibble = ib & 1 ? (sc >> 4) : (sc & 0xf)
    and.b32 %r11, %r6, 1;
    shl.b32 %r12, %r11, 2;               // 0 or 4
    shr.u32 %r13, %r10, %r12;
    and.b32 %r13, %r13, 15;

    // db = d * (1 + 2*nib_val)
    cvt.rn.f32.u32 %f2, %r13;
    add.f32 %f2, %f2, %f2;               // 2*v
    add.f32 %f2, %f2, 0f3F800000;        // +1.0
    mul.f32 %f3, %f1, %f2;               // db

    // qh_byte = qh[ib]   (qh at +66)
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd6, %rd4, %rd6;
    add.u64 %rd6, %rd6, 66;
    ld.global.u8 %r14, [%rd6];

    // qs base = +2 + 8*ib + 2*l
    shl.b32 %r15, %r6, 3;
    shl.b32 %r16, %r7, 1;
    add.u32 %r15, %r15, %r16;
    cvt.u64.u32 %rd7, %r15;
    add.u64 %rd7, %rd4, %rd7;
    add.u64 %rd7, %rd7, 2;
    ld.global.u8 %r17, [%rd7];           // qs[8ib+2l]
    ld.global.u8 %r18, [%rd7+1];         // qs[8ib+2l+1]

    // high bits: bit(2l) and bit(2l+1) of qh_byte, each placed at 256
    shr.u32 %r19, %r14, %r16;            // qh >> 2l
    and.b32 %r20, %r19, 1;
    shl.b32 %r20, %r20, 8;
    or.b32 %r17, %r17, %r20;             // i1
    shr.u32 %r21, %r19, 1;               // qh >> (2l+1)
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 8;
    or.b32 %r18, %r18, %r21;             // i2

    // g1 = grid[i1], g2 = grid[i2]
    mul.wide.u32 %rd8, %r17, 4;
    add.u64 %rd8, %rd10, %rd8;
    ld.global.u32 %r22, [%rd8];
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd9, %rd10, %rd9;
    ld.global.u32 %r23, [%rd9];

    // sign_byte = signs[4*ib + l]   (signs at +74)
    shl.b32 %r24, %r6, 2;
    add.u32 %r24, %r24, %r7;
    cvt.u64.u32 %rd11, %r24;
    add.u64 %rd11, %rd4, %rd11;
    add.u64 %rd11, %rd11, 74;
    ld.global.u8 %r25, [%rd11];

    // col0 = blk*256 + 32*ib + 8*l
    shl.b32 %r26, %r8, 8;
    shl.b32 %r27, %r6, 5;
    add.u32 %r26, %r26, %r27;
    shl.b32 %r28, %r7, 3;
    add.u32 %r26, %r26, %r28;

    mov.u32 %r29, 0;                     // j = 0..4

$L_s3_j:
    setp.ge.u32 %p2, %r29, 4;
    @%p2 bra $L_s3_j_end;

    shl.b32 %r30, %r29, 3;               // 8*j
    shr.u32 %r31, %r22, %r30;
    and.b32 %r31, %r31, 255;             // m1
    shr.u32 %r32, %r23, %r30;
    and.b32 %r32, %r32, 255;             // m2

    // s1 = bit j of sign_byte, s2 = bit j+4
    shr.u32 %r33, %r25, %r29;
    and.b32 %r33, %r33, 1;
    add.u32 %r34, %r29, 4;
    shr.u32 %r35, %r25, %r34;
    and.b32 %r35, %r35, 1;

    cvt.rn.f32.u32 %f4, %r31;
    mul.f32 %f4, %f4, %f3;               // db * m1
    setp.ne.u32 %p3, %r33, 0;
    @%p3 neg.f32 %f4, %f4;

    cvt.rn.f32.u32 %f5, %r32;
    mul.f32 %f5, %f5, %f3;               // db * m2
    setp.ne.u32 %p4, %r35, 0;
    @%p4 neg.f32 %f5, %f5;

    // x[col0 + j]
    add.u32 %r36, %r26, %r29;
    setp.ge.u32 %p5, %r36, %r3;
    @%p5 bra $L_s3_skip1;
    mul.wide.u32 %rd12, %r36, 4;
    add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f6, [%rd12];
    fma.rn.f32 %f0, %f4, %f6, %f0;
$L_s3_skip1:

    // x[col0 + j + 4]
    add.u32 %r37, %r36, 4;
    setp.ge.u32 %p6, %r37, %r3;
    @%p6 bra $L_s3_skip2;
    mul.wide.u32 %rd13, %r37, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.f32 %f7, [%rd13];
    fma.rn.f32 %f0, %f5, %f7, %f0;
$L_s3_skip2:

    add.u32 %r29, %r29, 1;
    bra $L_s3_j;

$L_s3_j_end:
    add.u32 %r8, %r8, 1;
    bra $L_s3_blk;

$L_s3_blk_end:
    shfl.sync.down.b32 %f10, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f10;
    shfl.sync.down.b32 %f11, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.down.b32 %f12, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f12;
    shfl.sync.down.b32 %f13, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;

    setp.ne.u32 %p7, %r0, 0;
    @%p7 bra $L_s3_exit;

    mul.wide.u32 %rd14, %r1, 4;
    add.u64 %rd14, %rd0, %rd14;
    st.global.f32 [%rd14], %f0;

$L_s3_exit:
    ret;
}
",
    )
}

/// #3960: Q2_K (GGML type 10) GEMV, row-major.
///
/// 2.625 bits/weight, AFFINE: `w = d * lo(sc) * q - dmin * hi(sc)`. 84 bytes per
/// 256-element super-block: `scales[16]` at +0 (each byte: low nibble scale, high nibble
/// min), `qs[64]` at +16 (four 2-bit quants per byte), `d` f16 at +80, `dmin` f16 at +82.
///
/// THREAD MAPPING. One warp per output row; lane L owns the 8 consecutive outputs
/// 8L..8L+7 of each super-block. ggml's order is o = 128g + 32s + 16h + i, with the quant
/// at qs[32g + 16h + i] >> 2s and the scale at scales[8g + 2s + h]. Eight consecutive
/// outputs never cross a 16-wide half, so per lane per block:
///     g = L >> 4,  s = (L & 15) >> 2,  h = (L & 3) >> 1,  i = 8(L & 1) + j
/// -- ONE scale byte, ONE shift, and 8 contiguous qs bytes at 16 + 32g + 16h + 8(L & 1).
/// This mapping is reproduced in Rust by `q2k_gguf_py_parity_tests::q2_k_block_by_lanes`
/// and proven BITWISE against gguf-py before this PTX existed.
///
/// BYTE LOADS, NO ALIGNMENT ASSUMPTION. The qs run is 4-aligned relative to the tensor
/// base (84 = 4*21), but the tensor's offset in the real inference path is not something
/// this kernel can see, so it does not rely on it: each quant byte is loaded as u8.
///
/// `.rn` on the dequant arithmetic is DEFENSIVE, not load-bearing: d is f16 (11 bits),
/// times a 4-bit nibble and a 2-bit q, is at most 17 bits -- exact in f32 -- so there is
/// one rounding whether or not ptxas contracts it. (A Rust `mul_add` mutant of the same
/// expression survives for exactly this reason: it is equivalent.)
///
/// ASCII ONLY: ptxas rejects a non-ASCII byte anywhere in the module (#3477).
/// LAYOUT-001: row-major. Row `ctaid` starts at `w_ptr + ctaid * ceil(k/256) * 84`.
fn generate_q2_k_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);
    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

.visible .entry q2_k_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<40>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<24>;
    .reg .b16 %h<4>;
    .reg .pred %p<12>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_q2_exit;

    mov.f32 %f0, 0f00000000;

    // nb = ceil(k_dim / 256)
    add.u32 %r4, %r3, 255;
    shr.u32 %r4, %r4, 8;

    // row_base = w_ptr + ctaid * nb * 84
    mul.lo.u32 %r5, %r4, 84;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // lane decomposition: g = L>>4, s = (L&15)>>2, h = (L&3)>>1, odd = L&1
    shr.u32 %r6, %r0, 4;                 // g
    and.b32 %r7, %r0, 15;
    shr.u32 %r7, %r7, 2;                 // s
    and.b32 %r8, %r0, 3;
    shr.u32 %r8, %r8, 1;                 // h
    and.b32 %r9, %r0, 1;                 // odd

    // scale index = 8g + 2s + h
    shl.b32 %r10, %r6, 3;
    shl.b32 %r11, %r7, 1;
    add.u32 %r10, %r10, %r11;
    add.u32 %r10, %r10, %r8;             // sidx

    // shift = 2s
    shl.b32 %r12, %r7, 1;                // shift

    // qs run offset = 16 + 32g + 16h + 8*odd
    shl.b32 %r13, %r6, 5;
    shl.b32 %r14, %r8, 4;
    add.u32 %r13, %r13, %r14;
    shl.b32 %r14, %r9, 3;
    add.u32 %r13, %r13, %r14;
    add.u32 %r13, %r13, 16;              // qoff

    // this lane's first output within a block = 8L
    shl.b32 %r15, %r0, 3;

    cvt.u64.u32 %rd4, %r10;              // sidx
    cvt.u64.u32 %rd5, %r13;              // qoff

    mov.u32 %r16, 0;                     // blk

$L_q2_blk:
    setp.ge.u32 %p1, %r16, %r4;
    @%p1 bra $L_q2_blk_end;

    mul.wide.u32 %rd6, %r16, 84;
    add.u64 %rd6, %rd3, %rd6;            // block base

    // d (f16 at +80), dmin (f16 at +82)
    ld.global.b16 %h0, [%rd6+80];
    cvt.f32.f16 %f1, %h0;                // d
    ld.global.b16 %h1, [%rd6+82];
    cvt.f32.f16 %f2, %h1;                // dmin

    // sc = scales[sidx]: low nibble scales d, high nibble scales dmin
    add.u64 %rd7, %rd6, %rd4;
    ld.global.u8 %r17, [%rd7];
    and.b32 %r18, %r17, 15;              // scale nibble
    shr.u32 %r19, %r17, 4;               // min nibble
    cvt.rn.f32.u32 %f3, %r18;
    mul.rn.f32 %f3, %f1, %f3;            // dl = d * lo
    cvt.rn.f32.u32 %f4, %r19;
    mul.rn.f32 %f4, %f2, %f4;            // ml = dmin * hi

    add.u64 %rd8, %rd6, %rd5;            // this lane's qs run

    // col0 = blk*256 + 8L
    shl.b32 %r20, %r16, 8;
    add.u32 %r20, %r20, %r15;

    mov.u32 %r21, 0;                     // j = 0..8

$L_q2_j:
    setp.ge.u32 %p2, %r21, 8;
    @%p2 bra $L_q2_j_end;

    cvt.u64.u32 %rd9, %r21;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r22, [%rd9];
    shr.u32 %r22, %r22, %r12;
    and.b32 %r22, %r22, 3;               // q

    cvt.rn.f32.u32 %f5, %r22;
    mul.rn.f32 %f5, %f3, %f5;            // dl * q
    sub.rn.f32 %f5, %f5, %f4;            // - ml   (the affine min)

    add.u32 %r23, %r20, %r21;            // col
    setp.ge.u32 %p3, %r23, %r3;
    @%p3 bra $L_q2_skip;
    mul.wide.u32 %rd10, %r23, 4;
    add.u64 %rd10, %rd2, %rd10;
    ld.global.f32 %f6, [%rd10];
    fma.rn.f32 %f0, %f5, %f6, %f0;
$L_q2_skip:

    add.u32 %r21, %r21, 1;
    bra $L_q2_j;

$L_q2_j_end:
    add.u32 %r16, %r16, 1;
    bra $L_q2_blk;

$L_q2_blk_end:
    shfl.sync.down.b32 %f10, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f10;
    shfl.sync.down.b32 %f11, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.down.b32 %f12, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f12;
    shfl.sync.down.b32 %f13, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;

    setp.ne.u32 %p7, %r0, 0;
    @%p7 bra $L_q2_exit;

    mul.wide.u32 %rd14, %r1, 4;
    add.u64 %rd14, %rd0, %rd14;
    st.global.f32 [%rd14], %f0;

$L_q2_exit:
    ret;
}
",
    )
}

/// #8025: Q3_K (GGML type 11) GEMV, row-major (110 bytes / 256 values).
/// `hmask[32]` at +0, `qs[64]` at +32, `scales[12]` at +96, `d` f16 at +108.
/// Byte-wise `ld.global.u8` loads for all unaligned fields (`110 % 4 == 2`).
/// ASCII ONLY: ptxas rejects non-ASCII bytes anywhere in the module (#3477).
fn generate_q3_k_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);
    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64
.visible .entry q3_k_gemv_warp_reduce(
    .param .u64 y_ptr, .param .u64 w_ptr, .param .u64 x_ptr,
    .param .u32 k_dim, .param .u32 n_dim
) {
    .reg .u32 %r<26>; .reg .u64 %rd<16>; .reg .f32 %f<12>; .reg .b16 %h<2>; .reg .pred %p<6>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    ld.param.u32 %r2, [n_dim]; ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr]; ld.param.u64 %rd1, [w_ptr]; ld.param.u64 %rd2, [x_ptr];
    setp.ge.u32 %p0, %r1, %r2; @%p0 bra $L_q3_exit;
    mov.f32 %f0, 0f00000000;
    add.u32 %r4, %r3, 255; shr.u32 %r4, %r4, 8;
    mul.lo.u32 %r5, %r4, 110; mul.wide.u32 %rd3, %r1, %r5; add.u64 %rd3, %rd1, %rd3;
    // Lane L constants: is=L>>1, m=1<<(L>>2), shift=(L>>1)&6, idx_base=(L&3)<<3
    shr.u32 %r6, %r0, 1;
    shr.u32 %r7, %r0, 2; mov.u32 %r8, 1; shl.b32 %r8, %r8, %r7;
    and.b32 %r9, %r6, 6;
    and.b32 %r10, %r0, 3; shl.b32 %r10, %r10, 3;
    shr.u32 %r11, %r0, 4; shl.b32 %r11, %r11, 5; add.u32 %r11, %r11, %r10; add.u32 %r11, %r11, 32;
    shl.b32 %r12, %r0, 3;
    and.b32 %r13, %r6, 7; add.u32 %r13, %r13, 96;
    shr.u32 %r14, %r6, 3; shl.b32 %r14, %r14, 2;
    and.b32 %r15, %r6, 3; add.u32 %r15, %r15, 104;
    shr.u32 %r16, %r6, 2; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd4, %r10; cvt.u64.u32 %rd5, %r11;
    cvt.u64.u32 %rd6, %r13; cvt.u64.u32 %rd7, %r15;
    mov.u32 %r17, 0;
$L_q3_blk:
    setp.ge.u32 %p1, %r17, %r4; @%p1 bra $L_q3_blk_end;
    mul.wide.u32 %rd8, %r17, 110; add.u64 %rd8, %rd3, %rd8;
    ld.global.b16 %h0, [%rd8+108]; cvt.f32.f16 %f1, %h0;
    add.u64 %rd9, %rd8, %rd6; ld.global.u8 %r18, [%rd9];
    shr.u32 %r18, %r18, %r14; and.b32 %r18, %r18, 15;
    add.u64 %rd9, %rd8, %rd7; ld.global.u8 %r19, [%rd9];
    shr.u32 %r19, %r19, %r16; and.b32 %r19, %r19, 3; shl.b32 %r19, %r19, 4;
    or.b32 %r18, %r18, %r19; sub.u32 %r18, %r18, 32;
    cvt.rn.f32.s32 %f2, %r18; mul.rn.f32 %f3, %f1, %f2;
    add.u64 %rd10, %rd8, %rd4; add.u64 %rd11, %rd8, %rd5;
    shl.b32 %r20, %r17, 8; add.u32 %r20, %r20, %r12;
    mov.u32 %r21, 0;
$L_q3_j:
    setp.ge.u32 %p2, %r21, 8; @%p2 bra $L_q3_j_end;
    add.u32 %r22, %r20, %r21;
    setp.ge.u32 %p3, %r22, %r3; @%p3 bra $L_q3_j_end;
    cvt.u64.u32 %rd12, %r21;
    add.u64 %rd13, %rd11, %rd12; ld.global.u8 %r23, [%rd13];
    shr.u32 %r23, %r23, %r9; and.b32 %r23, %r23, 3;
    add.u64 %rd13, %rd10, %rd12; ld.global.u8 %r24, [%rd13];
    and.b32 %r24, %r24, %r8;
    setp.eq.u32 %p4, %r24, 0; @%p4 sub.u32 %r23, %r23, 4;
    cvt.rn.f32.s32 %f4, %r23; mul.rn.f32 %f4, %f3, %f4;
    mul.wide.u32 %rd14, %r22, 4; add.u64 %rd14, %rd2, %rd14;
    ld.global.f32 %f5, [%rd14]; fma.rn.f32 %f0, %f4, %f5, %f0;
    add.u32 %r21, %r21, 1; bra $L_q3_j;
$L_q3_j_end:
    add.u32 %r17, %r17, 1; bra $L_q3_blk;
$L_q3_blk_end:
    shfl.sync.down.b32 %f6, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f6;
    shfl.sync.down.b32 %f7, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.down.b32 %f8, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f8;
    shfl.sync.down.b32 %f9, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.down.b32 %f10, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f10;
    setp.ne.u32 %p5, %r0, 0; @%p5 bra $L_q3_exit;
    mul.wide.u32 %rd15, %r1, 4; add.u64 %rd15, %rd0, %rd15; st.global.f32 [%rd15], %f0;
$L_q3_exit:
    ret;
}
",
    )
}

/// #3931: IQ2_XXS (GGML type 16) GEMV, row-major.
///
/// 256 elements in 66 bytes: an f16 `d`, then eight 8-byte sub-blocks. Each
/// sub-block is `aux0` (four 8-bit codebook indices) and `aux1` (four 7-bit
/// sign codes in bits 0..27, a 4-bit scale in bits 28..31). Index `l` of
/// sub-block `ib` selects one `IQ2XXS_GRID` entry of eight magnitudes and one
/// `KSIGNS_IQ2XS` byte of eight signs, scaled by `d * (0.5 + s) * 0.25`.
///
/// That maps onto IQ3_S's thread shape exactly: thread `tid` is `(ib = tid>>2,
/// l = tid&3)`, the entry's LOW word feeds columns `j` with sign bit `j`, its
/// HIGH word feeds `j+4` with bit `j+4`. Only the fetches differ.
///
/// The oracle is `quantize::iq2_xxs::dequantize_iq2_xxs_block`, itself checked
/// against llama.cpp @ df03399 and gguf-py. A disagreement is this kernel's bug.
///
/// TWO THINGS NOT COPIED FROM THE PRECEDENT:
///   * the codebook and sign tables are EMITTED from the Rust constants here,
///     not transcribed by hand. IQ3_S's 512-entry table is hand-copied in a
///     different base, and only `ptx_codebook_tests_3931` notices if it drifts;
///     a generated table cannot drift.
///   * `aux1` starts at byte offset 2 mod 4 within the block, so it is read as
///     two `u16` loads. A `ld.global.u32` there is a misaligned access.
fn generate_iq2_xxs_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);
    let grid = crate::quantize::iq_grids::IQ2XXS_GRID
        .iter()
        .flat_map(|&v| [(v & 0xffff_ffff) as u32, (v >> 32) as u32])
        .map(|w| w.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let signs = crate::quantize::iq_grids::KSIGNS_IQ2XS
        .iter()
        .map(u8::to_string)
        .collect::<Vec<_>>()
        .join(", ");

    let mut ptx = String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// IQ2XXS_GRID: 256 u64 codebook entries as 512 u32 (lo, hi). GENERATED from
// quantize::iq_grids::IQ2XXS_GRID when this PTX is built, never hand-copied.
.global .align 4 .u32 iq2xxs_grid_g[512] = {",
    );
    ptx.push_str(&grid);
    ptx.push_str(
        r"};

// KSIGNS_IQ2XS: 128 sign bytes. GENERATED from quantize::iq_grids::KSIGNS_IQ2XS.
.global .align 1 .u8 iq2xs_ksigns_g[128] = {",
    );
    ptx.push_str(&signs);
    ptx.push_str(
        r"};

.visible .entry iq2_xxs_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<48>;
    .reg .u64 %rd<32>;
    .reg .f32 %f<24>;
    .reg .b16 %h<4>;
    .reg .pred %p<12>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_x2_exit;

    mov.f32 %f0, 0f00000000;

    // nb = ceil(k_dim / 256)
    add.u32 %r4, %r3, 255;
    shr.u32 %r4, %r4, 8;

    // row_base = w_ptr + ctaid * nb * 66
    mul.lo.u32 %r5, %r4, 66;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // ib = tid >> 2   (0..8),  l = tid & 3   (0..4)
    shr.u32 %r6, %r0, 2;
    and.b32 %r7, %r0, 3;

    mov.u64 %rd10, iq2xxs_grid_g;
    mov.u64 %rd15, iq2xs_ksigns_g;

    // this thread's sub-block offset in the block: 2 + 8*ib
    shl.b32 %r9, %r6, 3;
    add.u32 %r9, %r9, 2;
    // this thread's sign-code shift: 7*l
    mul.lo.u32 %r10, %r7, 7;

    mov.u32 %r8, 0;                      // blk

$L_x2_blk:
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra $L_x2_blk_end;

    mul.wide.u32 %rd4, %r8, 66;
    add.u64 %rd4, %rd3, %rd4;            // block base

    // d (f16 at +0)
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    // sub-block base = block + 2 + 8*ib
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd5, %rd4, %rd5;

    // codebook index = byte l of aux0
    cvt.u64.u32 %rd6, %r7;
    add.u64 %rd6, %rd5, %rd6;
    ld.global.u8 %r11, [%rd6];

    // aux1 = u16[+4] | u16[+6] << 16   (2-byte aligned only)
    ld.global.u16 %r12, [%rd5+4];
    ld.global.u16 %r13, [%rd5+6];
    shl.b32 %r13, %r13, 16;
    or.b32 %r12, %r12, %r13;

    // db = d * (0.5 + (aux1 >> 28)) * 0.25
    shr.u32 %r14, %r12, 28;
    cvt.rn.f32.u32 %f2, %r14;
    add.f32 %f2, %f2, 0f3F000000;        // +0.5
    mul.f32 %f2, %f2, 0f3E800000;        // *0.25 (exact: a power of two)
    mul.f32 %f3, %f1, %f2;               // db

    // sign byte = ksigns[(aux1 >> 7l) & 127]
    shr.u32 %r15, %r12, %r10;
    and.b32 %r15, %r15, 127;
    cvt.u64.u32 %rd7, %r15;
    add.u64 %rd7, %rd15, %rd7;
    ld.global.u8 %r25, [%rd7];

    // grid entry: lo word = magnitudes 0..3, hi word = magnitudes 4..7
    mul.wide.u32 %rd8, %r11, 8;
    add.u64 %rd8, %rd10, %rd8;
    ld.global.u32 %r22, [%rd8];
    ld.global.u32 %r23, [%rd8+4];

    // col0 = blk*256 + 32*ib + 8*l
    shl.b32 %r26, %r8, 8;
    shl.b32 %r27, %r6, 5;
    add.u32 %r26, %r26, %r27;
    shl.b32 %r28, %r7, 3;
    add.u32 %r26, %r26, %r28;

    mov.u32 %r29, 0;                     // j = 0..4

$L_x2_j:
    setp.ge.u32 %p2, %r29, 4;
    @%p2 bra $L_x2_j_end;

    shl.b32 %r30, %r29, 3;               // 8*j
    shr.u32 %r31, %r22, %r30;
    and.b32 %r31, %r31, 255;             // m1 = magnitude j
    shr.u32 %r32, %r23, %r30;
    and.b32 %r32, %r32, 255;             // m2 = magnitude j+4

    // s1 = bit j of the sign byte, s2 = bit j+4
    shr.u32 %r33, %r25, %r29;
    and.b32 %r33, %r33, 1;
    add.u32 %r34, %r29, 4;
    shr.u32 %r35, %r25, %r34;
    and.b32 %r35, %r35, 1;

    cvt.rn.f32.u32 %f4, %r31;
    mul.f32 %f4, %f4, %f3;
    setp.ne.u32 %p3, %r33, 0;
    @%p3 neg.f32 %f4, %f4;

    cvt.rn.f32.u32 %f5, %r32;
    mul.f32 %f5, %f5, %f3;
    setp.ne.u32 %p4, %r35, 0;
    @%p4 neg.f32 %f5, %f5;

    // x[col0 + j]
    add.u32 %r36, %r26, %r29;
    setp.ge.u32 %p5, %r36, %r3;
    @%p5 bra $L_x2_skip1;
    mul.wide.u32 %rd12, %r36, 4;
    add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f6, [%rd12];
    fma.rn.f32 %f0, %f4, %f6, %f0;
$L_x2_skip1:

    // x[col0 + j + 4]
    add.u32 %r37, %r36, 4;
    setp.ge.u32 %p6, %r37, %r3;
    @%p6 bra $L_x2_skip2;
    mul.wide.u32 %rd13, %r37, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.f32 %f7, [%rd13];
    fma.rn.f32 %f0, %f5, %f7, %f0;
$L_x2_skip2:

    add.u32 %r29, %r29, 1;
    bra $L_x2_j;

$L_x2_j_end:
    add.u32 %r8, %r8, 1;
    bra $L_x2_blk;

$L_x2_blk_end:
    shfl.sync.down.b32 %f10, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f10;
    shfl.sync.down.b32 %f11, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.down.b32 %f12, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f12;
    shfl.sync.down.b32 %f13, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;

    setp.ne.u32 %p7, %r0, 0;
    @%p7 bra $L_x2_exit;

    mul.wide.u32 %rd14, %r1, 4;
    add.u64 %rd14, %rd0, %rd14;
    st.global.f32 [%rd14], %f0;

$L_x2_exit:
    ret;
}
",
    );
    ptx
}

/// #3953: IQ2_S (GGML type 22) GEMV, row-major.
///
/// 2.5625 bits/weight: 10-bit indices into the 1024-entry `IQ2S_GRID` (8 bits in
/// `qs`, 2 in `qh`), one explicit sign byte per 8 outputs, and 4-bit scales, two
/// per sub-block. 82 bytes per 256-element super-block: `d` f16 at +0, `qs[32]`
/// at +2, `signs[32]` at +34, `qh[8]` at +66, `scales[8]` at +74.
///
/// THREAD MAPPING, identical to IQ3_S (#3884): 8 sub-blocks x 4 groups is exactly
/// 32, so `ib = tid >> 2` and `l = tid & 3` gives one lane per (sub-block, group),
/// each owning the 8 outputs at `32*ib + 8*l`. Unlike IQ2_XXS, every field a lane
/// needs is a SINGLE BYTE at a fixed offset, so there is no unaligned u32 to
/// assemble from a 66-byte stride.
///
/// Per lane, following `quantize::iq2_s::dequantize_iq2_s_block` exactly:
///   idx = qs[4ib+l] | ((qh[ib] >> 2l) & 3) << 8         (0..1023)
///   nib = scales[ib] low nibble for l < 2, high for l >= 2  (the reference's
///         `db[l / 2]`, so the selector is `l >> 1` -- NOT `l & 1`)
///   db  = (d * (0.5 + nib)) * 0.25                       (the reference's order)
///   out[8l + j] = db * byte_j(IQ2S_GRID[idx]) * (bit j of signs[4ib+l] ? -1 : 1)
/// `KMASK_IQ2XS` is `[1,2,4,...,128]`, so `& KMASK[j]` is bit `j` (pinned by a test).
///
/// THE GRID IS GENERATED, NOT COPIED. IQ3_S's PTX carries 512 hand-copied numbers
/// in a different base than the Rust table, and nothing compared them until a
/// later test did. Here the 2048 u32 words are emitted FROM `IQ2S_GRID` at
/// generation time, so the PTX table cannot disagree with the CPU oracle's table.
/// Each u64 entry is laid out little-endian as (lo, hi): bytes 0..3 serve outputs
/// j = 0..3, bytes 4..7 serve j = 4..7 -- which is exactly IQ3_S's (g1, g2) pair,
/// so the proven 4-iteration inner loop is reused unchanged.
///
/// ASCII ONLY. ptxas rejects a non-ASCII byte anywhere in the module, comments
/// included (#3477); every comment in the emitted text below is plain ASCII.
///
/// LAYOUT-001: row-major. Row `ctaid` starts at `w_ptr + ctaid * ceil(k/256) * 82`.
fn generate_iq2_s_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);
    let table = iq2s_grid_ptx_words();

    let mut ptx = String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// IQ2S_GRID: generated from quantize::iq_grids::IQ2S_GRID, 1024 u64 entries as
// 2048 little-endian u32 words (lo, hi).
.global .align 8 .u32 iq2s_grid_g[2048] = {",
    );
    ptx.push_str(&table);
    ptx.push_str(
        r"
};

.visible .entry iq2_s_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<48>;
    .reg .u64 %rd<32>;
    .reg .f32 %f<24>;
    .reg .b16 %h<4>;
    .reg .pred %p<12>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_2s_exit;

    mov.f32 %f0, 0f00000000;

    // nb = ceil(k_dim / 256)
    add.u32 %r4, %r3, 255;
    shr.u32 %r4, %r4, 8;

    // row_base = w_ptr + ctaid * nb * 82
    mul.lo.u32 %r5, %r4, 82;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // ib = tid >> 2   (0..8),  l = tid & 3   (0..4)
    shr.u32 %r6, %r0, 2;
    and.b32 %r7, %r0, 3;

    mov.u64 %rd10, iq2s_grid_g;

    mov.u32 %r8, 0;                      // blk

$L_2s_blk:
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra $L_2s_blk_end;

    mul.wide.u32 %rd4, %r8, 82;
    add.u64 %rd4, %rd3, %rd4;

    // d (f16 at +0)
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    // sc = scales[ib]   (scales at +74)
    cvt.u64.u32 %rd5, %r6;
    add.u64 %rd5, %rd4, %rd5;
    add.u64 %rd5, %rd5, 74;
    ld.global.u8 %r10, [%rd5];

    // nibble: l >> 1 selects it -- low for l = 0,1, high for l = 2,3
    shr.u32 %r11, %r7, 1;
    shl.b32 %r12, %r11, 2;               // 0 or 4
    shr.u32 %r13, %r10, %r12;
    and.b32 %r13, %r13, 15;

    // db = (d * (0.5 + nib)) * 0.25, in the reference's order
    cvt.rn.f32.u32 %f2, %r13;
    add.f32 %f2, %f2, 0f3F000000;        // + 0.5
    mul.f32 %f3, %f1, %f2;               // d * (0.5 + nib)
    mul.f32 %f3, %f3, 0f3E800000;        // * 0.25  -> db

    // qh_byte = qh[ib]   (qh at +66)
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd6, %rd4, %rd6;
    add.u64 %rd6, %rd6, 66;
    ld.global.u8 %r14, [%rd6];

    // lane = 4*ib + l
    shl.b32 %r15, %r6, 2;
    add.u32 %r15, %r15, %r7;
    cvt.u64.u32 %rd7, %r15;

    // idx low 8 bits = qs[4ib + l]   (qs at +2)
    add.u64 %rd8, %rd4, %rd7;
    add.u64 %rd8, %rd8, 2;
    ld.global.u8 %r17, [%rd8];

    // idx high 2 bits = (qh_byte >> 2l) & 3, placed at bit 8
    shl.b32 %r16, %r7, 1;                // 2l
    shr.u32 %r19, %r14, %r16;
    and.b32 %r19, %r19, 3;
    shl.b32 %r19, %r19, 8;
    or.b32 %r17, %r17, %r19;             // idx, 0..1023

    // grid entry = 8 bytes: lo word bytes 0..3, hi word bytes 4..7
    mul.wide.u32 %rd9, %r17, 8;
    add.u64 %rd9, %rd10, %rd9;
    ld.global.u32 %r22, [%rd9];          // g_lo
    ld.global.u32 %r23, [%rd9+4];        // g_hi

    // sign_byte = signs[4ib + l]   (signs at +34)
    add.u64 %rd11, %rd4, %rd7;
    add.u64 %rd11, %rd11, 34;
    ld.global.u8 %r25, [%rd11];

    // col0 = blk*256 + 32*ib + 8*l
    shl.b32 %r26, %r8, 8;
    shl.b32 %r27, %r6, 5;
    add.u32 %r26, %r26, %r27;
    shl.b32 %r28, %r7, 3;
    add.u32 %r26, %r26, %r28;

    mov.u32 %r29, 0;                     // j = 0..4

$L_2s_j:
    setp.ge.u32 %p2, %r29, 4;
    @%p2 bra $L_2s_j_end;

    shl.b32 %r30, %r29, 3;               // 8*j
    shr.u32 %r31, %r22, %r30;
    and.b32 %r31, %r31, 255;             // m_lo = byte j
    shr.u32 %r32, %r23, %r30;
    and.b32 %r32, %r32, 255;             // m_hi = byte j+4

    // sign bits: j for the lo byte, j+4 for the hi byte
    shr.u32 %r33, %r25, %r29;
    and.b32 %r33, %r33, 1;
    add.u32 %r34, %r29, 4;
    shr.u32 %r35, %r25, %r34;
    and.b32 %r35, %r35, 1;

    cvt.rn.f32.u32 %f4, %r31;
    mul.f32 %f4, %f3, %f4;               // db * m_lo
    setp.ne.u32 %p3, %r33, 0;
    @%p3 neg.f32 %f4, %f4;

    cvt.rn.f32.u32 %f5, %r32;
    mul.f32 %f5, %f3, %f5;               // db * m_hi
    setp.ne.u32 %p4, %r35, 0;
    @%p4 neg.f32 %f5, %f5;

    // x[col0 + j]
    add.u32 %r36, %r26, %r29;
    setp.ge.u32 %p5, %r36, %r3;
    @%p5 bra $L_2s_skip1;
    mul.wide.u32 %rd12, %r36, 4;
    add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f6, [%rd12];
    fma.rn.f32 %f0, %f4, %f6, %f0;
$L_2s_skip1:

    // x[col0 + j + 4]
    add.u32 %r37, %r36, 4;
    setp.ge.u32 %p6, %r37, %r3;
    @%p6 bra $L_2s_skip2;
    mul.wide.u32 %rd13, %r37, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.f32 %f7, [%rd13];
    fma.rn.f32 %f0, %f5, %f7, %f0;
$L_2s_skip2:

    add.u32 %r29, %r29, 1;
    bra $L_2s_j;

$L_2s_j_end:
    add.u32 %r8, %r8, 1;
    bra $L_2s_blk;

$L_2s_blk_end:
    shfl.sync.down.b32 %f10, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f10;
    shfl.sync.down.b32 %f11, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.down.b32 %f12, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f12;
    shfl.sync.down.b32 %f13, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;

    setp.ne.u32 %p7, %r0, 0;
    @%p7 bra $L_2s_exit;

    mul.wide.u32 %rd14, %r1, 4;
    add.u64 %rd14, %rd0, %rd14;
    st.global.f32 [%rd14], %f0;

$L_2s_exit:
    ret;
}
",
    );
    ptx
}

/// `IQ2S_GRID` as the body of a PTX `.u32` array: 1024 u64 entries as 2048
/// little-endian words (lo, hi), four entries per line. Shared by the IQ2_S GEMV
/// and the IQ2_S dequant, so both read the table the CPU oracle reads.
fn iq2s_grid_ptx_words() -> String {
    let grid = &crate::quantize::iq_grids::IQ2S_GRID;
    let mut table = String::with_capacity(grid.len() * 24);
    for (i, e) in grid.iter().enumerate() {
        if i % 4 == 0 {
            table.push_str("\n    ");
        }
        table.push_str(&format!("{}, {}", *e as u32, (*e >> 32) as u32));
        if i + 1 != grid.len() {
            table.push_str(", ");
        }
    }
    table
}

/// Threads per block (4 warps) for `iq3_xxs_gemv_warp_reduce`.
pub const IQ3_XXS_GEMV_BLOCK_THREADS: u32 = 128;

/// Validate pointer non-null and alignment for `iq3_xxs_gemv_warp_reduce`
/// (`w_ptr` non-null & 2B for `ld.global.u16`, `x_ptr` non-null & 16B for `ld.global.v4.f32`).
pub fn validate_iq3_xxs_gemv_alignment(weight_ptr: u64, input_ptr: u64) -> Result<(), String> {
    if weight_ptr == 0 || !weight_ptr.is_multiple_of(2) {
        return Err(format!(
            "iq3_xxs_gemv_into: w_ptr 0x{weight_ptr:x} null or not 2B aligned"
        ));
    }
    if input_ptr == 0 || !input_ptr.is_multiple_of(16) {
        return Err(format!(
            "iq3_xxs_gemv_into: x_ptr 0x{input_ptr:x} null or not 16B aligned"
        ));
    }
    Ok(())
}

/// #3963: IQ3_XXS (GGML type 18) GEMV, row-major.
///
/// 256 elements in 98 bytes: an f16 `d`, 64 one-byte grid indices, then eight
/// u32 words (one per 32-element sub-block) of four 7-bit sign codes and a 4-bit
/// scale. Each index selects one `IQ3XXS_GRID` entry of FOUR magnitudes; a
/// sub-block's 32 values are four (index pair, sign code) groups of eight.
///
/// It is IQ3_S's thread shape without the 9th grid bit: lane `tid` is `(ib =
/// tid>>2, l = tid&3)`, entry `qs[8ib+2l]` feeds columns `j` with sign bit `j`,
/// entry `qs[8ib+2l+1]` feeds `j+4` with bit `j+4`. What differs: a 98-byte
/// stride, `db = d * (0.5 + s) * 0.5`, and signs from `KSIGNS_IQ2XS` rather than
/// raw sign bytes.
///
/// The oracle is `quantize::iq3_xxs::dequantize_iq3_xxs_block`, proven BIT-EXACT
/// against llama.cpp's gguf-py on all 24 IQ3_XXS tensors of
/// Qwen3.5-0.8B-UD-IQ2_XXS (40,894,464 elements) by
/// `quantize::iq_gguf_py_parity_tests`. A disagreement is this kernel's bug.
///
/// As with IQ2_XXS: the codebook and sign tables are EMITTED from the Rust
/// constants, and the scale/sign word at block offset 66 + 4*ib (2 mod 4) is
/// read as two u16 loads, never a misaligned u32.
///
/// 4-warp coalesced IQ3_XXS GEMV: shared `s_grid[256]` + `s_ksigns[128]` LUTs,
/// `ld.global.u16` `qs`, `ld.global.v4.f32` `x` loads, factored `db`, and 4-warp reduction.
/// ALIGNMENT: requires 2-byte aligned `w_ptr` (`98 % 2 == 0`) and 16-byte aligned `x_ptr`.
fn generate_iq3_xxs_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);
    let grid = crate::quantize::iq_grids::IQ3XXS_GRID
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let signs = crate::quantize::iq_grids::KSIGNS_IQ2XS
        .iter()
        .map(u8::to_string)
        .collect::<Vec<_>>()
        .join(", ");

    let mut ptx = String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// IQ3XXS_GRID: 256 packed 4-magnitude entries (GENERATED from quantize::iq_grids::IQ3XXS_GRID).
.global .align 4 .u32 iq3xxs_grid_g[256] = {",
    );
    ptx.push_str(&grid);
    ptx.push_str(
        "};\n// KSIGNS_IQ2XS: 128 sign bytes (GENERATED from quantize::iq_grids::KSIGNS_IQ2XS).\n\
         .global .align 1 .u8 iq3xxs_ksigns_g[128] = {",
    );
    ptx.push_str(&signs);
    ptx.push_str(
        r"};

.visible .entry iq3_xxs_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .shared .align 4 .u32 s_grid[256];
    .shared .align 4 .u8 s_ksigns[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .u32 %r<34>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<20>;
    .reg .b16 %h<2>;
    .reg .pred %p<12>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_x3_exit;

    mov.u64 %rd10, s_grid;
    mov.u64 %rd15, s_ksigns;
    mov.u64 %rd11, iq3xxs_grid_g;
    mul.wide.u32 %rd12, %r0, 4;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd13, %rd10, %rd12;
    ld.global.u32 %r4, [%rd11];
    st.shared.u32 [%rd13], %r4;
    ld.global.u32 %r4, [%rd11+512];
    st.shared.u32 [%rd13+512], %r4;
    mov.u64 %rd11, iq3xxs_ksigns_g;
    cvt.u64.u32 %rd12, %r0;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd13, %rd15, %rd12;
    ld.global.u8 %r4, [%rd11];
    st.shared.u8 [%rd13], %r4;
    bar.sync 0;

    add.u32 %r4, %r3, 255;
    shr.u32 %r4, %r4, 8;
    shr.u32 %r28, %r3, 8;
    mul.lo.u32 %r5, %r4, 98;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    shr.u32 %r29, %r0, 5;
    and.b32 %r30, %r0, 31;
    shr.u32 %r6, %r30, 2;
    and.b32 %r7, %r30, 3;
    shl.b32 %r9, %r6, 2;
    add.u32 %r9, %r9, 66;
    shl.b32 %r16, %r6, 3;
    shl.b32 %r19, %r7, 1;
    add.u32 %r16, %r16, %r19;
    add.u32 %r16, %r16, 2;
    mul.lo.u32 %r10, %r7, 7;
    shl.b32 %r27, %r6, 5;
    shl.b32 %r31, %r7, 3;
    add.u32 %r27, %r27, %r31;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r8, %r29;

$L_x3_blk:
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra $L_x3_blk_end;

    mul.wide.u32 %rd4, %r8, 98;
    add.u64 %rd4, %rd3, %rd4;
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.u16 %r12, [%rd5];
    ld.global.u16 %r13, [%rd5+2];
    shl.b32 %r13, %r13, 16;
    or.b32 %r12, %r12, %r13;

    shr.u32 %r14, %r12, 28;
    cvt.rn.f32.u32 %f2, %r14;
    add.f32 %f2, %f2, 0f3F000000;
    mul.f32 %f2, %f2, 0f3F000000;
    mul.f32 %f3, %f1, %f2;

    shr.u32 %r15, %r12, %r10;
    and.b32 %r15, %r15, 127;
    cvt.u64.u32 %rd7, %r15;
    add.u64 %rd7, %rd15, %rd7;
    ld.shared.u8 %r25, [%rd7];

    cvt.u64.u32 %rd6, %r16;
    add.u64 %rd6, %rd4, %rd6;
    ld.global.u16 %r17, [%rd6];
    shr.u32 %r18, %r17, 8;
    and.b32 %r17, %r17, 255;

    mul.wide.u32 %rd8, %r17, 4;
    add.u64 %rd8, %rd10, %rd8;
    ld.shared.u32 %r22, [%rd8];
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd9, %rd10, %rd9;
    ld.shared.u32 %r23, [%rd9];

    shl.b32 %r26, %r8, 8;
    add.u32 %r26, %r26, %r27;
    setp.lt.u32 %p2, %r8, %r28;
    @!%p2 bra $L_x3_tail_x;
    mul.wide.u32 %rd12, %r26, 4;
    add.u64 %rd12, %rd2, %rd12;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd12];
    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd12+16];
    bra $L_x3_dot;

$L_x3_tail_x:
",
    );
    for off in 0..8u32 {
        let f = 4 + off;
        ptx.push_str(&format!(
            concat!(
                "    mov.f32 %f{f}, 0f00000000;\n",
                "    add.u32 %r32, %r26, {off};\n",
                "    setp.lt.u32 %p3, %r32, %r3;\n",
                "    @!%p3 bra $L_x3_tx_{off};\n",
                "    mul.wide.u32 %rd12, %r32, 4;\n",
                "    add.u64 %rd12, %rd2, %rd12;\n",
                "    ld.global.f32 %f{f}, [%rd12];\n",
                "$L_x3_tx_{off}:\n",
            ),
            f = f,
            off = off,
        ));
    }
    ptx.push_str("$L_x3_dot:\n    mov.f32 %f2, 0f00000000;\n");
    for j in 0..4u32 {
        let (sh, fl, fh, sj2) = (j * 8, 4 + j, 8 + j, j + 4);
        ptx.push_str(&format!(
            concat!(
                "    shr.u32 %r32, %r22, {sh};\n",
                "    and.b32 %r32, %r32, 255;\n",
                "    cvt.rn.f32.u32 %f12, %r32;\n",
                "    shr.u32 %r33, %r25, {j};\n",
                "    and.b32 %r33, %r33, 1;\n",
                "    setp.ne.u32 %p4, %r33, 0;\n",
                "    @%p4 neg.f32 %f12, %f12;\n",
                "    fma.rn.f32 %f2, %f12, %f{fl}, %f2;\n",
                "    shr.u32 %r32, %r23, {sh};\n",
                "    and.b32 %r32, %r32, 255;\n",
                "    cvt.rn.f32.u32 %f13, %r32;\n",
                "    shr.u32 %r33, %r25, {sj2};\n",
                "    and.b32 %r33, %r33, 1;\n",
                "    setp.ne.u32 %p5, %r33, 0;\n",
                "    @%p5 neg.f32 %f13, %f13;\n",
                "    fma.rn.f32 %f2, %f13, %f{fh}, %f2;\n",
            ),
            sh = sh,
            j = j,
            fl = fl,
            fh = fh,
            sj2 = sj2,
        ));
    }
    ptx.push_str(
        r"    fma.rn.f32 %f0, %f3, %f2, %f0;
    add.u32 %r8, %r8, 4;
    bra $L_x3_blk;

$L_x3_blk_end:
    shfl.sync.down.b32 %f14, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;
    shfl.sync.down.b32 %f14, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;
    shfl.sync.down.b32 %f14, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;
    shfl.sync.down.b32 %f14, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;
    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;

    setp.eq.u32 %p6, %r30, 0;
    @!%p6 bra $L_x3_wr_done;
    mov.u64 %rd11, s_warp;
    mul.wide.u32 %rd12, %r29, 4;
    add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;
$L_x3_wr_done:
    bar.sync 0;

    setp.ne.u32 %p7, %r0, 0;
    @%p7 bra $L_x3_exit;
    mov.u64 %rd11, s_warp;
    ld.shared.f32 %f14, [%rd11];
    ld.shared.f32 %f15, [%rd11+4];
    ld.shared.f32 %f16, [%rd11+8];
    ld.shared.f32 %f17, [%rd11+12];
    add.f32 %f14, %f14, %f15;
    add.f32 %f16, %f16, %f17;
    add.f32 %f0, %f14, %f16;

    mul.wide.u32 %rd14, %r1, 4;
    add.u64 %rd14, %rd0, %rd14;
    st.global.f32 [%rd14], %f0;

$L_x3_exit:
    ret;
}
",
    );
    ptx
}

/// #3869: IQ4_NL (GGML type 20) GEMV, row-major.
///
/// The odd one out: IQ4_NL is a **32-element** block in 18 bytes
/// (`ggml-common.h`: `#define QK4_NL 32`, and `sizeof(block_iq4_nl) ==
/// sizeof(ggml_half) + QK4_NL/2` = 18), while every other IQ type here is a
/// 256-element super-block. There are no sub-block scales: one f16 `d` covers
/// the whole block.
///
/// It shares IQ4_XS's codebook exactly. IQ4_XS is this layout with a 6-bit
/// per-sub-block scale layered on (`dl = d * (ls - 32)`), so the nibble decode
/// below is what `iq4_xs_gemv_warp_reduce` does inside one of its eight
/// sub-blocks, with `dl` replaced by `d`.
///
/// Thread mapping: 32 threads, 32 elements per block, one element each. Element
/// `tid` takes byte `tid & 15`, low nibble when `tid < 16` and high nibble when
/// `tid >= 16`, which is the reference's `y[j]` / `y[j + QK4_NL/2]` split and
/// NOT adjacent nibbles. Reading them adjacently transposes each block's halves
/// and still produces plausible numbers.
///
/// LAYOUT-001: row-major. Row `ctaid` of an `[n, k]` weight starts at
/// `w_ptr + ctaid * ceil(k/32) * 18` and runs contiguously. No transpose and no
/// `*_colmajor` path.
///
/// NOTE FOR THE DISPATCH: `block_iq4_nl` is the identical C struct to
/// `block_q4_0`, so a tensor's SIZE can never tell them apart. The quant type
/// must come from the declared ggml type id, never from `from_size`.
fn generate_iq4_nl_gemv_ptx(k: u32, n: u32) -> String {
    let _ = (k, n);

    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// The 16 non-linear IQ4_NL levels: quantize::iq_grids::KVALUES_IQ4NL.
.global .align 4 .s32 kvalues_iq4nl_b[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

.visible .entry iq4_nl_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<40>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<20>;
    .reg .b16 %h<4>;
    .reg .pred %p<10>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_nl_exit;

    mov.f32 %f0, 0f00000000;

    // nb = ceil(k_dim / 32)
    add.u32 %r4, %r3, 31;
    shr.u32 %r4, %r4, 5;

    // row_base = w_ptr + ctaid * nb * 18
    mul.lo.u32 %r5, %r4, 18;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // per-thread: jlow = tid & 15 (byte index), jhalf = tid >> 4 (nibble select)
    and.b32 %r7, %r0, 15;
    shr.u32 %r6, %r0, 4;

    // nibble shift = jhalf * 4
    shl.b32 %r19, %r6, 2;

    // codebook base
    mov.u64 %rd10, kvalues_iq4nl_b;

    mov.u32 %r8, 0;

$L_nl_blk:
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra $L_nl_blk_end;

    // blk_addr = row_base + blk * 18
    mul.wide.u32 %rd4, %r8, 18;
    add.u64 %rd4, %rd3, %rd4;

    // d (f16 at +0)
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    // byte = qs[jlow], qs starts at +2
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd7, %rd4, %rd7;
    add.u64 %rd7, %rd7, 2;
    ld.global.u8 %r18, [%rd7];

    // nib = jhalf ? (byte >> 4) : (byte & 0xf)
    shr.u32 %r20, %r18, %r19;
    and.b32 %r20, %r20, 15;

    // w = d * kvalues_iq4nl[nib]
    mul.wide.u32 %rd8, %r20, 4;
    add.u64 %rd8, %rd10, %rd8;
    ld.global.s32 %r21, [%rd8];
    cvt.rn.f32.s32 %f4, %r21;
    mul.f32 %f5, %f1, %f4;

    // x_idx = blk*32 + tid
    shl.b32 %r22, %r8, 5;
    add.u32 %r22, %r22, %r0;

    setp.ge.u32 %p3, %r22, %r3;
    @%p3 bra $L_nl_skip;

    mul.wide.u32 %rd9, %r22, 4;
    add.u64 %rd9, %rd2, %rd9;
    ld.global.f32 %f6, [%rd9];
    fma.rn.f32 %f0, %f5, %f6, %f0;

$L_nl_skip:
    add.u32 %r8, %r8, 1;
    bra $L_nl_blk;

$L_nl_blk_end:
    shfl.sync.down.b32 %f10, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f10;
    shfl.sync.down.b32 %f11, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.down.b32 %f12, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f12;
    shfl.sync.down.b32 %f13, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.down.b32 %f14, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f14;

    setp.ne.u32 %p4, %r0, 0;
    @%p4 bra $L_nl_exit;

    mul.wide.u32 %rd11, %r1, 4;
    add.u64 %rd11, %rd0, %rd11;
    st.global.f32 [%rd11], %f0;

$L_nl_exit:
    ret;
}
",
    )
}

/// #3477 / "no model left behind": F16 (GGML type 1) GEMV, row-major.
///
/// `Qwen3.5-4B-UD-Q4_K_XL` stores `ssm_alpha` and `ssm_beta` as F16 while the
/// rest of the model is Q4_K/Q5_K/IQ4_XS. Before this kernel existed,
/// `WeightQuantType::from_ggml_type(1)` returned `None`, so the hybrid refused
/// the whole model to CPU — `hybrid_gpu_unsupported_quant_tensor` names
/// `blk.0.ssm_alpha` first.
///
/// LAYOUT-001: GGUF/APR are ROW-MAJOR here. Row `ctaid` of an `[n, k]` weight
/// starts at `w_ptr + ctaid * k * 2` bytes and runs contiguously, exactly as
/// the block-quantized kernels beside this one index their rows. There is no
/// transpose and no `*_colmajor` path — those are forbidden for GGUF data.
///
/// One warp per output row, each thread striding the row by 32, `cvt.f32.f16`
/// on the load, then the same `shfl.sync.down` reduction every GEMV in this
/// file uses. F16 is unquantized, so there are no blocks, no scales and no
/// codebook: this is the F32 kernel with a converting load and a 2-byte stride.
fn generate_f16_gemv_ptx(k: u32, n: u32) -> String {
    // k and n size the grid in the caller; the PTX reads them as parameters so
    // one module serves every shape (the cache key still carries them).
    let _ = (k, n);

    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// F16 GEMV, row-major: y[row] = sum_i f16_to_f32(w[row*k + i]) * x[i]
.visible .entry f16_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<20>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h<4>;
    .reg .pred %p<8>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    // Rows beyond n_dim do no work (grid is padded to whole warps).
    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_exit;

    mov.f32 %f0, 0f00000000;

    // rd3 = row_base = w_ptr + ctaid * k_dim * 2   (2 bytes per f16)
    shl.b32 %r4, %r3, 1;
    mul.wide.u32 %rd3, %r1, %r4;
    add.u64 %rd3, %rd1, %rd3;

    // i = tid, stride 32
    mov.u32 %r5, %r0;

$L_loop:
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra $L_loop_end;

    // w = f16_to_f32(row_base[i])
    mul.wide.u32 %rd4, %r5, 2;
    add.u64 %rd4, %rd3, %rd4;
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    // x = x_ptr[i]
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.f32 %f2, [%rd5];

    fma.rn.f32 %f0, %f1, %f2, %f0;

    add.u32 %r5, %r5, 32;
    bra $L_loop;

$L_loop_end:
    // Warp reduction: identical idiom to the block-quantized GEMVs here.
    shfl.sync.down.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.down.b32 %f5, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f5;
    shfl.sync.down.b32 %f6, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f6;
    shfl.sync.down.b32 %f7, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f7;
    shfl.sync.down.b32 %f8, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f8;

    setp.ne.u32 %p2, %r0, 0;
    @%p2 bra $L_exit;

    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd6, %rd0, %rd6;
    st.global.f32 [%rd6], %f0;

$L_exit:
    ret;
}
",
    )
}

/// #3908: BF16 GEMV PTX. Byte-for-byte the F16 kernel above except the decode.
///
/// A bfloat16 IS the top 16 bits of an f32, so widening is `bits << 16`
/// reinterpreted as f32 -- EXACT, with no rounding, no table and no scale. That
/// is why this kernel is held to BIT-EXACT agreement with the CPU decoder
/// (`float16_row_dot(Bf16, ..)`) rather than to a tolerance: no step in it can
/// legitimately differ by an ulp.
///
/// The indexing is inherited unchanged from `generate_f16_gemv_ptx`, which is
/// the LAYOUT-001 argument rather than an assumption: both formats are 2 bytes
/// per element and row-major, and `row_base = w_ptr + row * k * 2` is already
/// what the CPU reference computes (`float16_matmul`: `start = row * in_dim * 2`).
///
/// The PTX is pure ASCII on purpose, comments included: ptxas rejects a
/// non-ASCII byte anywhere in the module and a name-check guard will not see it.
fn generate_bf16_gemv_ptx(k: u32, n: u32) -> String {
    // k and n size the grid in the caller; the PTX reads them as parameters so
    // one module serves every shape (the cache key still carries them).
    let _ = (k, n);

    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// BF16 GEMV, row-major: y[row] = sum_i bf16_to_f32(w[row*k + i]) * x[i]
// bf16_to_f32(bits) == f32::from_bits(bits << 16), exact.
.visible .entry bf16_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<20>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .pred %p<8>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    // Rows beyond n_dim do no work (grid is padded to whole warps).
    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_exit;

    mov.f32 %f0, 0f00000000;

    // rd3 = row_base = w_ptr + ctaid * k_dim * 2   (2 bytes per bf16)
    shl.b32 %r4, %r3, 1;
    mul.wide.u32 %rd3, %r1, %r4;
    add.u64 %rd3, %rd1, %rd3;

    // i = tid, stride 32
    mov.u32 %r5, %r0;

$L_loop:
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra $L_loop_end;

    // w = bf16_to_f32(row_base[i]): zero-extending 16-bit load, shift into the
    // high half, reinterpret. mov.b32 between .u32 and .f32 is a bitcast.
    mul.wide.u32 %rd4, %r5, 2;
    add.u64 %rd4, %rd3, %rd4;
    ld.global.u16 %r6, [%rd4];
    shl.b32 %r7, %r6, 16;
    mov.b32 %f1, %r7;

    // x = x_ptr[i]
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.f32 %f2, [%rd5];

    fma.rn.f32 %f0, %f1, %f2, %f0;

    add.u32 %r5, %r5, 32;
    bra $L_loop;

$L_loop_end:
    // Warp reduction: identical idiom to the block-quantized GEMVs here.
    shfl.sync.down.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.down.b32 %f5, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f5;
    shfl.sync.down.b32 %f6, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f6;
    shfl.sync.down.b32 %f7, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f7;
    shfl.sync.down.b32 %f8, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f8;

    setp.ne.u32 %p2, %r0, 0;
    @%p2 bra $L_exit;

    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd6, %rd0, %rd6;
    st.global.f32 [%rd6], %f0;

$L_exit:
    ret;
}
",
    )
}

/// BUG-GGUF-002 FIX: Generate Q5_0 GEMV PTX with correct candle layout
///
/// The GGUF Q5_0 format uses "candle layout" where:
/// - 16 bytes contain 32 nibbles for 32 weights (low bits)
/// - 4 bytes contain 32 high bits (qh)
/// - Low nibbles (byte & 0x0F) + qh bits 0-15 map to positions 0-15
/// - High nibbles (byte >> 4) + qh bits 16-31 map to positions 16-31
///
/// The trueno Q5_0GemvKernel incorrectly uses interleaved layout where:
/// - Thread 0 → byte 0 low nibble + qh bit 0 (position 0)
/// - Thread 1 → byte 0 high nibble + qh bit 1 (position 1)
/// - Thread 2 → byte 1 low nibble + qh bit 2 (position 2)
/// - etc.
///
/// This function generates correct PTX for GGUF Q5_0 models.
fn generate_q5_0_candle_ptx(k: u32, n: u32) -> String {
    // k and n are used for grid size configuration in the caller, not embedded in PTX
    let _ = (k, n);

    // Q5_0 block: 2 bytes (d fp16) + 4 bytes (qh) + 16 bytes (qs) = 22 bytes
    // Note: num_blocks is computed dynamically in PTX from k_dim parameter
    String::from(
        r"
.version 7.5
.target sm_70
.address_size 64

// BUG-GGUF-002 FIX: Q5_0 GEMV with candle nibble layout
// Each warp (32 threads) computes one output element
// Thread 0-15: use low nibbles from bytes 0-15, qh bits 0-15
// Thread 16-31: use high nibbles from bytes 0-15, qh bits 16-31
.visible .entry q5_0_gemv_warp_reduce(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
)
{
    .reg .u32 %r<40>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<16>;
    .reg .b16 %h<4>;
    .reg .pred %p<8>;

    // r0=tid, r1=ctaid, r2=n_dim, r3=k_dim
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    ld.param.u32 %r2, [n_dim];
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [y_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];

    // Bounds check: if ctaid >= n_dim, exit
    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra $L_exit;

    // f0 = accumulator
    mov.f32 %f0, 0f00000000;

    // r4 = num_blocks = ceil(k_dim / 32)
    add.u32 %r4, %r3, 31;
    shr.u32 %r4, %r4, 5;

    // rd3 = row_base = w_ptr + ctaid * num_blocks * 22
    mul.lo.u32 %r5, %r4, 22;
    mul.wide.u32 %rd3, %r1, %r5;
    add.u64 %rd3, %rd1, %rd3;

    // r6 = blk_idx (loop counter)
    mov.u32 %r6, 0;

$L_blk_loop:
    setp.ge.u32 %p1, %r6, %r4;
    @%p1 bra $L_blk_loop_end;

    // rd4 = blk_addr = row_base + blk_idx * 22
    mul.wide.u32 %rd4, %r6, 22;
    add.u64 %rd4, %rd3, %rd4;

    // f1 = scale d (fp16 at offset 0) - use b16 register for f16 conversion
    ld.global.b16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;

    // Load qh (4 bytes at offset 2) using byte loads for unaligned access
    add.u64 %rd5, %rd4, 2;
    ld.global.u8 %r20, [%rd5];
    add.u64 %rd6, %rd4, 3;
    ld.global.u8 %r21, [%rd6];
    add.u64 %rd7, %rd4, 4;
    ld.global.u8 %r22, [%rd7];
    add.u64 %rd8, %rd4, 5;
    ld.global.u8 %r23, [%rd8];
    // Combine: qh = r20 | (r21 << 8) | (r22 << 16) | (r23 << 24)
    shl.b32 %r24, %r21, 8;
    shl.b32 %r25, %r22, 16;
    shl.b32 %r26, %r23, 24;
    or.b32 %r27, %r20, %r24;
    or.b32 %r28, %r27, %r25;
    or.b32 %r8, %r28, %r26;  // r8 = qh

    // rd9 = qs_base = blk_addr + 6
    add.u64 %rd9, %rd4, 6;

    // CANDLE LAYOUT:
    // Thread 0-15 read bytes 0-15 (low nibbles -> positions 0-15), qh bits 0-15
    // Thread 16-31 read bytes 0-15 (high nibbles -> positions 16-31), qh bits 16-31
    // r9 = byte_idx = tid < 16 ? tid : tid - 16
    setp.ge.u32 %p2, %r0, 16;
    mov.u32 %r9, %r0;
    @%p2 sub.u32 %r9, %r0, 16;

    // Load byte from qs[byte_idx]
    cvt.u64.u32 %rd10, %r9;
    add.u64 %rd10, %rd9, %rd10;
    ld.global.u8 %r10, [%rd10];

    // r11 = nibble value
    // Threads 0-15: low nibble (byte & 0xF)
    // Threads 16-31: high nibble (byte >> 4)
    mov.u32 %r11, %r10;
    @%p2 shr.u32 %r11, %r10, 4;
    and.b32 %r11, %r11, 15;

    // Extract high bit: (qh >> tid) & 1
    // For candle layout, threads 0-15 use qh bits 0-15, threads 16-31 use qh bits 16-31
    shr.b32 %r12, %r8, %r0;
    and.b32 %r12, %r12, 1;

    // Combine: q5 = nibble | (high_bit << 4)
    shl.b32 %r13, %r12, 4;
    or.b32 %r14, %r11, %r13;

    // r15 = centered value = q5 - 16 (as signed)
    sub.u32 %r15, %r14, 16;

    // f2 = dequantized = d * centered
    cvt.rn.f32.s32 %f2, %r15;
    mul.f32 %f2, %f1, %f2;

    // r16 = x_idx = blk_idx * 32 + tid
    shl.b32 %r16, %r6, 5;
    add.u32 %r16, %r16, %r0;

    // Bounds check for last block
    setp.ge.u32 %p3, %r16, %r3;
    @%p3 bra $L_skip_mul;

    // f3 = x[x_idx]
    cvt.u64.u32 %rd11, %r16;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd2, %rd11;
    ld.global.f32 %f3, [%rd11];

    // f0 += f2 * f3
    fma.rn.f32 %f0, %f2, %f3, %f0;

$L_skip_mul:
    add.u32 %r6, %r6, 1;
    bra $L_blk_loop;

$L_blk_loop_end:
    // Warp reduction using shfl.sync.down
    shfl.sync.down.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.down.b32 %f5, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f5;
    shfl.sync.down.b32 %f6, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f6;
    shfl.sync.down.b32 %f7, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f7;
    shfl.sync.down.b32 %f8, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f8;

    // Thread 0 writes result
    setp.ne.u32 %p4, %r0, 0;
    @%p4 bra $L_exit;

    // y[ctaid] = f0
    mul.wide.u32 %rd12, %r1, 4;
    add.u64 %rd12, %rd0, %rd12;
    st.global.f32 [%rd12], %f0;

$L_exit:
    ret;
}
",
    )
}
