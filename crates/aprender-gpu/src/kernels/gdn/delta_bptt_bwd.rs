//! Gated DeltaNet BPTT backward PTX kernel.

use crate::kernels::gdn::emit_exp_f32;
use crate::kernels::Kernel;
use crate::ptx::builder::{
    KernelBuilder, PtxArithmetic, PtxAtomic, PtxComparison, PtxControl, PtxMemory,
};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

fn ld_at(ctx: &mut KernelBuilder<'_>, ptr: VirtualReg, off: VirtualReg) -> VirtualReg {
    let a = ctx.add_u64(ptr, off);
    ctx.ld_global_f32(a)
}

fn atom_at(ctx: &mut KernelBuilder<'_>, ptr: VirtualReg, off: VirtualReg, val: VirtualReg) {
    let a = ctx.add_u64(ptr, off);
    let _ = ctx.atom_add_global_f32(a, val);
}

fn ld_ds(
    ctx: &mut KernelBuilder<'_>,
    j_d: VirtualReg,
    i: VirtualReg,
    four: VirtualReg,
) -> (VirtualReg, VirtualReg) {
    let idx = ctx.add_u32_reg(j_d, i);
    let off = ctx.mul_wide_u32_reg(idx, four);
    (off, ctx.ld_shared_f32(off))
}

/// Reverse-time BPTT backward kernel for the Gated DeltaNet matrix-state recurrence.
///
/// # Zero-Init Contract
/// Callers MUST zero-initialize `d_q_ptr`, `d_k_ptr`, `d_g_ptr`, and `d_beta_ptr`
/// before launching, because threads across `j in 0..head_dim` accumulate into
/// them with `atom.global.add.f32`.
#[derive(Debug, Clone)]
pub struct DeltaRuleBpttBwdKernel {
    /// Sequence length `T` (reverse-time loop from `T - 1` down to `0`).
    pub seq_len: u32,
    /// Head dimension `D`.
    pub head_dim: u32,
    name: String,
}

impl DeltaRuleBpttBwdKernel {
    /// Create a BPTT backward kernel for `(seq_len, head_dim)`.
    ///
    /// # Panics
    /// Panics if `seq_len == 0` or `head_dim == 0`.
    #[must_use]
    pub fn new(seq_len: u32, head_dim: u32) -> Self {
        assert!(
            seq_len > 0 && head_dim > 0,
            "seq_len and head_dim must be non-zero"
        );
        Self {
            seq_len,
            head_dim,
            name: format!("gdn_delta_bptt_bwd_s{seq_len}_d{head_dim}"),
        }
    }
}

impl Kernel for DeltaRuleBpttBwdKernel {
    fn name(&self) -> &str {
        &self.name
    }

    fn build_ptx(&self) -> PtxKernel {
        let d = self.head_dim;
        let seq_len = self.seq_len;
        let scale = 1.0 / (d as f32).sqrt();
        let smem_bytes = (d * d * 4) as usize;

        let params: Vec<&str> = "q_ptr,k_ptr,v_ptr,g_ptr,beta_ptr,states_in_ptr,d_out_ptr,d_q_ptr,d_k_ptr,d_v_ptr,d_g_ptr,d_beta_ptr".split(',').collect();
        params
            .iter()
            .fold(PtxKernel::new(self.name()), |k, &n| k.param(PtxType::U64, n))
            .shared_memory(smem_bytes)
            .build(|ctx| {
                let bh = ctx.special_reg(PtxReg::CtaIdX);
                let j = ctx.special_reg(PtxReg::TidX);
                let four = ctx.mov_u32_imm(4);
                let d_reg = ctx.mov_u32_imm(d);
                let seq_reg = ctx.mov_u32_imm(seq_len);
                let bh_seq = ctx.mul_u32_reg(bh, seq_reg);
                let scale_r = ctx.mov_f32_imm(scale);
                let zero_f = ctx.mov_f32_imm(0.0);
                let one = ctx.mov_u32_imm(1);
                let zero_u = ctx.mov_u32_imm(0);
                let [q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, states_in_ptr, d_out_ptr, d_q_ptr, d_k_ptr, d_v_ptr, d_g_ptr, d_beta_ptr] =
                    <[VirtualReg; 12]>::try_from(params.iter().map(|n| ctx.load_param_u64(n)).collect::<Vec<_>>())
                        .expect("12 pointer params");

                let j_d = ctx.mul_u32_reg(j, d_reg);
                let i_init = ctx.mov_u32_imm(0);
                ctx.label("bwd_init_ds");
                let go_init = ctx.setp_lt_u32(i_init, d_reg);
                ctx.branch_if_not(go_init, "bwd_init_ds_end");
                let ds_idx0 = ctx.add_u32_reg(j_d, i_init);
                let ds_off0 = ctx.mul_wide_u32_reg(ds_idx0, four);
                ctx.st_shared_f32(ds_off0, zero_f);
                ctx.add_u32_inplace(i_init, 1);
                ctx.branch("bwd_init_ds");
                ctx.label("bwd_init_ds_end");

                let t = ctx.mov_u32_imm(seq_len);
                ctx.label("bptt_bwd_loop");
                let t_idx = ctx.sub_u32_reg(t, one);
                ctx.mov_u32_reg(t, t_idx);

                let scalar_idx = ctx.add_u32_reg(bh_seq, t);
                let tok_off = ctx.mul_u32_reg(scalar_idx, d_reg);
                let j_tok_idx = ctx.add_u32_reg(tok_off, j);
                let j_byte_off = ctx.mul_wide_u32_reg(j_tok_idx, four);
                let tok_byte_off = ctx.mul_wide_u32_reg(tok_off, four);
                let scalar_off = ctx.mul_wide_u32_reg(scalar_idx, four);
                let s_row_idx = ctx.mul_u32_reg(j_tok_idx, d_reg);
                let s_row_off = ctx.mul_wide_u32_reg(s_row_idx, four);
                let v_val = ld_at(ctx, v_ptr, j_byte_off);
                let g_val = ld_at(ctx, g_ptr, scalar_off);
                let beta_val = ld_at(ctx, beta_ptr, scalar_off);
                let d_out = ld_at(ctx, d_out_ptr, j_byte_off);
                let d_out_scaled = ctx.mul_f32(d_out, scale_r);
                let decay = emit_exp_f32(ctx, g_val);

                // Pass 1: retrieved[j] and d_delta[j]
                let retrieved = ctx.mov_f32_imm(0.0);
                let d_delta = ctx.mov_f32_imm(0.0);
                let i1 = ctx.mov_u32_imm(0);
                ctx.label("bwd_pass1");
                let go1 = ctx.setp_lt_u32(i1, d_reg);
                ctx.branch_if_not(go1, "bwd_pass1_end");
                let i_off1 = ctx.mul_wide_u32_reg(i1, four);
                let s_o1 = ctx.add_u64(s_row_off, i_off1);
                let s_in1 = ld_at(ctx, states_in_ptr, s_o1);
                let t_o1 = ctx.add_u64(tok_byte_off, i_off1);
                let k1 = ld_at(ctx, k_ptr, t_o1);
                let q1 = ld_at(ctx, q_ptr, t_o1);
                let (_, ds1) = ld_ds(ctx, j_d, i1, four);
                let s_dec1 = ctx.mul_f32(s_in1, decay);
                let sk1 = ctx.mul_f32(s_dec1, k1);
                ctx.add_f32_inplace(retrieved, sk1);
                let ds_cur1 = ctx.fma_f32(d_out_scaled, q1, ds1);
                let dk_p1 = ctx.mul_f32(ds_cur1, k1);
                ctx.add_f32_inplace(d_delta, dk_p1);
                ctx.add_u32_inplace(i1, 1);
                ctx.branch("bwd_pass1");
                ctx.label("bwd_pass1_end");

                let kv_diff = ctx.sub_f32(v_val, retrieved);
                let delta = ctx.mul_f32(kv_diff, beta_val);
                let d_v_val = ctx.mul_f32(d_delta, beta_val);
                let d_beta_val = ctx.mul_f32(d_delta, kv_diff);
                let dv_a = ctx.add_u64(d_v_ptr, j_byte_off);
                ctx.st_global_f32(dv_a, d_v_val);
                atom_at(ctx, d_beta_ptr, scalar_off, d_beta_val);

                // Pass 2: accumulate d_q, d_k, d_g and update d_S in shared memory
                let d_g_acc = ctx.mov_f32_imm(0.0);
                let i2 = ctx.mov_u32_imm(0);
                ctx.label("bwd_pass2");
                let go2 = ctx.setp_lt_u32(i2, d_reg);
                ctx.branch_if_not(go2, "bwd_pass2_end");
                let i_off2 = ctx.mul_wide_u32_reg(i2, four);
                let s_o2 = ctx.add_u64(s_row_off, i_off2);
                let s_in2 = ld_at(ctx, states_in_ptr, s_o2);
                let t_o2 = ctx.add_u64(tok_byte_off, i_off2);
                let k2 = ld_at(ctx, k_ptr, t_o2);
                let q2 = ld_at(ctx, q_ptr, t_o2);
                let (ds_off2, ds2) = ld_ds(ctx, j_d, i2, four);
                let s_dec2 = ctx.mul_f32(s_in2, decay);
                let s_new2 = ctx.fma_f32(k2, delta, s_dec2);
                let d_q_c = ctx.mul_f32(d_out_scaled, s_new2);
                atom_at(ctx, d_q_ptr, t_o2, d_q_c);
                let ds_cur2 = ctx.fma_f32(d_out_scaled, q2, ds2);
                let dk_t1 = ctx.mul_f32(ds_cur2, delta);
                let dk_t2 = ctx.mul_f32(d_v_val, s_dec2);
                let dk_c = ctx.sub_f32(dk_t1, dk_t2);
                atom_at(ctx, d_k_ptr, t_o2, dk_c);
                let dvk2 = ctx.mul_f32(d_v_val, k2);
                let ds_dec2 = ctx.sub_f32(ds_cur2, dvk2);
                let dg_p = ctx.mul_f32(ds_dec2, s_dec2);
                ctx.add_f32_inplace(d_g_acc, dg_p);
                let ds_next = ctx.mul_f32(ds_dec2, decay);
                ctx.st_shared_f32(ds_off2, ds_next);
                ctx.add_u32_inplace(i2, 1);
                ctx.branch("bwd_pass2");
                ctx.label("bwd_pass2_end");

                atom_at(ctx, d_g_ptr, scalar_off, d_g_acc);
                let cont = ctx.setp_gt_u32(t, zero_u);
                ctx.branch_if(cont, "bptt_bwd_loop");
                ctx.ret();
            })
    }
}
