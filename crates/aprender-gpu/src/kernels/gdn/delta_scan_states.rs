//! Gated DeltaNet forward scan saving per-token recurrent state snapshots for BPTT.

use crate::kernels::gdn::emit_exp_f32;
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

/// DeltaNet forward scan over `seq_len` tokens, saving `states_out[t]` per token.
#[derive(Debug, Clone)]
pub struct DeltaRuleScanSaveStatesKernel {
    /// Sequence length (`seq_len`).
    pub seq_len: u32,
    /// Number of heads (`n_heads`).
    pub n_heads: u32,
    /// Head dimension (`head_dim`).
    pub head_dim: u32,
    name: String,
}

impl DeltaRuleScanSaveStatesKernel {
    /// Create a new `DeltaRuleScanSaveStatesKernel`.
    #[must_use]
    pub fn new(seq_len: u32, n_heads: u32, head_dim: u32) -> Self {
        assert!(
            head_dim > 0 && n_heads > 0,
            "n_heads and head_dim must be non-zero"
        );
        Self {
            seq_len,
            n_heads,
            head_dim,
            name: format!("gdn_delta_rule_scan_states_s{seq_len}_d{head_dim}"),
        }
    }

    /// Launch grid: one block per head.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        (self.n_heads, 1, 1)
    }

    /// Launch block: one thread per state row.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (self.head_dim, 1, 1)
    }

    /// Shared memory: one token's `k` and `q` head vectors.
    #[must_use]
    pub const fn shared_bytes(&self) -> usize {
        (self.head_dim * 2 * 4) as usize
    }
}

impl Kernel for DeltaRuleScanSaveStatesKernel {
    fn name(&self) -> &str {
        &self.name
    }

    #[allow(clippy::too_many_lines)]
    fn build_ptx(&self) -> PtxKernel {
        let d = self.head_dim;
        let nh = self.n_heads;
        let seq = self.seq_len;
        let scale = 1.0 / (d as f32).sqrt();
        let q_shared_base = d * 4;

        PtxKernel::new(self.name())
            .param(PtxType::U64, "q_ptr")
            .param(PtxType::U64, "k_ptr")
            .param(PtxType::U64, "v_ptr")
            .param(PtxType::U64, "beta_ptr")
            .param(PtxType::U64, "gate_ptr")
            .param(PtxType::U64, "state_ptr")
            .param(PtxType::U64, "states_out")
            .param(PtxType::U64, "output_ptr")
            .shared_memory(self.shared_bytes())
            .build(|ctx| {
                let j = ctx.special_reg(PtxReg::TidX);
                let h = ctx.special_reg(PtxReg::CtaIdX);
                let q_ptr = ctx.load_param_u64("q_ptr");
                let k_ptr = ctx.load_param_u64("k_ptr");
                let v_ptr = ctx.load_param_u64("v_ptr");
                let beta_ptr = ctx.load_param_u64("beta_ptr");
                let gate_ptr = ctx.load_param_u64("gate_ptr");
                let state_ptr = ctx.load_param_u64("state_ptr");
                let states_out = ctx.load_param_u64("states_out");
                let output_ptr = ctx.load_param_u64("output_ptr");

                let four = ctx.mov_u32_imm(4);
                let seq_r = ctx.mov_u32_imm(seq);
                let h_d = ctx.mul_u32(h, d);
                let h_d_j = ctx.add_u32_reg(h_d, j);
                let state_head_off = ctx.mul_wide_u32(h, d * d * 4);
                let row_off = ctx.mul_wide_u32(j, d * 4);
                let state_head = ctx.add_u64(state_ptr, state_head_off);
                let s_row = ctx.add_u64(state_head, row_off);
                let s_addrs: Vec<_> = (0..d)
                    .map(|i| {
                        let off = ctx.mov_u64_imm(u64::from(i) * 4);
                        ctx.add_u64(s_row, off)
                    })
                    .collect();
                let s: Vec<_> = s_addrs.iter().map(|&a| ctx.ld_global_f32(a)).collect();

                let t = ctx.mov_u32_imm(0);
                let has_tokens = ctx.setp_lt_u32(t, seq_r);
                ctx.branch_if_not(has_tokens, "gdn_scan_states_end");
                ctx.label("gdn_scan_states_loop");
                ctx.bar_sync(0);

                let tok_row = ctx.mul_u32(t, nh * d);
                let tok_h_d = ctx.add_u32_reg(tok_row, h_d);
                let qk_elem = ctx.add_u32_reg(tok_h_d, j);
                let qk_off = ctx.mul_wide_u32_reg(qk_elem, four);
                let k_addr = ctx.add_u64(k_ptr, qk_off);
                let q_addr = ctx.add_u64(q_ptr, qk_off);
                let k_val = ctx.ld_global_f32(k_addr);
                let q_val = ctx.ld_global_f32(q_addr);
                let slot = ctx.mul_u32(j, 4);
                let k_slot = ctx.cvt_u64_u32(slot);
                ctx.st_shared_f32(k_slot, k_val);
                let q_base_r = ctx.mov_u32_imm(q_shared_base);
                let q_slot32 = ctx.add_u32_reg(slot, q_base_r);
                let q_slot = ctx.cvt_u64_u32(q_slot32);
                ctx.st_shared_f32(q_slot, q_val);
                ctx.bar_sync(0);

                let t_nh = ctx.mul_u32(t, nh);
                let scalar_idx = ctx.add_u32_reg(t_nh, h);
                let scalar_off = ctx.mul_wide_u32_reg(scalar_idx, four);
                let beta_addr = ctx.add_u64(beta_ptr, scalar_off);
                let gate_addr = ctx.add_u64(gate_ptr, scalar_off);
                let beta = ctx.ld_global_f32(beta_addr);
                let gate = ctx.ld_global_f32(gate_addr);
                let exp_gate = emit_exp_f32(ctx, gate);

                let sum = ctx.mov_f32_imm(0.0);
                for (i, &s_i) in s.iter().enumerate() {
                    ctx.mul_f32_inplace(s_i, exp_gate);
                    let k_off = ctx.mov_u64_imm(i as u64 * 4);
                    let k_s = ctx.ld_shared_f32(k_off);
                    let prod = ctx.mul_f32(s_i, k_s);
                    ctx.add_f32_inplace(sum, prod);
                }

                let v_elem = ctx.add_u32_reg(tok_row, h_d_j);
                let v_off = ctx.mul_wide_u32_reg(v_elem, four);
                let v_addr = ctx.add_u64(v_ptr, v_off);
                let v_val = ctx.ld_global_f32(v_addr);
                let diff = ctx.sub_f32(v_val, sum);
                let delta = ctx.mul_f32(diff, beta);

                let out_sum = ctx.mov_f32_imm(0.0);
                let tok_state_off = ctx.mul_wide_u32(t, nh * d * d * 4);
                let snap_base = ctx.add_u64(states_out, tok_state_off);
                let snap_head = ctx.add_u64(snap_base, state_head_off);
                let snap_row = ctx.add_u64(snap_head, row_off);
                for (i, &s_i) in s.iter().enumerate() {
                    let i_off = i as u64 * 4;
                    let k_off = ctx.mov_u64_imm(i_off);
                    let k_s = ctx.ld_shared_f32(k_off);
                    let upd = ctx.mul_f32(k_s, delta);
                    ctx.add_f32_inplace(s_i, upd);
                    let snap_addr = ctx.add_u64(snap_row, k_off);
                    ctx.st_global_f32(snap_addr, s_i);
                    let q_off = ctx.mov_u64_imm(u64::from(q_shared_base) + i_off);
                    let q_s = ctx.ld_shared_f32(q_off);
                    let prod = ctx.mul_f32(s_i, q_s);
                    ctx.add_f32_inplace(out_sum, prod);
                }

                let scale_r = ctx.mov_f32_imm(scale);
                let out_val = ctx.mul_f32(out_sum, scale_r);
                let out_addr = ctx.add_u64(output_ptr, v_off);
                ctx.st_global_f32(out_addr, out_val);

                ctx.add_u32_inplace(t, 1);
                let cont = ctx.setp_lt_u32(t, seq_r);
                ctx.branch_if(cont, "gdn_scan_states_loop");
                ctx.label("gdn_scan_states_end");

                for (&addr, &s_i) in s_addrs.iter().zip(&s) {
                    ctx.st_global_f32(addr, s_i);
                }
                ctx.ret();
            })
    }
}
