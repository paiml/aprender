//! PTX emission tests for `HcMixSeqFwdKernel` and `HcMixSeqBwdKernel` (G9 S9i).

use std::collections::HashSet;

use trueno_gpu::kernels::gdn::{HcMixSeqBwdKernel, HcMixSeqFwdKernel};
use trueno_gpu::kernels::Kernel;

#[test]
fn fwd_kernel_emits_valid_ptx_across_configs() {
    let configs = [(1, 4, 64), (8, 4, 256), (32, 4, 1024), (32, 8, 512)];
    let mut names = HashSet::new();

    for (seq_len, hc, hidden_dim) in configs {
        let kernel = HcMixSeqFwdKernel::new(seq_len, hc, hidden_dim);
        let ptx = kernel.emit_ptx();
        assert!(!ptx.is_empty(), "PTX should be non-empty");
        assert!(ptx.contains(".entry"), "PTX must contain .entry");
        assert!(ptx.contains(kernel.name()), "PTX must contain kernel name");
        assert!(ptx.contains("x_ptr"), "PTX must contain x_ptr");
        assert!(ptx.contains("w_ptr"), "PTX must contain w_ptr");
        assert!(ptx.contains("out_ptr"), "PTX must contain out_ptr");
        assert!(
            ptx.contains("%ctaid.y"),
            "PTX must index seq_len via %ctaid.y"
        );
        assert_eq!(kernel.grid().1, seq_len);
        assert_eq!(kernel.block(), (256, 1, 1));
        assert!(
            names.insert(kernel.name().to_string()),
            "kernel names must be distinct across configs"
        );
    }
}

#[test]
fn bwd_kernel_emits_valid_ptx_across_configs() {
    let configs = [(1, 4, 64), (8, 4, 256), (32, 4, 1024), (32, 8, 512)];
    let mut names = HashSet::new();

    for (seq_len, hc, hidden_dim) in configs {
        let kernel = HcMixSeqBwdKernel::new(seq_len, hc, hidden_dim);
        let ptx = kernel.emit_ptx();
        assert!(!ptx.is_empty(), "PTX should be non-empty");
        assert!(ptx.contains(".entry"), "PTX must contain .entry");
        assert!(ptx.contains(kernel.name()), "PTX must contain kernel name");
        assert!(ptx.contains("d_out_ptr"), "PTX must contain d_out_ptr");
        assert!(ptx.contains("x_ptr"), "PTX must contain x_ptr");
        assert!(ptx.contains("w_ptr"), "PTX must contain w_ptr");
        assert!(ptx.contains("d_x_ptr"), "PTX must contain d_x_ptr");
        assert!(ptx.contains("d_w_ptr"), "PTX must contain d_w_ptr");
        assert!(
            ptx.contains("%ctaid.y"),
            "PTX must index seq_len via %ctaid.y"
        );
        assert_eq!(kernel.grid().1, seq_len);
        assert_eq!(kernel.block(), (256, 1, 1));
        assert!(
            names.insert(kernel.name().to_string()),
            "kernel names must be distinct across configs"
        );
    }
}
