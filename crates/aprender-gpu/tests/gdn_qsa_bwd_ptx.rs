use trueno_gpu::kernels::gdn::{PartialRopeBwdKernel, QsaSelectedSoftmaxBwdKernel};
use trueno_gpu::kernels::Kernel;

#[test]
fn partial_rope_bwd_emits_valid_ptx_across_configs() {
    let configs = [(16, 256, 128), (8, 128, 64), (32, 256, 64)];
    let mut names = Vec::new();
    for (num_heads, head_dim, rotary_dim) in configs {
        let kernel = PartialRopeBwdKernel::new(num_heads, head_dim, rotary_dim);
        let ptx = kernel.emit_ptx();
        assert!(!ptx.is_empty());
        assert!(ptx.contains(".entry "), "missing .entry in:\n{ptx}");
        assert!(
            ptx.contains(kernel.name()),
            "missing kernel name in:\n{ptx}"
        );
        for param in ["dy_ptr", "dx_ptr", "position", "theta_scale"] {
            assert!(ptx.contains(param), "missing param {param} in:\n{ptx}");
        }
        names.push(kernel.name().to_string());
    }
    names.sort();
    names.dedup();
    assert_eq!(names.len(), configs.len(), "kernel names must be distinct");
}

#[test]
fn qsa_selected_softmax_bwd_emits_valid_ptx_across_configs() {
    let configs = [16, 32, 64];
    let mut names = Vec::new();
    for top_k in configs {
        let kernel = QsaSelectedSoftmaxBwdKernel::new(top_k);
        let ptx = kernel.emit_ptx();
        assert!(!ptx.is_empty());
        assert!(ptx.contains(".entry "), "missing .entry in:\n{ptx}");
        assert!(
            ptx.contains(kernel.name()),
            "missing kernel name in:\n{ptx}"
        );
        for param in ["probs", "d_attn", "sel_idx", "d_scores", "num_rows"] {
            assert!(ptx.contains(param), "missing param {param} in:\n{ptx}");
        }
        names.push(kernel.name().to_string());
    }
    names.sort();
    names.dedup();
    assert_eq!(names.len(), configs.len(), "kernel names must be distinct");
}
