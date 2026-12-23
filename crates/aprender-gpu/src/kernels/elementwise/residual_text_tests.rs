//! Ties the PTX text that Lean proves (contract `ptx-residual-add-v1`) to the text our writer makes.

use super::ResidualAddKernel;
use crate::driver::ptx_patch::patch_backward_branches_sm121;
use crate::kernels::Kernel;

/// The file the Lean theorem reads with `include_str`.
fn proved_text() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../aprender-contracts-staging/lean/ProvableContracts/Ptx/residual_add.ptx"
    );
    std::fs::read_to_string(path).expect("the PTX text that Lean proves")
}

/// Header and kernel of the text for one target.
fn split(target: &str, n: u32) -> (String, String) {
    let ptx = ResidualAddKernel::new(n).emit_ptx_for_target(target);
    let at = ptx.find(".visible").expect("an entry");
    (ptx[..at].to_string(), ptx[at..].trim_end().to_string())
}

#[test]
fn residual_add_text_is_the_proved_text() {
    let proved = proved_text();
    for target in [
        "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_121",
    ] {
        for n in [0, 1, 255, 4096, u32::MAX] {
            let (header, kernel) = split(target, n);
            assert_eq!(kernel, proved.trim_end(), "{target}, n = {n}");
            for line in header
                .lines()
                .filter(|l| !l.is_empty() && !l.starts_with("//"))
            {
                let word = line.split(' ').next().unwrap_or_default();
                assert!(
                    [".version", ".target", ".address_size"].contains(&word),
                    "{line}"
                );
            }
        }
    }
}

/// The patch for the newest GPUs works on the text just before it runs: it must leave this one alone.
#[test]
fn residual_add_text_is_not_patched_before_it_runs() {
    let ptx = ResidualAddKernel::new(4096).emit_ptx_for_target("sm_121");
    assert_eq!(patch_backward_branches_sm121(&ptx), None);
}

/// `residual_blocks_ok` is about the launcher's block count, which stands in another crate behind the
/// `cuda` feature: read it there.
#[test]
fn residual_add_launcher_has_the_proved_formula() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../aprender-serve/src/cuda/executor/residual.rs"
    );
    let text = std::fs::read_to_string(path).expect("the launcher");
    for name in ["fn residual_add_gpu(", "fn residual_add_into("] {
        let at = text.find(name).expect(name);
        let body = &text[at..];
        let body = &body[..body.find("launch_kernel").expect("a launch")];
        for part in [
            "let threads_per_block = 256u32;",
            "let blocks = (n + threads_per_block - 1) / threads_per_block;",
            "LaunchConfig::grid_2d(blocks, 1, threads_per_block, 1)",
        ] {
            assert!(body.contains(part), "{name} no longer has `{part}`");
        }
    }
}
