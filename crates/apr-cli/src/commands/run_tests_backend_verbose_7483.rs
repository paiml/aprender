// U-05 (issue #7483) — `apr run --verbose` says which backend ran.
//
// Before this change a CPU run printed nothing about its backend on stderr; the
// only record was the `backend` object in `--json`. The verbose line is derived
// from that same `backend_json` value so the text and JSON surfaces cannot drift.

/// A CPU run under `--verbose` names the CPU backend and that nothing fell back.
#[test]
fn a_cpu_run_under_verbose_names_the_cpu_backend() {
    let line = backend_verbose_line(&gpu_result(Some(false)), false);
    assert_eq!(
        line,
        "verbose: backend = cpu (requested: default, fell_back: false)"
    );
}

/// A GPU run under `--verbose` names the GPU backend.
#[test]
fn a_gpu_run_under_verbose_names_the_gpu_backend() {
    let line = backend_verbose_line(&gpu_result(Some(true)), true);
    assert_eq!(
        line,
        "verbose: backend = gpu (requested: gpu, fell_back: false)"
    );
}

/// A forced GPU that ran on CPU is reported as a fallback in the verbose line too.
#[test]
fn a_rejected_gpu_run_under_verbose_reports_the_fallback() {
    let line = backend_verbose_line(&gpu_result(Some(false)), true);
    assert_eq!(
        line,
        "verbose: backend = cpu (requested: gpu, fell_back: true)"
    );
}
