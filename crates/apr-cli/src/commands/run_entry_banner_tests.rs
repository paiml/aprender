use super::{write_run_banners, write_run_text_result};

#[test]
fn run_banners_and_completion_go_to_stderr_while_stdout_is_pure_tokens() {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();

    write_run_banners(&mut stderr, "model.gguf", false).expect("online banner");
    write_run_text_result(&mut stdout, &mut stderr, "fn fib() {}", 1.25, true)
        .expect("text result");

    let out_str = String::from_utf8(stdout).expect("utf8 stdout");
    let err_str = String::from_utf8(stderr).expect("utf8 stderr");

    assert_eq!(out_str, "fn fib() {}\n");
    assert!(!out_str.contains("APR Run"));
    assert!(!out_str.contains("Source:"));
    assert!(!out_str.contains("Output:"));
    assert!(!out_str.contains("Completed in"));

    assert!(err_str.contains("=== APR Run ==="), "{err_str}");
    assert!(err_str.contains("Source: model.gguf"), "{err_str}");
    assert!(err_str.contains("Completed in 1.25s"), "{err_str}");
    assert!(err_str.contains("(cached)"), "{err_str}");

    let mut off_err = Vec::new();
    write_run_banners(&mut off_err, "local.gguf", true).expect("offline banner");
    let off_str = String::from_utf8(off_err).expect("utf8 offline stderr");
    assert!(
        off_str.contains("=== APR Run (OFFLINE MODE) ==="),
        "{off_str}"
    );
    assert!(off_str.contains("Network access disabled"), "{off_str}");
    assert!(off_str.contains("Source: local.gguf"), "{off_str}");
}
