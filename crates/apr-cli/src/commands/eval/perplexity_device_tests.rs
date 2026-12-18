use super::{eval_session_force_cpu, eval_session_force_cpu_for, load_qwen35_session_with};

fn record_loader(
    tag: &'static str,
    force_cpu: bool,
) -> std::result::Result<(&'static str, bool), &'static str> {
    Ok((tag, force_cpu))
}

fn fail_loader(_tag: &'static str, _force_cpu: bool) -> std::result::Result<(), &'static str> {
    Err("boom")
}

#[test]
fn eval_session_force_cpu_matches_build_features_and_truth_table() {
    assert!(!eval_session_force_cpu_for(true));
    assert!(eval_session_force_cpu_for(false));

    let (tag, passed) = load_qwen35_session_with("mapped", record_loader).expect("ok");
    assert_eq!(tag, "mapped");
    #[cfg(not(feature = "cuda"))]
    {
        assert!(eval_session_force_cpu());
        assert!(passed);
    }
    #[cfg(feature = "cuda")]
    {
        assert!(!eval_session_force_cpu());
        assert!(!passed);
    }
    let err = load_qwen35_session_with("mapped", fail_loader).unwrap_err();
    assert!(err.to_string().contains("Qwen3.5 hybrid: boom"), "{err}");
}
