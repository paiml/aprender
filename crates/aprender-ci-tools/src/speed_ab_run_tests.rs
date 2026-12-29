#![allow(clippy::disallowed_methods)]

use super::*;

#[test]
fn an_output_without_a_time_or_a_model_is_refused() {
    let good = r#"{"median_time_ms":12.5,"compute_class":"cpu","model_sha256":"ab"}"#;
    assert_eq!(parse(good).unwrap(), (12.5, "cpu, model ab".to_string()));
    for (from, to) in [
        ("12.5", "0"),
        ("12.5", "null"),
        ("\"cpu\"", "null"),
        ("\"ab\"", "null"),
        ("{", ""),
    ] {
        assert!(
            parse(&good.replacen(from, to, 1)).is_err(),
            "{from} -> {to}"
        );
    }
}

#[test]
fn the_program_is_asked_for_json() {
    let command = bench(Path::new("/x/apr"), Path::new("m.gguf"));
    let args: Vec<_> = command.get_args().collect();
    assert_eq!(
        (command.get_program(), args),
        (
            "/x/apr".as_ref(),
            vec!["bench".as_ref(), "m.gguf".as_ref(), "--json".as_ref()]
        )
    );
}

/// A shell that uses its processor for a while, prints `said` and ends with 3.
#[cfg(target_os = "linux")]
fn shell(said: &str) -> Command {
    let mut command = Command::new("sh");
    let work = "i=0; while [ $i -lt 300000 ]; do i=$((i+1)); done; printf %s \"$0\"; exit 3";
    command.args(["-c", work, said]);
    command
}

#[cfg(target_os = "linux")]
#[test]
fn numbers_count_and_not_the_exit_code() {
    let good = r#"{"median_time_ms":7,"compute_class":"cpu","model_sha256":"x"}"#;
    let got = measure(shell(good)).unwrap();
    assert_eq!((got.median_ms, got.setup.as_str()), (7.0, "cpu, model x"));
    assert!((0.0..=1.0).contains(&got.foreign), "{}", got.foreign);
    let why = measure(shell("no numbers")).unwrap_err();
    assert!(why.contains("exit status: 3"), "{why}");
    let why = measure(Command::new("/no/such/apr")).unwrap_err();
    assert!(why.contains("/no/such/apr"), "{why}");
}

#[cfg(target_os = "linux")]
#[test]
fn the_time_of_the_program_itself_is_counted_as_ours() {
    let before = ticks().unwrap();
    measure(shell("no numbers")).unwrap_err();
    let after = ticks().unwrap();
    assert!(after.2 > before.2, "{before:?} {after:?}");
    assert!(
        after.0 >= before.0 && after.1 > before.1,
        "{before:?} {after:?}"
    );
}
