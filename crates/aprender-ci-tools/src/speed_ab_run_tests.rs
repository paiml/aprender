#![allow(clippy::disallowed_methods)]

use super::*;

const GOOD: &str =
    r#"{"median_time_ms":12.5,"compute_class":"cpu","model_sha256":"ab","total_tokens":160,"n":5}"#;

#[test]
fn an_output_without_a_time_a_model_or_tokens_is_refused() {
    let want = "cpu, model ab, 160 tokens in 5 runs".to_string();
    assert_eq!(parse(GOOD).unwrap(), (12.5, want));
    for (from, to) in [
        ("12.5", "0"),
        ("12.5", "null"),
        ("12.5", "-1"),
        ("12.5", "NaN"),
        ("12.5", "1e999"),
        ("12.5", "\"12.5\""),
        ("\"cpu\"", "null"),
        ("\"cpu\"", "\"cuda\""),
        ("\"ab\"", "null"),
        ("160", "0"),
        ("160", "null"),
        (":5}", ":0}"),
        ("{", ""),
    ] {
        assert!(
            parse(&GOOD.replacen(from, to, 1)).is_err(),
            "{from} -> {to}"
        );
    }
}

#[test]
fn a_program_that_generates_less_is_not_faster() {
    // A quarter of the tokens in 80 percent of the time is slower, not 20 percent faster.
    let less = GOOD.replace("12.5", "10").replace("160", "40");
    let mut next = |is_new: bool| {
        let (median_ms, setup) = parse(if is_new { &less } else { GOOD })?;
        Ok(Run {
            median_ms,
            setup,
            foreign: 0.0,
        })
    };
    let options = crate::speed_ab::Options {
        rounds: 5,
        limit_pct: 10.0,
        foreign_pct: 5.0,
    };
    let why = compare(&options, &mut next).unwrap_err();
    assert!(
        why.contains("160 tokens in 5 runs") && why.contains("40 tokens in 5 runs"),
        "{why}"
    );
}

#[test]
fn a_model_that_is_no_gguf_or_not_there_is_refused() {
    let options = crate::speed_ab::Options {
        rounds: 5,
        limit_pct: 10.0,
        foreign_pct: 5.0,
    };
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    for (model, want) in [
        (here.as_path(), "not a GGUF model"),
        (Path::new("/no/m.gguf"), "No such file"),
    ] {
        let why = run(&options, Path::new("/a"), Path::new("/b"), model).unwrap_err();
        assert!(why.contains(want), "{why}");
    }
}

#[test]
fn only_the_time_of_others_is_foreign() {
    // 16 cores for 100 ticks: 900 busy, 740 of them ours.
    assert_eq!(
        foreign((50.0, 1000.0, 10.0), (950.0, 2600.0, 750.0)).unwrap(),
        0.1
    );
    assert!(foreign((5.0, 9.0, 0.0), (6.0, 9.0, 0.0)).is_err());
    // The two files are read one after the other, so ours can be a little ahead.
    assert_eq!(foreign((0.0, 0.0, 0.0), (10.0, 100.0, 11.0)).unwrap(), 0.0);
}

#[test]
fn the_program_is_kept_on_the_processor_and_asked_for_json() {
    let command = bench(Path::new("/x/apr"), Path::new("m.gguf"));
    let args: Vec<_> = command.get_args().collect();
    assert_eq!(
        (command.get_program(), args),
        (
            "/x/apr".as_ref(),
            vec![
                "bench".as_ref(),
                "m.gguf".as_ref(),
                "--no-gpu".as_ref(),
                "--json".as_ref()
            ]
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
    let got = measure(shell(GOOD)).unwrap();
    assert_eq!((got.median_ms, got.setup), (12.5, parse(GOOD).unwrap().1));
    assert!((0.0..=1.0).contains(&got.foreign), "{}", got.foreign);
    let why = measure(shell("no numbers")).unwrap_err();
    assert!(why.contains("exit status: 3"), "{why}");
    let mut killed = Command::new("sh");
    killed.args(["-c", "printf %s \"$0\"; kill -9 $$", GOOD]);
    let why = measure(killed).unwrap_err();
    assert!(why.contains("signal: 9"), "{why}");
    let why = measure(Command::new("/no/such/apr")).unwrap_err();
    assert!(why.contains("/no/such/apr"), "{why}");
}

#[cfg(target_os = "linux")]
#[test]
fn the_time_of_a_finished_program_shows_in_the_ticks() {
    let before = ticks().unwrap();
    measure(shell("no numbers")).unwrap_err();
    let after = ticks().unwrap();
    assert!(after.2 > before.2, "{before:?} {after:?}");
    assert!(
        after.0 >= before.0 && after.1 > before.1,
        "{before:?} {after:?}"
    );
}

#[test]
fn the_ticks_are_read_from_the_right_fields() {
    // user nice system idle iowait irq softirq steal guest guest_nice; the first line is all cores.
    let stat =
        "cpu  1 20 300 4000 50000 600000 7000000 80000000 900000000 5\ncpu0 9 9 9 9 9 9 9 9 9 9\n";
    // A name may hold brackets and spaces. Fields 14 and 15 are our own time, 16 and 17 the
    // children's.
    let own = "42 (a) b (c) R 1 2 3 0 -1 4 5 6 7 8 11 22 330 4400 20 0 1 0 99 100\n";
    let (busy, total, children) = ticks_in(stat, own).unwrap();
    assert_eq!(
        (busy, total, children),
        (87_600_321.0, 87_654_321.0, 4730.0)
    );
    assert!(ticks_in("cpu 1 2 3", own).is_err());
    assert!(ticks_in(stat, "42 (a) R 1 2 3").is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn work_beside_the_program_is_seen_as_foreign() {
    let done = std::sync::atomic::AtomicBool::new(false);
    let order = std::sync::atomic::Ordering::Relaxed;
    let got = std::thread::scope(|scope| {
        // A thread of ours is no finished child, so it counts like any other program.
        scope.spawn(|| {
            while !done.load(order) {
                std::hint::spin_loop();
            }
        });
        let got = measure(shell(GOOD));
        done.store(true, order);
        got
    });
    let foreign = got.unwrap().foreign;
    assert!(foreign > 0.0, "{foreign}");
}
