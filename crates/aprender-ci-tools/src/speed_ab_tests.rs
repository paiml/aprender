#![allow(clippy::disallowed_methods)]

use super::*;

const OPTIONS: Options = Options {
    rounds: 5,
    limit_pct: 10.0,
    foreign_pct: 5.0,
};

fn run(median_ms: f64) -> Run {
    Run {
        median_ms,
        setup: "cpu, model a".into(),
        foreign: 0.01,
    }
}

/// Feeds the times of both programs in the order in which `compare` asks for them.
fn compare_times(old: &[f64], new: &[f64]) -> (String, u8) {
    let (mut old, mut new) = (old.iter().cycle(), new.iter().cycle());
    let mut next = |is_new: bool| Ok(run(*if is_new { new.next() } else { old.next() }.unwrap()));
    compare(&OPTIONS, &mut next).unwrap()
}

#[test]
fn the_fault_of_0_83_0_on_arm_is_red() {
    // Four rounds measured on an ARM machine: 0.82.0, then 0.83.0, whose Q6_K products ran on one
    // core. Other programs ran beside the first of them. The fifth is made up, near the others.
    let (report, code) = compare_times(
        &[5002.0, 5278.0, 5304.0, 5335.0, 5100.0],
        &[6129.0, 6120.0, 6608.0, 6645.0, 6300.0],
    );
    assert_eq!(code, 1, "{report}");
    assert!(
        report.contains("SLOWER: median old 5278 ms, new 6300 ms, +19.4 %"),
        "{report}"
    );
}

#[test]
fn a_noisy_model_with_no_slowdown_is_ok() {
    // Three rounds measured with a small model whose runs differ by 40 percent, two made up.
    let (report, code) = compare_times(
        &[1719.0, 2377.0, 2401.0, 2300.0, 2100.0],
        &[2192.0, 2119.0, 2202.0, 2150.0, 2180.0],
    );
    assert_eq!(code, 0, "{report}");
}

#[test]
fn slower_at_the_median_but_mixed_is_not_decided() {
    let (report, code) = compare_times(
        &[100.0, 100.0, 100.0, 100.0, 130.0],
        &[120.0, 120.0, 120.0, 120.0, 120.0],
    );
    assert_eq!(code, 2, "{report}");
    assert!(report.contains("UNCLEAR"), "{report}");
}

#[test]
fn always_a_little_slower_is_within_the_limit() {
    assert_eq!(judge(&[100.0; 5], &[110.0; 5], 10.0), Verdict::Ok);
    assert_eq!(judge(&[100.0; 5], &[110.2; 5], 10.0), Verdict::Slower);
    assert_eq!(judge(&[100.0; 5], &[60.0; 5], 10.0), Verdict::Ok);
}

#[test]
fn a_run_as_long_as_the_slowest_old_one_does_not_prove_it() {
    assert_eq!(
        judge(&[100.0, 100.0, 120.0], &[120.0, 130.0, 130.0], 10.0),
        Verdict::Unclear
    );
}

#[test]
fn the_median_of_an_even_count_is_between_the_two_in_the_middle() {
    assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    assert_eq!(median(&[9.0, 1.0, 3.0]), 3.0);
}

#[test]
fn a_busy_round_does_not_count_and_is_made_up_for() {
    let mut asked = Vec::new();
    let mut next = |is_new: bool| {
        asked.push(is_new);
        // The second round has other load beside the program that runs last in it.
        let foreign = if asked.len() == 4 { 0.3 } else { 0.05 };
        Ok(Run {
            foreign,
            ..run(if asked.len() == 4 { 9999.0 } else { 100.0 })
        })
    };
    let (report, code) = compare(&OPTIONS, &mut next).unwrap();
    assert_eq!(code, 0, "{report}");
    assert_eq!(
        report.lines().count(),
        7,
        "six rounds and the result: {report}"
    );
    assert!(report.contains("old 9999 ms, new 100 ms, others 30.0 %, does not count"));
    assert_eq!(asked[..4], [false, true, true, false], "the order changes");
}

#[test]
fn a_machine_that_stays_busy_gives_no_result() {
    let mut runs = 0;
    let mut next = |_| {
        runs += 1;
        Ok(Run {
            foreign: 0.2,
            ..run(100.0)
        })
    };
    let (report, code) = compare(&OPTIONS, &mut next).unwrap();
    assert_eq!((code, runs), (2, 20));
    assert!(
        report.contains("NOT MEASURED: 0 of 5 rounds count"),
        "{report}"
    );
}

#[test]
fn different_backends_or_models_are_refused() {
    for other in ["cuda, model a", "cpu, model b"] {
        let mut next = |is_new: bool| {
            let setup = if is_new { other } else { "cpu, model a" };
            Ok(Run {
                setup: setup.into(),
                ..run(1.0)
            })
        };
        let why = compare(&OPTIONS, &mut next).unwrap_err();
        let said = format!("not comparable: cpu, model a and {other}");
        assert!(why.contains(&said), "{why}");
    }
}

#[test]
fn load_beside_either_program_makes_the_round_not_count() {
    for loaded in [false, true] {
        let mut next = |is_new: bool| {
            Ok(Run {
                foreign: if is_new == loaded { 0.2 } else { 0.0 },
                ..run(100.0)
            })
        };
        let (report, code) = compare(&OPTIONS, &mut next).unwrap();
        assert_eq!(code, 2, "{report}");
    }
}

#[test]
fn a_failed_run_ends_it() {
    let why = compare(&OPTIONS, &mut |_| Err("gone".into())).unwrap_err();
    assert_eq!(why, "gone");
}

#[test]
fn too_few_rounds_and_senseless_limits_are_refused() {
    for (rounds, limit_pct, foreign_pct) in [
        (4, 10.0, 5.0),
        (5, -1.0, 5.0),
        (5, f64::NAN, 5.0),
        (5, 1.0, f64::NAN),
        (5, f64::INFINITY, 5.0),
        (5, 1.0, f64::INFINITY),
    ] {
        let options = Options {
            rounds,
            limit_pct,
            foreign_pct,
        };
        assert!(compare(&options, &mut |_| Ok(run(1.0))).is_err());
    }
}
