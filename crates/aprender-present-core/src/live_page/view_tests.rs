use super::*;

fn val<'a>(vals: &'a [(&'static str, String)], key: &str) -> &'a str {
    vals.iter()
        .find_map(|(k, v)| (*k == key).then_some(v.as_str()))
        .expect("missing value id")
}

fn meta_event(source: Source, demo: bool, build: &str) -> Event {
    Event::Meta(Meta {
        source,
        demo,
        model: "m".into(),
        backend: "b".into(),
        build: build.into(),
    })
}
#[test]
fn null_numbers_render_as_not_measured() {
    let mut board = Page::default();
    board.apply(0, &meta_event(Source::Board, false, "x"));
    let empty_vals = board.values();
    for id in &BOARD_VALUES[1..] {
        assert_eq!(val(&empty_vals, id), NOT_MEASURED);
    }

    board.apply(
        1,
        &Event::Run(Run {
            run: "r1".into(),
            name: "r1".into(),
            status: "running".into(),
            ..Run::default()
        }),
    );
    board.apply(
        2,
        &Event::Point {
            run: "r1".into(),
            point: Point::default(),
        },
    );
    let bvals = board.values();
    for id in [
        "epoch",
        "step",
        "loss",
        "lr",
        "grad-norm",
        "speed",
        "time-left",
    ] {
        assert_eq!(val(&bvals, id), NOT_MEASURED);
    }
    assert_eq!(
        val(&bvals, "runs"),
        "r1, running, step not measured, loss not measured"
    );
    let btext = board.text();
    assert!(btext.contains(NOT_MEASURED));
    assert!(!btext.contains(" 0 ms"));
    assert!(!btext.contains(": 0"));

    // Measured run formatting, including tiny lr preserved via plain Display.
    board.apply(
        3,
        &Event::Run(Run {
            run: "r1".into(),
            name: "n".into(),
            status: "running".into(),
            epoch: Some(1),
            epochs: Some(3),
            step: Some(17),
            steps: Some(120),
            loss: Some(2.31),
            lr: Some(0.000_000_1),
            grad_norm: Some(0.5),
            tokens_per_s: Some(812.0),
            eta_s: Some(95.0),
        }),
    );
    let mvals = board.values();
    assert_eq!(val(&mvals, "epoch"), "1 of 3");
    assert_eq!(val(&mvals, "step"), "17 of 120");
    assert_eq!(val(&mvals, "loss"), "2.31");
    assert_eq!(val(&mvals, "lr"), "0.0000001");
    assert_eq!(val(&mvals, "grad-norm"), "0.5");
    assert_eq!(val(&mvals, "speed"), "812.0 tokens/s");
    assert_eq!(val(&mvals, "time-left"), "95 s");

    let mut prof = Page::default();
    prof.apply(0, &meta_event(Source::Profile, false, "x"));
    prof.apply(
        1,
        &Event::Token {
            build: "x".into(),
            token: Token {
                n: 1,
                wall_ms: None,
                parts: vec![("attention".into(), None)],
                clock: None,
            },
        },
    );
    let pvals = prof.values();
    assert_eq!(val(&pvals, "clock"), NOT_MEASURED);
    assert_eq!(val(&pvals, "parts"), "attention not measured");
    assert_eq!(val(&pvals, "unaccounted"), NOT_MEASURED);
    assert_eq!(val(&pvals, "wall"), NOT_MEASURED);
    assert_eq!(val(&pvals, "tokens"), "1");
    assert_eq!(val(&pvals, "builds"), "x, not measured per token");
    let ptext = prof.text();
    assert!(ptext.contains(NOT_MEASURED));
    assert!(!ptext.contains(" 0 ms"));
    assert!(!ptext.contains(": 0"));

    prof.apply(
        2,
        &Event::Token {
            build: "x".into(),
            token: Token {
                n: 2,
                wall_ms: Some(1.0),
                parts: vec![],
                clock: Some(Clock {
                    core: Some(12),
                    mhz: None,
                }),
            },
        },
    );
    assert_eq!(val(&prof.values(), "clock"), "core 12, not measured");
}

#[test]
fn unaccounted_report_replacement_and_fresh_token_after_report() {
    let mut page = Page::default();
    page.apply(0, &meta_event(Source::Profile, false, "x"));
    page.apply(
        1,
        &Event::Token {
            build: "x".into(),
            token: Token {
                n: 1,
                wall_ms: Some(12.4),
                parts: vec![("attention".into(), Some(5.1)), ("ffn".into(), Some(4.9))],
                clock: Some(Clock {
                    core: Some(12),
                    mhz: Some(4210.0),
                }),
            },
        },
    );
    page.apply(
        2,
        &Event::Token {
            build: "x".into(),
            token: Token {
                n: 2,
                wall_ms: Some(10.6),
                parts: vec![("ffn".into(), Some(4.1)), ("attention".into(), Some(3.9))],
                clock: Some(Clock {
                    core: None,
                    mhz: Some(4210.0),
                }),
            },
        },
    );

    let totals = page.shown().builds[0]
        .totals
        .as_ref()
        .expect("token totals");
    assert_eq!(totals.tokens, Some(2));
    assert_eq!(totals.parts[0].0, "attention");
    assert_eq!(totals.parts[1].0, "ffn");
    let parts_sum: f64 = totals
        .parts
        .iter()
        .map(|(_, v)| v.expect("part measured"))
        .sum();
    let unacc = totals.unaccounted().expect("unaccounted measured");
    let wall = totals.wall_ms.expect("wall measured");
    assert!((unacc + parts_sum - wall).abs() < 1e-9);

    let neg = Totals {
        tokens: Some(1),
        wall_ms: Some(5.0),
        parts: vec![("a".into(), Some(7.0))],
    };
    assert_eq!(neg.unaccounted(), Some(-2.0));

    let v_tok = page.values();
    assert_eq!(val(&v_tok, "clock"), "core not measured, 4210 MHz");
    assert_eq!(val(&v_tok, "parts"), "attention 9.0 ms; ffn 9.0 ms");
    assert_eq!(val(&v_tok, "unaccounted"), "5.0 ms");
    assert_eq!(val(&v_tok, "wall"), "23.0 ms");

    page.apply(
        3,
        &Event::Report {
            build: "x".into(),
            totals: Totals {
                tokens: Some(32),
                wall_ms: Some(397.0),
                parts: vec![
                    ("attention".into(), Some(163.0)),
                    ("ffn".into(), Some(157.0)),
                ],
            },
        },
    );
    assert!(page.shown().builds[0].reported);
    let v_rep = page.values();
    assert_eq!(val(&v_rep, "parts"), "attention 163.0 ms; ffn 157.0 ms");
    assert_eq!(val(&v_rep, "unaccounted"), "77.0 ms");
    assert_eq!(val(&v_rep, "wall"), "397.0 ms");
    assert_eq!(val(&v_rep, "tokens"), "32");

    // Next token after a Report starts totals afresh.
    page.apply(
        4,
        &Event::Token {
            build: "x".into(),
            token: Token {
                n: 1,
                wall_ms: Some(8.0),
                parts: vec![("embed".into(), Some(3.0))],
                clock: Some(Clock {
                    core: Some(12),
                    mhz: Some(4210.0),
                }),
            },
        },
    );
    assert!(!page.shown().builds[0].reported);
    let v_new = page.values();
    assert_eq!(val(&v_new, "clock"), "core 12, 4210 MHz");
    assert_eq!(val(&v_new, "parts"), "embed 3.0 ms");
    assert_eq!(val(&v_new, "unaccounted"), "5.0 ms");
    assert_eq!(val(&v_new, "wall"), "8.0 ms");
    assert_eq!(val(&v_new, "tokens"), "1");
}

#[test]
fn history_value_says_that_older_points_fell_out() {
    let mut page = Page::default();
    page.apply(0, &meta_event(Source::Board, false, "x"));
    for i in 1..=10_005u64 {
        let point = Point {
            step: Some(i),
            loss: Some(1.0),
            lr: None,
            grad_norm: None,
        };
        page.apply(
            i,
            &Event::Point {
                run: "r1".into(),
                point,
            },
        );
    }
    let values = page.values();
    assert_eq!(val(&values, "history"), "10000 points, 5 older fallen out");
}

#[test]
fn ratio_and_builds_rows() {
    let mut page = Page::default();
    page.apply(0, &meta_event(Source::Profile, false, "empty"));
    assert_eq!(page.shown().ratio("empty"), None);
    assert_eq!(page.shown().ratio("missing"), None);
    assert_eq!(
        val(&page.values(), "builds"),
        "empty, not measured per token"
    );

    page.apply(
        1,
        &Event::Report {
            build: "fast".into(),
            totals: Totals {
                tokens: Some(10),
                wall_ms: Some(100.0),
                parts: vec![],
            },
        },
    );
    page.apply(
        2,
        &Event::Report {
            build: "slow".into(),
            totals: Totals {
                tokens: Some(10),
                wall_ms: Some(200.0),
                parts: vec![],
            },
        },
    );
    assert_eq!(page.shown().ratio("empty"), None);
    assert_eq!(page.shown().ratio("fast"), Some(1.0));
    assert_eq!(page.shown().ratio("slow"), Some(0.5));
    assert_eq!(
        val(&page.values(), "builds"),
        "empty, not measured per token; fast, 10.0 ms per token, 1.00x; slow, 20.0 ms per token, 0.50x"
    );
}

#[test]
fn value_ids_pause_chosen_demo_and_non_finite_wall() {
    let mut page = Page::default();
    assert!(page.values().is_empty());
    assert!(page.text().is_empty());
    assert_eq!(BOARD_CONTROLS, ["run", "pause", "log-scale"]);
    assert_eq!(PROFILE_CONTROLS, ["pause", "part"]);

    page.apply(0, &meta_event(Source::Board, false, "x"));
    let board_ids: Vec<&str> = page.values().into_iter().map(|(k, _)| k).collect();
    assert_eq!(board_ids, BOARD_VALUES);
    assert_ne!(page.text().lines().next(), Some("SYNTHETIC"));

    page.apply(
        1,
        &Event::Run(Run {
            run: "r1".into(),
            name: "first".into(),
            status: "running".into(),
            step: Some(1),
            ..Run::default()
        }),
    );
    page.apply(
        2,
        &Event::Point {
            run: "r1".into(),
            point: Point {
                step: Some(1),
                loss: Some(2.0),
                lr: None,
                grad_norm: None,
            },
        },
    );
    assert!(!page.paused());
    page.toggle_pause();
    assert!(page.paused());
    let frozen_vals = page.values();

    // Events arriving during pause update live state while shown()/values() stay frozen.
    page.apply(
        3,
        &Event::Run(Run {
            run: "r1".into(),
            name: "first".into(),
            status: "done".into(),
            step: Some(99),
            ..Run::default()
        }),
    );
    page.apply(
        4,
        &Event::Run(Run {
            run: "r2".into(),
            name: "second".into(),
            status: "running".into(),
            step: Some(5),
            ..Run::default()
        }),
    );
    assert_eq!(page.shown().runs.len(), 1);
    assert_eq!(page.values(), frozen_vals);

    page.toggle_pause();
    assert!(!page.paused());
    assert_eq!(page.shown().runs.len(), 2);
    assert_eq!(page.shown().runs[0].0.step, Some(99));
    assert_eq!(page.shown().runs[0].1.points.len(), 1);
    assert_ne!(page.values(), frozen_vals);

    assert_eq!(page.chosen().expect("default first").0.run, "r1");
    page.run = Some("r2".into());
    assert_eq!(page.chosen().expect("chosen r2").0.run, "r2");
    assert_eq!(val(&page.values(), "step"), "5");
    page.run = Some("unknown".into());
    assert_eq!(page.chosen().expect("fallback first").0.run, "r1");

    // Demo flag prepends SYNTHETIC; Profile source exposes PROFILE_VALUES.
    page.apply(0, &meta_event(Source::Profile, true, "x"));
    let prof_ids: Vec<&str> = page.values().into_iter().map(|(k, _)| k).collect();
    assert_eq!(prof_ids, PROFILE_VALUES);
    assert_eq!(page.text().lines().next(), Some("SYNTHETIC"));

    // Non-finite token wall yields NOT_MEASURED.
    page.apply(
        5,
        &Event::Token {
            build: "x".into(),
            token: Token {
                n: 1,
                wall_ms: Some(f64::NAN),
                parts: vec![("attn".into(), Some(1.0))],
                clock: None,
            },
        },
    );
    let pvals = page.values();
    assert_eq!(val(&pvals, "wall"), NOT_MEASURED);
    assert_eq!(val(&pvals, "unaccounted"), NOT_MEASURED);
    assert_eq!(ms(Some(f64::INFINITY)), NOT_MEASURED);
    assert_eq!(ms(Some(f64::NEG_INFINITY)), NOT_MEASURED);
    assert_eq!(ms(Some(f64::NAN)), NOT_MEASURED);
}
