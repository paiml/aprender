use super::*;
use proptest::prelude::*;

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
fn parses_wire_json_lines() {
    let meta_board: Event = serde_json::from_str(
        r#"{"kind":"meta","source":"board","demo":false,"model":"m","backend":"b","build":"x"}"#,
    )
    .expect("meta board");
    assert_eq!(meta_board, meta_event(Source::Board, false, "x"));

    let meta_profile: Event = serde_json::from_str(
        r#"{"kind":"meta","source":"profile","demo":false,"model":"m","backend":"b","build":"x"}"#,
    )
    .expect("meta profile");
    assert_eq!(meta_profile, meta_event(Source::Profile, false, "x"));

    let run: Event = serde_json::from_str(
        r#"{"kind":"run","run":"ID","name":"n","status":"running","epoch":1,"epochs":3,"step":17,"steps":120,"loss":2.31,"lr":0.0001,"grad_norm":null,"tokens_per_s":812.0,"eta_s":95}"#,
    )
    .expect("run");
    assert_eq!(
        run,
        Event::Run(Run {
            run: "ID".into(),
            name: "n".into(),
            status: "running".into(),
            epoch: Some(1),
            epochs: Some(3),
            step: Some(17),
            steps: Some(120),
            loss: Some(2.31),
            lr: Some(0.0001),
            grad_norm: None,
            tokens_per_s: Some(812.0),
            eta_s: Some(95.0),
        })
    );

    let point: Event = serde_json::from_str(
        r#"{"kind":"point","run":"ID","step":17,"loss":2.31,"lr":0.0001,"grad_norm":null}"#,
    )
    .expect("point");
    assert_eq!(
        point,
        Event::Point {
            run: "ID".into(),
            point: Point {
                step: Some(17),
                loss: Some(2.31),
                lr: Some(0.0001),
                grad_norm: None,
            },
        }
    );

    let tok: Event = serde_json::from_str(
        r#"{"kind":"token","build":"x","n":5,"wall_ms":12.4,"parts":[["attention",5.1],["ffn",4.9]],"clock":{"core":12,"mhz":4210}}"#,
    )
    .expect("token");
    assert_eq!(
        tok,
        Event::Token {
            build: "x".into(),
            token: Token {
                n: 5,
                wall_ms: Some(12.4),
                parts: vec![("attention".into(), Some(5.1)), ("ffn".into(), Some(4.9)),],
                clock: Some(Clock {
                    core: Some(12),
                    mhz: Some(4210.0),
                }),
            },
        }
    );

    let tok_null: Event = serde_json::from_str(
        r#"{"kind":"token","build":"x","n":6,"wall_ms":null,"parts":[["attention",null]],"clock":null}"#,
    )
    .expect("token null");
    assert_eq!(
        tok_null,
        Event::Token {
            build: "x".into(),
            token: Token {
                n: 6,
                wall_ms: None,
                parts: vec![("attention".into(), None)],
                clock: None,
            },
        }
    );

    let tok_clock_nulls: Event = serde_json::from_str(
        r#"{"kind":"token","build":"x","n":7,"wall_ms":1.0,"parts":[],"clock":{"core":null,"mhz":null}}"#,
    )
    .expect("token clock nulls");
    assert_eq!(
        tok_clock_nulls,
        Event::Token {
            build: "x".into(),
            token: Token {
                n: 7,
                wall_ms: Some(1.0),
                parts: vec![],
                clock: Some(Clock {
                    core: None,
                    mhz: None,
                }),
            },
        }
    );

    let report: Event = serde_json::from_str(
        r#"{"kind":"report","build":"x","tokens":32,"wall_ms":397.0,"parts":[["attention",163.0],["ffn",157.0]]}"#,
    )
    .expect("report");
    assert_eq!(
        report,
        Event::Report {
            build: "x".into(),
            totals: Totals {
                tokens: Some(32),
                wall_ms: Some(397.0),
                parts: vec![
                    ("attention".into(), Some(163.0)),
                    ("ffn".into(), Some(157.0)),
                ],
            },
        }
    );

    let report_null: Event = serde_json::from_str(
        r#"{"kind":"report","build":"x","tokens":null,"wall_ms":null,"parts":[["attention",null]]}"#,
    )
    .expect("report null");
    assert_eq!(
        report_null,
        Event::Report {
            build: "x".into(),
            totals: Totals {
                tokens: None,
                wall_ms: None,
                parts: vec![("attention".into(), None)],
            },
        }
    );
}

fn arb_opt_f64() -> impl Strategy<Value = Option<f64>> {
    prop::option::of(-1000.0f64..1000.0)
}

fn arb_opt_u64() -> impl Strategy<Value = Option<u64>> {
    prop::option::of(0u64..1000)
}

fn arb_run_id() -> impl Strategy<Value = String> {
    prop::sample::select(vec!["r1", "r2", "r3"]).prop_map(String::from)
}

fn arb_build_id() -> impl Strategy<Value = String> {
    prop::sample::select(vec!["b1", "b2", "b3"]).prop_map(String::from)
}

fn arb_parts() -> impl Strategy<Value = Vec<Part>> {
    let part = (
        prop::sample::select(vec!["attn", "ffn", "norm"]).prop_map(String::from),
        arb_opt_f64(),
    );
    prop::collection::vec(part, 0..4)
}

fn arb_meta() -> impl Strategy<Value = Meta> {
    (
        prop_oneof![Just(Source::Board), Just(Source::Profile)],
        any::<bool>(),
        arb_build_id(),
    )
        .prop_map(|(source, demo, build)| Meta {
            source,
            demo,
            model: "m".into(),
            backend: "b".into(),
            build,
        })
}

fn arb_event() -> impl Strategy<Value = Event> {
    let run = (
        (arb_run_id(), arb_run_id()),
        (arb_opt_u64(), arb_opt_u64(), arb_opt_u64(), arb_opt_u64()),
        (
            arb_opt_f64(),
            arb_opt_f64(),
            arb_opt_f64(),
            arb_opt_f64(),
            arb_opt_f64(),
        ),
    )
        .prop_map(
            |((run, name), (epoch, epochs, step, steps), (loss, lr, grad_norm, tps, eta_s))| {
                Event::Run(Run {
                    run,
                    name,
                    status: "running".into(),
                    epoch,
                    epochs,
                    step,
                    steps,
                    loss,
                    lr,
                    grad_norm,
                    tokens_per_s: tps,
                    eta_s,
                })
            },
        );
    let point = (
        arb_run_id(),
        arb_opt_u64(),
        arb_opt_f64(),
        arb_opt_f64(),
        arb_opt_f64(),
    )
        .prop_map(|(run, step, loss, lr, grad_norm)| Event::Point {
            run,
            point: Point {
                step,
                loss,
                lr,
                grad_norm,
            },
        });
    let clock = prop::option::of(
        (arb_opt_u64(), arb_opt_f64()).prop_map(|(core, mhz)| Clock { core, mhz }),
    );
    let token = (arb_build_id(), 0u64..500, arb_opt_f64(), arb_parts(), clock).prop_map(
        |(build, n, wall_ms, parts, clock)| Event::Token {
            build,
            token: Token {
                n,
                wall_ms,
                parts,
                clock,
            },
        },
    );
    let report = (arb_build_id(), arb_opt_u64(), arb_opt_f64(), arb_parts()).prop_map(
        |(build, tokens, wall_ms, parts)| Event::Report {
            build,
            totals: Totals {
                tokens,
                wall_ms,
                parts,
            },
        },
    );
    prop_oneof![run, point, token, report]
}

proptest! {
    #[test]
    fn prop_fold_clone_and_reconnect_overlap_equivalent(
        meta in arb_meta(),
        rest in prop::collection::vec(arb_event(), 0..40),
        k_raw in 0usize..42,
        j_raw in 0usize..42,
    ) {
        let mut events = Vec::with_capacity(rest.len() + 1);
        events.push(Event::Meta(meta.clone()));
        events.extend(rest);

        let mut all = State::default();
        for (idx, ev) in events.iter().enumerate() {
            all.apply((idx + 1) as u64, ev);
        }

        let mut stepped = State::default();
        for (idx, ev) in events.iter().enumerate() {
            let mut next = stepped.clone();
            next.apply((idx + 1) as u64, ev);
            prop_assert!(stepped.last_id <= next.last_id);
            stepped = next;
        }

        let n = events.len();
        let k = k_raw % (n + 1);
        let j = if k == 0 { 0 } else { j_raw % (k + 1) };
        let mut resumed = State::default();
        for (idx, ev) in events.iter().take(k).enumerate() {
            resumed.apply((idx + 1) as u64, ev);
        }
        resumed.apply(0, &Event::Meta(meta));
        for (idx, ev) in events.iter().enumerate().skip(j) {
            resumed.apply((idx + 1) as u64, ev);
        }

        prop_assert_eq!(&all, &stepped);
        prop_assert_eq!(&all, &resumed);
    }
}

fn token(n: u64, wall_ms: Option<f64>, parts: &[(&str, Option<f64>)]) -> Event {
    Event::Token {
        build: "x".into(),
        token: Token {
            n,
            wall_ms,
            parts: parts.iter().map(|(k, v)| ((*k).into(), *v)).collect(),
            clock: None,
        },
    }
}

fn totals(state: &State) -> &Totals {
    state.builds[0].totals.as_ref().expect("totals")
}

#[test]
fn tokens_add_up_by_part_name_and_an_unmeasured_sample_poisons_its_sum() {
    let mut s = State::default();
    s.apply(
        1,
        &token(1, Some(12.0), &[("a", Some(5.0)), ("f", Some(4.0))]),
    );
    s.apply(
        2,
        &token(2, Some(10.0), &[("f", Some(1.0)), ("a", Some(2.0))]),
    );
    assert_eq!(totals(&s).tokens, Some(2));
    assert_eq!(totals(&s).wall_ms, Some(22.0));
    let parts = [("a".into(), Some(7.0)), ("f".into(), Some(5.0))];
    assert_eq!(totals(&s).parts, parts);
    assert_eq!(s.current.as_deref(), Some("x"));

    s.apply(
        3,
        &token(
            3,
            Some(f64::NAN),
            &[("a", None), ("n", Some(f64::INFINITY))],
        ),
    );
    s.apply(4, &token(4, Some(1.0), &[("a", Some(1.0))]));
    assert_eq!(totals(&s).wall_ms, None);
    let parts = [
        ("a".into(), None),
        ("f".into(), Some(5.0)),
        ("n".into(), None),
    ];
    assert_eq!(totals(&s).parts, parts);
}

#[test]
fn the_report_replaces_the_sums_and_a_later_token_starts_a_new_run() {
    let mut s = State::default();
    s.apply(1, &token(1, Some(12.0), &[("a", Some(5.0))]));
    let report = Totals {
        tokens: Some(32),
        wall_ms: Some(397.0),
        parts: vec![("a".into(), Some(163.0)), ("f".into(), Some(f64::NAN))],
    };
    s.apply(
        2,
        &Event::Report {
            build: "x".into(),
            totals: report,
        },
    );
    assert!(s.builds[0].reported);
    assert_eq!(totals(&s).tokens, Some(32));
    assert_eq!(totals(&s).wall_ms, Some(397.0));
    let parts = [("a".into(), Some(163.0)), ("f".into(), None)];
    assert_eq!(totals(&s).parts, parts);

    s.apply(3, &token(1, Some(8.0), &[]));
    assert!(!s.builds[0].reported);
    assert_eq!(totals(&s).tokens, Some(1));
    assert_eq!(totals(&s).wall_ms, Some(8.0));
    assert!(totals(&s).parts.is_empty());
}

#[test]
fn strip_and_history_keep_the_newest_and_count_what_fell_out() {
    let mut s = State::default();
    for n in 1..=135 {
        s.apply(n, &token(n, Some(1.0), &[]));
    }
    assert_eq!(s.strip.len(), STRIP_LEN);
    assert_eq!(s.strip.front().expect("front").n, 16);
    assert_eq!(s.strip.back().expect("back").n, 135);

    for i in 1..=10_005u64 {
        let point = Point {
            step: Some(i),
            loss: Some(1.0),
            lr: None,
            grad_norm: None,
        };
        s.apply(
            135 + i,
            &Event::Point {
                run: "r1".into(),
                point,
            },
        );
    }
    let (run, history) = &s.runs[0];
    assert_eq!((run.run.as_str(), run.name.as_str()), ("r1", "r1"));
    assert_eq!(history.points.len(), HISTORY_LEN);
    assert_eq!(history.dropped, 5);
    assert_eq!(history.points.front().expect("oldest").step, Some(6));
    assert_eq!(history.points.back().expect("newest").step, Some(10_005));
}
