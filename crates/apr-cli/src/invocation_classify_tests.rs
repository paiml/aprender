use super::*;
use crate::surface;
use clap::Parser;

#[test]
fn classify_invocation_and_surface_agree_across_all_classes_and_enums() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let s = surface::emit();
            let cases: &[(&[&str], &str, InvocationClass)] = &[
                (&["apr", "list"], "list", InvocationClass::NoModel),
                (&["apr", "surface"], "surface", InvocationClass::NoModel),
                (
                    &["apr", "awq-lint", "--observation-file", "a.json"],
                    "awq-lint",
                    InvocationClass::NoModel,
                ),
                (
                    &["apr", "mcp"],
                    "mcp",
                    InvocationClass::ModelExecute(VerbCapability::Supported),
                ),
                (
                    &["apr", "run", "m.gguf"],
                    "run",
                    InvocationClass::ModelExecute(VerbCapability::Supported),
                ),
                (
                    &["apr", "chat", "m.gguf"],
                    "chat",
                    InvocationClass::ModelExecute(VerbCapability::Supported),
                ),
                (
                    &["apr", "bench", "m.gguf"],
                    "bench",
                    InvocationClass::ModelExecute(VerbCapability::Supported),
                ),
                (
                    &["apr", "trace", "m.gguf"],
                    "trace",
                    InvocationClass::ModelExecute(VerbCapability::Supported),
                ),
                (
                    &["apr", "showcase"],
                    "showcase",
                    InvocationClass::ModelExecute(VerbCapability::Supported),
                ),
                (
                    &["apr", "finetune", "m.gguf"],
                    "finetune",
                    InvocationClass::ModelExecute(VerbCapability::Supported),
                ),
                (
                    &["apr", "inspect", "m.gguf"],
                    "inspect",
                    InvocationClass::ModelInspect,
                ),
                (
                    &["apr", "rm", "m.gguf"],
                    "rm",
                    InvocationClass::ModelInspect,
                ),
                (
                    &["apr", "oracle", "m.gguf"],
                    "oracle",
                    InvocationClass::ModelInspect,
                ),
                (
                    &["apr", "publish", "dir", "org/repo"],
                    "publish",
                    InvocationClass::ModelInspect,
                ),
                (
                    &[
                        "apr",
                        "quant-preservation-lint",
                        "--reference",
                        "r.gguf",
                        "--requant",
                        "q.gguf",
                    ],
                    "quant-preservation-lint",
                    InvocationClass::ModelInspect,
                ),
                (
                    &["apr", "embed", "m.gguf"],
                    "embed",
                    InvocationClass::ModelExecute(VerbCapability::RefusedByKind),
                ),
                (
                    &["apr", "rerank", "m.gguf"],
                    "rerank",
                    InvocationClass::ModelExecute(VerbCapability::RefusedByKind),
                ),
                (
                    &["apr", "tune", "m.gguf"],
                    "tune",
                    InvocationClass::ModelExecute(VerbCapability::PlannerOnly),
                ),
                (
                    &["apr", "prune", "m.gguf", "-o", "out.apr"],
                    "prune",
                    InvocationClass::ModelExecute(VerbCapability::PlannerOnly),
                ),
                (
                    &["apr", "distill", "m.gguf"],
                    "distill",
                    InvocationClass::ModelExecute(VerbCapability::PlannerOnly),
                ),
            ];
            for (argv, key, expected) in cases {
                let cli = crate::Cli::try_parse_from(*argv).expect(key);
                let got = classify_invocation(&cli.command);
                assert_eq!(got, *expected, "classify_invocation mismatch for {key}");
                let entry = s.command(&[key]).expect(key);
                assert_eq!(
                    entry.invocation_class,
                    got.as_str(),
                    "surface class mismatch for {key}"
                );
                assert_eq!(
                    entry.capability,
                    got.capability().as_str(),
                    "surface cap mismatch for {key}"
                );
            }
        })
        .expect("spawn thread")
        .join()
        .expect("join thread");
}

#[test]
fn surface_v12_emits_classification_pins_resident_and_forbids_nomodel_for_all_model_args() {
    let s = surface::emit();
    assert_eq!(s.schema, "apr-cli-surface/v1.2");

    // Check EVERY command (including foreign mounts!) carrying a model-role arg
    for cmd in &s.commands {
        let has_model = cmd.args.iter().any(|a| a.role == "model");
        if has_model {
            assert_ne!(
                cmd.invocation_class, "NoModel",
                "command '{}' (foreign={}) accepts a model arg but was classified as NoModel",
                cmd.key, cmd.foreign
            );
        }
    }

    // Pin ALL 5 resident-endpoint verbs
    for v in ["chat", "code", "mcp", "run", "bench"] {
        let e = s.command(&[v]).expect(v);
        assert!(
            e.supports_resident_endpoint,
            "{v} must support resident endpoint"
        );
        assert_eq!(e.invocation_class, "ModelExecute");
        assert_eq!(e.capability, "SUPPORTED");
    }

    // Pin non-resident verbs
    for v in [
        "embed", "rerank", "tune", "prune", "distill", "inspect", "list", "serve",
    ] {
        let e = s.command(&[v]).expect(v);
        assert!(
            !e.supports_resident_endpoint,
            "{v} must not advertise resident attach"
        );
    }

    // Pin foreign with/without model arg directly
    assert_eq!(
        classify_surface_command(&["rag".into(), "transcribe".into()], true, true),
        (InvocationClass::ModelInspect, false)
    );
    assert_eq!(
        classify_surface_command(&["rag".into(), "status".into()], true, false),
        (InvocationClass::NoModel, false)
    );

    // Exhaustive leaf-walk over ALL non-foreign top-level leaves in surface::emit()
    let non_foreign_tops: std::collections::BTreeSet<&str> = s
        .commands
        .iter()
        .filter(|c| !c.foreign)
        .filter_map(|c| c.path.first().map(String::as_str))
        .collect();
    assert!(
        non_foreign_tops.len() >= 70,
        "expected >= 70 non-foreign top-level verbs"
    );
    for top in non_foreign_tops {
        let (cls, _) = classify_surface_command(&[top.to_string()], false, false);
        assert!(
            matches!(
                cls,
                InvocationClass::NoModel
                    | InvocationClass::ModelInspect
                    | InvocationClass::ModelExecute(_)
            ),
            "unclassified top verb: {top}"
        );
    }

    // Pin dispatch.rs:8-12 live verbose wiring (classify_invocation output is read, never discarded)
    let dispatch_src = include_str!("dispatch.rs");
    assert!(
        dispatch_src.contains(
            "let inv = crate::invocation_classify::classify_invocation(cli.command.as_ref());"
        ) && dispatch_src.contains("if cli.verbose")
            && dispatch_src.contains("[apr] dispatch class="),
        "dispatch.rs must wire classify_invocation into the verbose diagnostic line"
    );
}
