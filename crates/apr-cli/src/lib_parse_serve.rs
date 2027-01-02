
    /// Test Serve Plan command with local file path
    #[test]
    fn test_parse_serve_plan_local() {
        let args = vec!["apr", "serve", "plan", "model.gguf"];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Serve {
                command:
                    ServeCommands::Plan {
                        ref model,
                        gpu,
                        batch_size,
                        seq_len,
                        ref format,
                        ref quant,
                    },
            } => {
                assert_eq!(model, "model.gguf");
                assert!(!gpu);
                assert_eq!(batch_size, 1);
                assert_eq!(seq_len, 4096);
                assert_eq!(format, "text");
                assert!(quant.is_none());
            }
            _ => panic!("Expected Serve Plan command"),
        }
    }

    /// Test Serve Plan command with HuggingFace URL
    #[test]
    fn test_parse_serve_plan_hf_url() {
        let args = vec![
            "apr", "serve", "plan",
            "hf://Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
            "--gpu", "--quant", "Q4_K_M",
        ];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Serve {
                command:
                    ServeCommands::Plan {
                        ref model,
                        gpu,
                        batch_size,
                        seq_len,
                        ref format,
                        ref quant,
                    },
            } => {
                assert_eq!(model, "hf://Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF");
                assert!(gpu);
                assert_eq!(batch_size, 1);
                assert_eq!(seq_len, 4096);
                assert_eq!(format, "text");
                assert_eq!(quant.as_deref(), Some("Q4_K_M"));
            }
            _ => panic!("Expected Serve Plan command"),
        }
    }

    /// Test Serve Plan with JSON output and custom batch/seq
    #[test]
    fn test_parse_serve_plan_options() {
        let args = vec![
            "apr", "serve", "plan", "meta-llama/Llama-3.2-1B",
            "--gpu", "--batch-size", "4", "--seq-len", "2048",
            "--format", "json",
        ];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Serve {
                command:
                    ServeCommands::Plan {
                        ref model,
                        gpu,
                        batch_size,
                        seq_len,
                        ref format,
                        ref quant,
                    },
            } => {
                assert_eq!(model, "meta-llama/Llama-3.2-1B");
                assert!(gpu);
                assert_eq!(batch_size, 4);
                assert_eq!(seq_len, 2048);
                assert_eq!(format, "json");
                assert!(quant.is_none());
            }
            _ => panic!("Expected Serve Plan command"),
        }
    }

    /// Test Serve Run command defaults
    #[test]
    fn test_parse_serve_defaults() {
        let args = vec!["apr", "serve", "run", "model.apr"];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Serve {
                command:
                    ServeCommands::Run {
                        port,
                        ref host,
                        no_cors,
                        no_metrics,
                        no_gpu,
                        gpu,
                        batch,
                        trace,
                        ref trace_level,
                        profile,
                        ..
                    },
            } => {
                assert_eq!(port, 8080);
                assert_eq!(host, "127.0.0.1");
                assert!(!no_cors);
                assert!(!no_metrics);
                assert!(!no_gpu);
                assert!(!gpu);
                assert!(!batch);
                assert!(!trace);
                assert_eq!(trace_level, "basic");
                assert!(!profile);
            }
            _ => panic!("Expected Serve Run command"),
        }
    }

    /// Test Bench command defaults
    #[test]
    fn test_parse_bench_defaults() {
        let args = vec!["apr", "bench", "model.gguf"];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Extended(ExtendedCommands::Bench {
                warmup,
                iterations,
                max_tokens,
                prompt,
                fast,
                brick,
                no_gpu,
                ..
            }) => {
                assert_eq!(warmup, 3);
                assert_eq!(iterations, 5);
                assert_eq!(max_tokens, 32);
                assert!(prompt.is_none());
                assert!(!fast);
                assert!(brick.is_none());
                assert!(!no_gpu);
            }
            _ => panic!("Expected Bench command"),
        }
    }

    #[test]
    fn test_parse_bench_no_gpu() {
        let args = vec![
            "apr",
            "bench",
            "model.gguf",
            "--no-gpu",
            "--json",
            "--warmup",
            "3",
            "--iterations",
            "5",
            "--max-tokens",
            "64",
        ];
        let cli = parse_cli(args).expect("Failed to parse");
        assert!(cli.json);
        match *cli.command {
            Commands::Extended(ExtendedCommands::Bench {
                no_gpu,
                warmup,
                iterations,
                max_tokens,
                ..
            }) => {
                assert!(no_gpu);
                assert_eq!(warmup, 3);
                assert_eq!(iterations, 5);
                assert_eq!(max_tokens, 64);
            }
            _ => panic!("Expected Bench command"),
        }
    }

    /// Test Cbtop command defaults
    #[test]
    fn test_parse_cbtop_defaults() {
        let args = vec!["apr", "cbtop"];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Extended(ExtendedCommands::Cbtop {
                model,
                attach,
                model_path,
                headless,
                json,
                output,
                ci,
                throughput,
                brick_score,
                warmup,
                iterations,
                speculative,
                speculation_k,
                draft_model,
                concurrent,
                simulated,
            }) => {
                assert!(model.is_none());
                assert!(attach.is_none());
                assert!(model_path.is_none());
                assert!(!headless);
                assert!(!json);
                assert!(output.is_none());
                assert!(!ci);
                assert!(throughput.is_none());
                assert!(brick_score.is_none());
                assert_eq!(warmup, 10);
                assert_eq!(iterations, 100);
                assert!(!speculative);
                assert_eq!(speculation_k, 4);
                assert!(draft_model.is_none());
                assert_eq!(concurrent, 1);
                assert!(!simulated);
            }
            _ => panic!("Expected Cbtop command"),
        }
    }

    /// Test Profile command defaults
    #[test]
    fn test_parse_profile_defaults() {
        let args = vec!["apr", "profile", "model.apr"];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Extended(ExtendedCommands::Profile {
                granular,
                format,
                focus,
                detect_naive,
                threshold,
                compare_hf,
                energy,
                perf_grade,
                callgraph,
                fail_on_naive,
                output,
                ci,
                assert_throughput,
                assert_p99,
                assert_p50,
                warmup,
                measure,
                ..
            }) => {
                assert!(!granular);
                assert_eq!(format, "human");
                assert!(focus.is_none());
                assert!(!detect_naive);
                assert!((threshold - 10.0).abs() < f64::EPSILON);
                assert!(compare_hf.is_none());
                assert!(!energy);
                assert!(!perf_grade);
                assert!(!callgraph);
                assert!(!fail_on_naive);
                assert!(output.is_none());
                assert!(!ci);
                assert!(assert_throughput.is_none());
                assert!(assert_p99.is_none());
                assert!(assert_p50.is_none());
                assert_eq!(warmup, 3);
                assert_eq!(measure, 10);
            }
            _ => panic!("Expected Profile command"),
        }
    }

    /// Test Qa command defaults
    #[test]
    fn test_parse_qa_defaults() {
        let args = vec!["apr", "qa", "model.gguf"];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Extended(ExtendedCommands::Qa {
                assert_tps,
                assert_speedup,
                assert_gpu_speedup,
                skip_golden,
                skip_throughput,
                skip_ollama,
                skip_gpu_speedup,
                skip_contract,
                skip_format_parity,
                safetensors_path,
                iterations,
                warmup,
                max_tokens,
                json,
                verbose,
                ..
            }) => {
                assert!(assert_tps.is_none());
                assert!(assert_speedup.is_none());
                assert!(assert_gpu_speedup.is_none());
                assert!(!skip_golden);
                assert!(!skip_throughput);
                assert!(!skip_ollama);
                assert!(!skip_gpu_speedup);
                assert!(!skip_contract);
                assert!(!skip_format_parity);
                assert!(safetensors_path.is_none());
                assert_eq!(iterations, 10);
                assert_eq!(warmup, 3);
                assert_eq!(max_tokens, 32);
                assert!(!json);
                assert!(!verbose);
            }
            _ => panic!("Expected Qa command"),
        }
    }

    /// Test Chat command defaults
    #[test]
    fn test_parse_chat_defaults() {
        let args = vec!["apr", "chat", "model.gguf"];
        let cli = parse_cli(args).expect("Failed to parse");
        match *cli.command {
            Commands::Extended(ExtendedCommands::Chat {
                temperature,
                top_p,
                max_tokens,
                system,
                inspect,
                no_gpu,
                gpu,
                trace,
                trace_steps,
                trace_verbose,
                trace_output,
                trace_level,
                profile,
                ..
            }) => {
                assert!((temperature - 0.7).abs() < f32::EPSILON);
                assert!((top_p - 0.9).abs() < f32::EPSILON);
                assert_eq!(max_tokens, 512);
                assert!(system.is_none());
                assert!(!inspect);
                assert!(!no_gpu);
                assert!(!gpu);
                assert!(!trace);
                assert!(trace_steps.is_none());
                assert!(!trace_verbose);
                assert!(trace_output.is_none());
                assert_eq!(trace_level, "basic");
                assert!(!profile);
            }
            _ => panic!("Expected Chat command"),
        }
    }


    // ========================================================================
    // #2583: `apr serve run --backend` must validate like `apr run` / `apr chat`
    // ========================================================================

    /// FX-14: `apr serve run --api-key <KEY>` parses the explicit key, threads it through
    /// `build_serve_config` into `ServerConfig.api_key`, and rejects `--api-key ""` before model load.
    #[test]
    fn test_serve_run_parses_api_key_flag() {
        let cli = parse_cli(vec![
            "apr",
            "--verbose",
            "serve",
            "run",
            "model.gguf",
            "--api-key",
            "my-secret-key",
        ])
        .expect("`apr serve run --api-key <KEY>` must parse");
        let parsed_verbose = cli.verbose;
        // FX-14: `ServeCommands` Debug impl must redact `--api-key`.
        let dbg_out = format!("{cli:?}");
        assert!(
            !dbg_out.contains("my-secret-key"),
            "ServeCommands Debug leaked plaintext api_key: {dbg_out}"
        );
        assert!(
            dbg_out.contains("<redacted>"),
            "ServeCommands Debug missing <redacted> marker: {dbg_out}"
        );
        match *cli.command {
            Commands::Serve {
                command:
                    ServeCommands::Run {
                        port,
                        ref host,
                        no_cors,
                        no_metrics,
                        no_gpu,
                        gpu,
                        ref gpu_layers,
                        batch,
                        trace,
                        ref trace_level,
                        profile,
                        backend: BackendArg { ref backend },
                        ref otlp_endpoint,
                        context_length,
                        no_fp8_cache,
                        ollama_compat,
                        ref api_key,
                        ..
                    },
            } => {
                assert_eq!(api_key.as_deref(), Some("my-secret-key"));
                let cfg = crate::build_serve_config(
                    port,
                    host,
                    no_cors,
                    no_metrics,
                    no_gpu,
                    gpu,
                    &gpu_layers.as_deref().map(str::to_string),
                    batch,
                    trace,
                    trace_level,
                    profile,
                    parsed_verbose,
                    backend,
                    &otlp_endpoint.as_deref().map(str::to_string),
                    context_length,
                    no_fp8_cache,
                    ollama_compat,
                    api_key.as_deref(),
                )
                .expect("non-empty --api-key builds ServerConfig");
                assert_eq!(cfg.api_key.as_deref(), Some("my-secret-key"));
                assert_eq!(cfg.verbose, parsed_verbose);
            }
            _ => panic!("Expected Serve Run command"),
        }

        // Empty `--api-key ""` and whitespace-only `--api-key "   "` parsed directly from
        // argv and routed through the real `dispatch_serve_command -> dispatch_serve ->
        // build_serve_config` chain must fail closed with `InvalidInput` BEFORE `serve::run`
        // attempts model load.
        for bad_key in ["", "   ", "\t\n"] {
            let cli_empty = parse_cli(vec![
                "apr",
                "serve",
                "run",
                concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
                "--api-key",
                bad_key,
            ])
            .expect("clap accepts FreeText so dispatch_serve can fail closed");
            match cli_empty.command.as_ref() {
                Commands::Serve { command } => {
                    let err = crate::dispatch_serve_command(command, &cli_empty).expect_err(
                        "dispatch_serve_command must reject empty/whitespace --api-key before model load",
                    );
                    assert!(
                        matches!(err, crate::CliError::InvalidInput(ref msg) if msg.contains("--api-key must not be empty")),
                        "expected InvalidInput for bad_key={bad_key:?} before model load, got: {err:?}"
                    );
                }
                _ => panic!("Expected Serve Run command"),
            }
        }

        let cli_default = parse_cli(vec!["apr", "serve", "run", "model.gguf"])
            .expect("`apr serve run` without --api-key must parse");
        match *cli_default.command {
            Commands::Serve {
                command: ServeCommands::Run { ref api_key, .. },
            } => assert_eq!(api_key.as_deref(), None),
            _ => panic!("Expected Serve Run command"),
        }
    }

    /// #2583 falsifier: `apr serve run --backend nonsense` must be REJECTED and
    /// the error must name the valid values.
    ///
    /// Before the fix, `ServeCommands::Run::backend` was declared
    /// `#[arg(long, value_name = "BACKEND")]` with no `value_parser`
    /// (serve_commands.rs:73), so this parsed successfully, `ServerConfig.backend`
    /// carried `"nonsense"`, and the server started on whatever backend it would
    /// have chosen anyway. The identical typo on `apr run` / `apr chat` has been
    /// a hard parse error since PMAT-488.
    #[test]
    fn test_serve_run_rejects_unknown_backend_2583() {
        let err = parse_cli(vec![
            "apr",
            "serve",
            "run",
            "model.apr",
            "--backend",
            "nonsense",
        ])
        .expect_err("`apr serve run --backend nonsense` must NOT parse (#2583)");
        assert_eq!(
            err.kind(),
            clap::error::ErrorKind::InvalidValue,
            "unknown backend must be an InvalidValue parse error, got {:?}",
            err.kind()
        );
        let rendered = err.to_string();
        for value in crate::BACKEND_VALUES {
            assert!(
                rendered.contains(value),
                "error must name the valid backend `{value}`; got:\n{rendered}"
            );
        }
    }

    /// Every value in `BACKEND_VALUES` must still be accepted by `apr serve run`.
    /// A "validation" that rejected the *valid* values too would satisfy the
    /// rejection falsifier above while breaking every real invocation.
    #[test]
    fn test_serve_run_accepts_known_backends_2583() {
        for value in crate::BACKEND_VALUES {
            let cli = parse_cli(vec!["apr", "serve", "run", "model.apr", "--backend", value])
                .unwrap_or_else(|e| panic!("`apr serve run --backend {value}` must parse: {e}"));
            match *cli.command {
                Commands::Serve {
                    command: ServeCommands::Run { ref backend, .. },
                } => assert_eq!(backend.backend.as_deref(), Some(value)),
                _ => panic!("Expected Serve Run command"),
            }
        }
    }

    /// Regression guard for the two sites that already validated: sharing one
    /// declaration must not silently drop validation from `apr run` / `apr chat`.
    #[test]
    fn test_run_and_chat_still_reject_unknown_backend_2583() {
        for args in [
            vec!["apr", "run", "model.apr", "--backend", "nonsense"],
            vec!["apr", "chat", "model.apr", "--backend", "nonsense"],
        ] {
            let label = args[1];
            let err = match parse_cli(args.clone()) {
                Ok(_) => panic!("`apr {label} --backend nonsense` must NOT parse"),
                Err(e) => e,
            };
            assert_eq!(
                err.kind(),
                clap::error::ErrorKind::InvalidValue,
                "`apr {label} --backend nonsense` must be InvalidValue, got {:?}",
                err.kind()
            );
        }
    }

    /// #2583 invariant, asserted against the built command tree rather than the
    /// source text: every command that offers the inference `--backend` override
    /// must advertise the SAME fixed value set.
    ///
    /// `apr serve run` advertised none, which is how it accepted anything.
    #[test]
    fn test_backend_possible_values_identical_across_commands_2583() {
        use clap::CommandFactory;

        // Same 16 MB stack as `parse_cli`: building the command tree for the
        // full subcommand set blows the default test-thread stack in debug.
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                let root = crate::Cli::command();
                let possible_values = |path: &[&str]| -> Vec<String> {
                    let mut cmd = root.clone();
                    for name in path {
                        cmd = cmd
                            .find_subcommand(name)
                            .unwrap_or_else(|| panic!("subcommand `{name}` not found"))
                            .clone();
                    }
                    let arg = cmd
                        .get_arguments()
                        .find(|a| a.get_id() == "backend")
                        .unwrap_or_else(|| {
                            panic!("`--backend` not found on `{}`", path.join(" "))
                        });
                    arg.get_possible_values()
                        .iter()
                        .map(|p| p.get_name().to_string())
                        .collect()
                };

                let expected: Vec<String> =
                    crate::BACKEND_VALUES.iter().map(|s| (*s).to_string()).collect();
                for path in [vec!["run"], vec!["chat"], vec!["serve", "run"]] {
                    assert_eq!(
                        possible_values(&path),
                        expected,
                        "`apr {}` must accept exactly {expected:?} for --backend (#2583)",
                        path.join(" ")
                    );
                }
            })
            .expect("spawn thread")
            .join()
            .expect("join thread");
    }

    /// #2583 anti-duplication ratchet.
    ///
    /// The defect was not "one site forgot a `value_parser`" — it was that the
    /// declaration is copied by hand, so every new consumer is one more chance
    /// to forget one. Two hand-written copies had already spawned a third,
    /// unvalidated site. The backend value list is now wired into clap in exactly
    /// one place (`BackendArg`); every consumer flattens it. This fails if a
    /// second hand-written wiring is added instead.
    ///
    /// Both needles are assembled with `concat!` so this file's own source text
    /// — doc comment, code and failure message alike — cannot match them. The
    /// first draft scanned for the literals and found itself three times.
    /// Every `.rs` file under `crates/apr-cli/src`, recursively.
    fn apr_cli_src_rs_files_2583() -> Vec<std::path::PathBuf> {
        let mut files = Vec::new();
        let mut stack = vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
        while let Some(dir) = stack.pop() {
            let entries = std::fs::read_dir(&dir)
                .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
            for entry in entries {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().and_then(std::ffi::OsStr::to_str) == Some("rs") {
                    files.push(path);
                }
            }
        }
        files
    }

    #[test]
    fn test_backend_value_parser_wired_exactly_once_2583() {
        let arg_attr = concat!("#[", "arg(");
        let wiring = concat!("value_parser", " = BACKEND_VALUES");
        let mut sites: Vec<String> = Vec::new();
        for path in apr_cli_src_rs_files_2583() {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let hits = text
                .lines()
                .enumerate()
                .filter(|(_, line)| line.contains(arg_attr) && line.contains(wiring));
            sites.extend(hits.map(|(i, _)| format!("{}:{}", path.display(), i + 1)));
        }
        assert_eq!(
            sites.len(),
            1,
            "`{wiring}` must appear in exactly one `{arg_attr}..)]` (the shared \
             `BackendArg`); every other command flattens it. Found {}: {sites:#?}",
            sites.len()
        );
    }

    // ========================================================================
    // #2583 follow-up: the ratchet above is blind to a backend flag that never
    // mentions `BACKEND_VALUES`. `apr finetune --gpu-backend` was exactly that
    // — a live, undisclosed instance of the same silent-wrong-backend defect,
    // one command over, that the source-text scan cannot see because it
    // legitimately carries a different value set.
    // ========================================================================

    /// Every backend-selecting flag in the whole built command tree, as
    /// `(path, arg-id, advertised values)`.
    ///
    /// The universe is the CLAP TREE, not a hand-written list of commands: a new
    /// subcommand adds itself here whether or not anyone remembers to. That is
    /// the property the source-text ratchet lacks.
    fn discover_backend_args_2583() -> Vec<(String, String, Vec<String>)> {
        use clap::CommandFactory;
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                let mut found = Vec::new();
                let mut stack = vec![(String::new(), crate::Cli::command())];
                while let Some((prefix, cmd)) = stack.pop() {
                    for arg in cmd.get_arguments() {
                        let id = arg.get_id().to_string();
                        if !id.contains("backend") {
                            continue;
                        }
                        let values: Vec<String> = arg
                            .get_possible_values()
                            .iter()
                            .map(|p| p.get_name().to_string())
                            .collect();
                        found.push((prefix.trim().to_string(), id, values));
                    }
                    for sub in cmd.get_subcommands() {
                        if sub.get_name() == "help" {
                            continue;
                        }
                        stack.push((format!("{prefix} {}", sub.get_name()), sub.clone()));
                    }
                }
                found.sort();
                found
            })
            .expect("spawn thread")
            .join()
            .expect("join thread")
    }

    /// #2583 universal ratchet: EVERY backend-selecting flag anywhere in the
    /// command tree must advertise a fixed value set to clap.
    ///
    /// This is the invariant the three inference sites share with
    /// `apr finetune --gpu-backend` and `apr distill --backend` even though the
    /// value sets differ, so it — unlike the `BACKEND_VALUES` source scan — can
    /// see all five. `apr finetune --gpu-backend` advertised `[]` on the branch
    /// that first fixed `apr serve run`.
    #[test]
    fn test_every_backend_arg_advertises_its_values_2583() {
        let unvalidated: Vec<String> = discover_backend_args_2583()
            .into_iter()
            .filter(|(_, _, values)| values.is_empty())
            .map(|(path, id, _)| format!("apr {path} --{}", id.replace('_', "-")))
            .collect();
        assert!(
            unvalidated.is_empty(),
            "these backend flags accept ANY string, so a typo silently selects the \
             default backend (#2583). Give each a `value_parser` naming its own \
             value set: {unvalidated:#?}"
        );
    }

    /// The discovered universe itself is pinned: a NEW backend flag must be an
    /// explicit decision (which value list?), not an inherited default.
    #[test]
    fn test_backend_arg_universe_is_pinned_2583() {
        // Discovered by the ratchet, NOT by grepping apr-cli: `cgp profile
        // compare` lives in `aprender-cgp` and `rag transcribe` names its own
        // three values. A source scan of this crate finds neither.
        let expected: Vec<(String, String, Vec<String>)> = [
            ("cgp profile compare", "backends", &cgp::cli::CGP_BACKEND_VALUES[..]),
            ("chat", "backend", &crate::BACKEND_VALUES[..]),
            ("distill", "backend", &crate::DISTILL_BACKEND_VALUES[..]),
            (
                "finetune",
                "gpu_backend",
                &crate::FINETUNE_GPU_BACKEND_VALUES[..],
            ),
            ("rag transcribe", "backend", &["cpu", "gpu", "cuda"][..]),
            ("run", "backend", &crate::BACKEND_VALUES[..]),
            ("serve run", "backend", &crate::BACKEND_VALUES[..]),
        ]
        .into_iter()
        .map(|(path, id, values)| {
            (
                path.to_string(),
                id.to_string(),
                values.iter().map(|s| (*s).to_string()).collect(),
            )
        })
        .collect();
        assert_eq!(
            discover_backend_args_2583(),
            expected,
            "the set of backend-selecting flags changed; pick this one's value list \
             deliberately and update the table (#2583)"
        );
    }

    /// #2583 falsifier for the surviving live instance: a typo'd
    /// `--gpu-backend` must be rejected, not routed to the `_ =>` ("auto") arm
    /// of `gpu_backend_notice`, where it is indistinguishable from the flag
    /// being omitted.
    #[cfg(feature = "training")]
    #[test]
    fn test_finetune_rejects_unknown_gpu_backend_2583() {
        let err = parse_cli(vec![
            "apr",
            "finetune",
            "model.apr",
            "--gpu-backend",
            "cudaa",
        ])
        .expect_err("`apr finetune --gpu-backend cudaa` must NOT parse (#2583)");
        assert_eq!(
            err.kind(),
            clap::error::ErrorKind::InvalidValue,
            "unknown gpu-backend must be an InvalidValue parse error, got {:?}",
            err.kind()
        );
        let rendered = err.to_string();
        for value in crate::FINETUNE_GPU_BACKEND_VALUES {
            assert!(
                rendered.contains(value),
                "error must name the valid backend `{value}`; got:\n{rendered}"
            );
        }
    }

    /// …and the valid values, including the `auto` default that is absent from
    /// `BACKEND_VALUES`, must still parse. An over-rejecting "fix" — e.g.
    /// reusing `BackendArg` here — satisfies the falsifier above while breaking
    /// every real `apr finetune` invocation.
    #[cfg(feature = "training")]
    #[test]
    fn test_finetune_accepts_its_own_gpu_backends_2583() {
        for value in crate::FINETUNE_GPU_BACKEND_VALUES {
            let cli = parse_cli(vec!["apr", "finetune", "model.apr", "--gpu-backend", value])
                .unwrap_or_else(|e| {
                    panic!("`apr finetune --gpu-backend {value}` must parse: {e}")
                });
            match *cli.command {
                Commands::ModelOps(ModelOpsCommands::Finetune {
                    ref gpu_backend, ..
                }) => assert_eq!(gpu_backend, value),
                _ => panic!("Expected Finetune command"),
            }
        }
        // The default must be a member of the set it is now validated against.
        let cli = parse_cli(vec!["apr", "finetune", "model.apr"]).expect("bare finetune parses");
        match *cli.command {
            Commands::ModelOps(ModelOpsCommands::Finetune {
                ref gpu_backend, ..
            }) => assert_eq!(gpu_backend, "auto"),
            _ => panic!("Expected Finetune command"),
        }
    }

    /// `apr finetune --recipe r.yaml` parses with no positional model (CRUX-001).
    #[cfg(feature = "training")]
    #[test]
    fn test_finetune_recipe_flag_parses_alone_and_with_run_flags() {
        let cli = parse_cli(vec![
            "apr", "finetune", "--recipe", "r.yaml", "--plan", "--vram", "8", "--model-size", "1B",
            "-o", "out",
        ])
        .expect("`apr finetune --recipe r.yaml --plan` must parse");
        match *cli.command {
            Commands::ModelOps(ModelOpsCommands::Finetune {
                ref recipe,
                ref file,
                plan,
                ..
            }) => {
                assert_eq!(
                    recipe.as_deref(),
                    Some(std::path::Path::new("r.yaml"))
                );
                assert!(file.is_none());
                assert!(plan);
            }
            _ => panic!("Expected Finetune command"),
        }
        let cli = parse_cli(vec!["apr", "finetune", "model.apr"]).expect("bare finetune parses");
        match *cli.command {
            Commands::ModelOps(ModelOpsCommands::Finetune { ref recipe, .. }) => {
                assert!(recipe.is_none());
            }
            _ => panic!("Expected Finetune command"),
        }
    }

    /// `--dry-run` is an alias of `--plan`: it parses to the same field, needs `--recipe` to mean
    /// anything and, through dispatch, plans a recipe whose files do not exist (PMAT-7240,
    /// FALSIFY-APR-RECIPE-008).
    #[cfg(feature = "training")]
    #[test]
    fn test_finetune_dry_run_is_the_plan_flag() {
        let cli = parse_cli(vec!["apr", "finetune", "--recipe", "r.yaml", "--dry-run"])
            .expect("--dry-run parses");
        match *cli.command {
            Commands::ModelOps(ModelOpsCommands::Finetune { plan, .. }) => assert!(plan),
            _ => panic!("Expected Finetune command"),
        }
        const EXAMPLE: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/recipes/tiny.yaml"
        );
        let cli = parse_cli(vec!["apr", "finetune", "--recipe", EXAMPLE, "--dry-run"])
            .expect("parses");
        dispatch_model_commands(&cli)
            .expect("finetune is a model command")
            .expect("dry run of the shipped example succeeds with no input file");
    }

    /// The flag reaches the recipe path through dispatch: the shipped example
    /// plans, a real run of it is refused by field for its absent files, a
    /// run flag is passed on, and every refusal is a validation error (exit 5),
    /// not a usage error.
    #[cfg(feature = "training")]
    #[test]
    fn test_finetune_recipe_dispatch_plans_the_example_and_refuses_with_exit_5() {
        const EXAMPLE: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/recipes/tiny.yaml"
        );
        let run = |args: Vec<&'static str>| {
            let cli = parse_cli(args).expect("parses");
            dispatch_model_commands(&cli).expect("finetune is a model command")
        };
        run(vec!["apr", "finetune", "--recipe", EXAMPLE, "--plan"])
            .expect("the shipped example must plan on a fresh checkout");

        let err = run(vec!["apr", "finetune", "--recipe", EXAMPLE]).expect_err("no input files");
        assert_eq!(err.exit_code(), std::process::ExitCode::from(5), "{err}");
        let msg = err.to_string();
        for field in ["`base`", "`data.train`", "`eval.heldout`"] {
            assert!(msg.contains(&format!("field {field}: no such file")), "{msg}");
        }

        let err = run(vec![
            "apr", "finetune", "--recipe", EXAMPLE, "--plan", "--model-size", "BOGUS",
        ])
        .expect_err("--model-size is passed on");
        assert!(err.to_string().contains("BOGUS"), "{err}");

        let err = run(vec![
            "apr", "finetune", "--recipe", "/nonexistent/apr-recipe.yaml", "--plan",
        ])
        .expect_err("absent recipe");
        assert_eq!(err.exit_code(), std::process::ExitCode::from(5), "{err}");
        assert!(err.to_string().contains("cannot read recipe"), "{err}");
    }

    /// Every flag in `FINETUNE_RECIPE_CARRIES` is refused beside `--recipe`
    /// (`--model-size` and `--output` are not in it: they are accepted and
    /// recorded as overrides). Every name in the list is exercised, so
    /// a renamed clap id (which clap would only catch at runtime) fails here.
    #[cfg(feature = "training")]
    #[test]
    fn test_finetune_recipe_conflicts_with_every_flag_it_carries() {
        let cases: [(&str, &[&str]); 31] = [
            ("file", &["model.apr"]),
            ("method", &["--method", "lora"]),
            ("preset", &["--preset", "qwen2.5-coder-7b"]),
            ("init_recipe", &["--init-recipe", "out.yaml"]),
            ("heldout", &["--heldout", "eval.jsonl"]),
            ("auto_split", &["--auto-split", "0.1"]),
            ("seed", &["--seed", "42"]),
            ("force", &["--force"]),
            ("lora_plus_ratio", &["--lora-plus-ratio", "16"]),
            ("neftune_alpha", &["--neftune-alpha", "5"]),
            ("loftq_bits", &["--loftq-bits", "4"]),
            ("rank", &["--rank", "8"]),
            ("lora_alpha", &["--lora-alpha", "8"]),
            ("lora_dropout", &["--lora-dropout", "0.05"]),
            ("target_modules", &["--target-modules", "q_proj,v_proj"]),
            ("data", &["--data", "d.jsonl"]),
            ("adapter", &["--adapter", "a"]),
            ("merge", &["--merge"]),
            ("epochs", &["--epochs", "2"]),
            ("learning_rate", &["--learning-rate", "0.001"]),
            ("task", &["--task", "classify"]),
            ("num_classes", &["--num-classes", "3"]),
            ("oversample", &["--oversample"]),
            ("max_seq_len", &["--max-seq-len", "64"]),
            ("adapters", &["--adapters", "d:c"]),
            ("adapters_config", &["--adapters-config", "a.toml"]),
            ("role", &["--role", "worker"]),
            ("bind", &["--bind", "0.0.0.0:1"]),
            ("coordinator", &["--coordinator", "h:1"]),
            ("expect_workers", &["--expect-workers", "2"]),
            ("quantize_nf4", &["--quantize-nf4"]),
        ];
        let ids: Vec<&str> = cases.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, crate::FINETUNE_RECIPE_CARRIES, "the table is the list");
        for (id, extra) in cases {
            let mut args = vec!["apr", "finetune", "--recipe", "r.yaml"];
            args.extend_from_slice(extra);
            let err = match parse_cli(args) {
                Ok(_) => panic!("`--recipe` with `{id}` must be refused"),
                Err(e) => e,
            };
            assert_eq!(
                err.kind(),
                clap::error::ErrorKind::ArgumentConflict,
                "{id}: {err}"
            );
        }
    }

    /// `apr distill --backend` — the earlier report called this the same defect
    /// class. Re-measured: it is NOT. `distill::run()` rejects an unknown value
    /// by name before any I/O (commands/distill.rs:464-503, covered by
    /// `distill_run_unknown_backend_errors`), so it never silently ran the
    /// default. What it lacked was clap-level advertisement, closed here.
    #[cfg(feature = "training")]
    #[test]
    fn test_distill_backend_values_2583() {
        for value in crate::DISTILL_BACKEND_VALUES {
            parse_cli(vec!["apr", "distill", "t.apr", "--backend", value])
                .unwrap_or_else(|e| panic!("`apr distill --backend {value}` must parse: {e}"));
        }
        let err = parse_cli(vec!["apr", "distill", "t.apr", "--backend", "cda"])
            .expect_err("`apr distill --backend cda` must NOT parse");
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidValue);
    }
