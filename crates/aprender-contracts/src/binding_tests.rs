    #[test]
    fn impl_status_display_round_trip() {
        let variants = [
            (ImplStatus::Implemented, "implemented"),
            (ImplStatus::Partial, "partial"),
            (ImplStatus::NotImplemented, "not_implemented"),
            (ImplStatus::Pending, "pending"),
        ];
        for (status, expected) in variants {
            let formatted = format!("{status}");
            assert_eq!(formatted, expected);
            assert_eq!(status.to_string(), expected);

            let parsed_direct: ImplStatus = serde_yaml::from_str(&formatted).unwrap();
            assert_eq!(parsed_direct, status);
            assert_eq!(parsed_direct.to_string(), expected);

            let yaml = format!(
                "version: \"1.0.0\"\ntarget_crate: test\nbindings:\n  - contract: c.yaml\n    equation: eq\n    status: {formatted}\n"
            );
            let reg = parse_binding_str(&yaml).unwrap();
            assert_eq!(reg.bindings[0].status, status);
            assert_eq!(reg.bindings[0].status.to_string(), formatted);
        }
    }

    #[test]
    fn parse_binding_str_defaults_and_round_trip() {
        let yaml = r#"
version: "2.0.0"
target_crate: aprender
"#;
        let reg = parse_binding_str(yaml).unwrap();
        assert_eq!(reg.version, "2.0.0");
        assert_eq!(reg.target_crate, "aprender");
        assert!(reg.critical_path.is_empty());
        assert!(reg.bindings.is_empty());

        let original = BindingRegistry {
            version: "1.2.3".into(),
            target_crate: "aprender".into(),
            critical_path: vec!["softmax".into(), "rmsnorm".into()],
            bindings: vec![
                KernelBinding {
                    contract: "softmax-kernel-v1.yaml".into(),
                    equation: "softmax".into(),
                    module_path: Some("aprender::nn::softmax".into()),
                    function: Some("softmax".into()),
                    signature: Some("fn softmax(x: &[f32]) -> Vec<f32>".into()),
                    status: ImplStatus::Pending,
                    notes: Some("scheduled".into()),
                    kernel: false,
                },
                KernelBinding {
                    contract: "softmax-kernel-v1.yaml".into(),
                    equation: "softmax".into(),
                    module_path: None,
                    function: Some("softmax_cuda".into()),
                    signature: None,
                    status: ImplStatus::Implemented,
                    notes: None,
                    kernel: true,
                },
            ],
        };

        let serialized = serde_yaml::to_string(&original).unwrap();
        assert!(serialized.contains("kernel: true"));
        let reparsed = parse_binding_str(&serialized).unwrap();
        assert_eq!(reparsed.version, original.version);
        assert_eq!(reparsed.target_crate, original.target_crate);
        assert_eq!(reparsed.critical_path, original.critical_path);
        assert_eq!(reparsed.bindings.len(), 2);
        assert!(!reparsed.bindings[0].kernel);
        assert_eq!(reparsed.bindings[0].status, ImplStatus::Pending);
        assert!(reparsed.bindings[1].kernel);
        assert_eq!(reparsed.bindings[1].status, ImplStatus::Implemented);
    }

    #[test]
    fn parse_binding_str_error_cases() {
        let invalid_inputs = [
            "",
            "# comment only\n   \n",
            "- just a list",
            "\"just a scalar\"",
            "target_crate: aprender\nbindings: []\n",
            "version: \"1.0.0\"\nbindings: []\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\nbindings: \"not-a-seq\"\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\ncritical_path: 42\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\nbindings:\n  - equation: eq\n    status: pending\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\nbindings:\n  - contract: c.yaml\n    status: pending\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\nbindings:\n  - contract: c.yaml\n    equation: eq\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\nbindings:\n  - contract: c.yaml\n    equation: eq\n    status: unknown_status\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\nbindings:\n  - contract: c.yaml\n    equation: eq\n    status: Implemented\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\nbindings:\n  - contract: c.yaml\n    equation: eq\n    status: null\n",
            "version: \"1.0.0\"\ntarget_crate: aprender\nbindings:\n  - contract: c.yaml\n    equation: eq\n    status: pending\n    kernel: \"yes\"\n",
        ];

        for input in invalid_inputs {
            let err = parse_binding_str(input)
                .expect_err(&format!("expected parse error for input: {input:?}"));
            assert!(
                matches!(err, ContractError::Yaml(_)),
                "expected ContractError::Yaml for {input:?}, got {err:?}"
            );
            assert!(err.to_string().contains("Failed to parse YAML"));
        }
    }

    #[test]
    fn normalize_contract_id_edge_cases() {
        assert_eq!(normalize_contract_id("foo-v1.yaml"), "foo-v1");
        assert_eq!(normalize_contract_id("foo-v1.yml"), "foo-v1");
        assert_eq!(normalize_contract_id("foo-v1"), "foo-v1");
        assert_eq!(normalize_contract_id("foo-v1.YAML"), "foo-v1.YAML");
        assert_eq!(normalize_contract_id("foo.yaml.yaml"), "foo.yaml");
        assert_eq!(normalize_contract_id(".yaml"), "");
        assert_eq!(normalize_contract_id(""), "");
    }

    #[test]
    fn bindings_for_and_find_binding_handle_normalization_and_kernel_flag() {
        let reg = BindingRegistry {
            version: "1.0.0".into(),
            target_crate: "aprender".into(),
            critical_path: vec![],
            bindings: vec![
                KernelBinding {
                    contract: "softmax-v1.yaml".into(),
                    equation: "softmax".into(),
                    module_path: None,
                    function: Some("softmax_kernel".into()),
                    signature: None,
                    status: ImplStatus::Implemented,
                    notes: None,
                    kernel: true,
                },
                KernelBinding {
                    contract: "softmax-v1.yml".into(),
                    equation: "softmax".into(),
                    module_path: Some("m".into()),
                    function: Some("softmax_cpu".into()),
                    signature: None,
                    status: ImplStatus::Implemented,
                    notes: None,
                    kernel: false,
                },
                KernelBinding {
                    contract: "only-kernel-v1.yaml".into(),
                    equation: "op".into(),
                    module_path: None,
                    function: Some("op_kernel".into()),
                    signature: None,
                    status: ImplStatus::Implemented,
                    notes: None,
                    kernel: true,
                },
            ],
        };

        assert_eq!(reg.bindings_for("softmax-v1").len(), 2);
        assert_eq!(reg.bindings_for("softmax-v1.yaml").len(), 2);
        assert!(reg.bindings_for("missing-v1").is_empty());

        let found = reg.find_binding("softmax-v1", "softmax").unwrap();
        assert!(!found.kernel);
        assert_eq!(found.function.as_deref(), Some("softmax_cpu"));

        assert!(reg.find_binding("only-kernel-v1.yml", "op").is_none());
        assert!(reg.find_binding("softmax-v1", "other_eq").is_none());
    }

    #[test]
    fn collect_and_extract_fn_names_edge_cases() {
        let missing = std::path::Path::new("/nonexistent/binding_test_dir");
        assert!(collect_fn_names(missing).is_empty());

        let dir = std::env::temp_dir().join(format!("bind_collect_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src/nested")).unwrap();
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::create_dir_all(dir.join(".lake")).unwrap();
        std::fs::create_dir_all(dir.join("node_modules")).unwrap();

        std::fs::write(
            dir.join("src/nested/mod.rs"),
            "pub(crate) fn alpha<T>() {} const fn beta() {} unsafe fn gamma() {}\nextern \"C\" fn delta() {}\nfn ",
        )
        .unwrap();
        std::fs::write(dir.join("src/readme.txt"), "fn ignored_non_rs() {}").unwrap();
        std::fs::write(dir.join("target/gen.rs"), "fn skip_target() {}").unwrap();
        std::fs::write(dir.join(".git/hook.rs"), "fn skip_git() {}").unwrap();
        std::fs::write(dir.join(".lake/build.rs"), "fn skip_lake() {}").unwrap();
        std::fs::write(dir.join("node_modules/x.rs"), "fn skip_nm() {}").unwrap();

        let names = collect_fn_names(&dir);
        assert!(names.contains("alpha"));
        assert!(names.contains("beta"));
        assert!(names.contains("gamma"));
        assert!(names.contains("delta"));
        assert!(!names.contains("ignored_non_rs"));
        assert!(!names.contains("skip_target"));
        assert!(!names.contains("skip_git"));
        assert!(!names.contains("skip_lake"));
        assert!(!names.contains("skip_nm"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verified_preserves_non_implemented_and_downgrades_missing_fn_field() {
        let dir = std::env::temp_dir().join(format!("bind_ver_edge_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let make = |eq: &str, function: Option<&str>, status: ImplStatus| KernelBinding {
            contract: "c-v1.yaml".into(),
            equation: eq.into(),
            module_path: None,
            function: function.map(str::to_string),
            signature: None,
            status,
            notes: None,
            kernel: false,
        };
        let reg = BindingRegistry {
            version: "1.0.0".into(),
            target_crate: "t".into(),
            critical_path: vec![],
            bindings: vec![
                make("no_fn", None, ImplStatus::Implemented),
                make("partial", Some("phantom"), ImplStatus::Partial),
                make("not_impl", None, ImplStatus::NotImplemented),
                make("pending", Some("phantom"), ImplStatus::Pending),
            ],
        };

        let verified = reg.verified(&dir);
        assert_eq!(verified.bindings[0].status, ImplStatus::NotImplemented);
        assert_eq!(verified.bindings[1].status, ImplStatus::Partial);
        assert_eq!(verified.bindings[2].status, ImplStatus::NotImplemented);
        assert_eq!(verified.bindings[3].status, ImplStatus::Pending);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_binding_registry_rules() {
        let empty_reg = BindingRegistry {
            version: "   ".into(),
            target_crate: "".into(),
            critical_path: vec![],
            bindings: vec![],
        };
        let rules: Vec<String> = validate_binding_registry(&empty_reg)
            .into_iter()
            .map(|v| v.rule)
            .collect();
        assert_eq!(rules, vec!["BINDING-001", "BINDING-002", "BINDING-003"]);

        let reg_with_bad_entries = BindingRegistry {
            version: "1.0.0".into(),
            target_crate: "aprender".into(),
            critical_path: vec![],
            bindings: vec![
                KernelBinding {
                    contract: "  ".into(),
                    equation: "".into(),
                    module_path: Some("m".into()),
                    function: None,
                    signature: None,
                    status: ImplStatus::Partial,
                    notes: Some("   ".into()),
                    kernel: false,
                },
                KernelBinding {
                    contract: "c-v1.yaml".into(),
                    equation: "eq".into(),
                    module_path: None,
                    function: None,
                    signature: None,
                    status: ImplStatus::Implemented,
                    notes: Some("discharged by guard script".into()),
                    kernel: false,
                },
                KernelBinding {
                    contract: "c-v1.yml".into(),
                    equation: "eq".into(),
                    module_path: None,
                    function: None,
                    signature: None,
                    status: ImplStatus::Pending,
                    notes: None,
                    kernel: false,
                },
                KernelBinding {
                    contract: "c-v1".into(),
                    equation: "eq".into(),
                    module_path: None,
                    function: None,
                    signature: None,
                    status: ImplStatus::NotImplemented,
                    notes: None,
                    kernel: true,
                },
            ],
        };

        let violations = validate_binding_registry(&reg_with_bad_entries);
        let violation_rules: Vec<&str> = violations.iter().map(|v| v.rule.as_str()).collect();
        assert_eq!(
            violation_rules,
            vec!["BINDING-004", "BINDING-004", "BINDING-005", "BINDING-006",]
        );
        assert_eq!(
            violations[2].location.as_deref(),
            Some("bindings[0].status")
        );
        assert_eq!(
            violations[3].location.as_deref(),
            Some("bindings[2].equation")
        );
    }
