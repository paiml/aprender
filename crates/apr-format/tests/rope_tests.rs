#![allow(clippy::expect_used, clippy::panic)]

use apr_format::rope::{
    infer_rope_type, known_rope_type, parse_json_rope_type, resolve_apr_rope_type,
    validate_rope_type, NEOX_ARCHITECTURES, ROPE_TYPE_NEOX, ROPE_TYPE_NORM,
};

#[test]
fn neox_and_llama_mistral_match_known_and_inferred() {
    for &arch in NEOX_ARCHITECTURES {
        assert_eq!(
            known_rope_type(arch),
            Some(ROPE_TYPE_NEOX),
            "NEOX arch '{arch}' must be known as NEOX (2)"
        );
        assert_eq!(
            infer_rope_type(arch),
            ROPE_TYPE_NEOX,
            "NEOX arch '{arch}' must infer NEOX (2)"
        );
        let upper = arch.to_uppercase();
        assert_eq!(
            known_rope_type(&upper),
            Some(ROPE_TYPE_NEOX),
            "case-insensitive NEOX match failed for '{upper}'"
        );
        let variant = format!("{arch}-7b");
        assert_eq!(
            known_rope_type(&variant),
            Some(ROPE_TYPE_NEOX),
            "substring NEOX match failed for '{variant}'"
        );
    }

    for arch in [
        "llama",
        "LlamaForCausalLM",
        "mistral",
        "MistralForCausalLM",
        "mixtral",
        "gpt2",
        "starcoder",
        "yi",
    ] {
        assert_eq!(
            known_rope_type(arch),
            Some(ROPE_TYPE_NORM),
            "NORM arch '{arch}' must be known as NORM (0)"
        );
        assert_eq!(infer_rope_type(arch), ROPE_TYPE_NORM);
    }
}

#[test]
fn unknown_architecture_returns_none_and_loader_defaults_to_norm() {
    for unknown in [
        "custom_unknown_arch",
        "unknown",
        "",
        "my_yi_model",
        "variant5",
        "optima",
        "prompt_model",
    ] {
        assert_eq!(
            known_rope_type(unknown),
            None,
            "unknown arch '{unknown}' must return None (never silently 0)"
        );
        assert_eq!(
            infer_rope_type(unknown),
            ROPE_TYPE_NORM,
            "loader inference for unknown arch '{unknown}' must default to NORM (0)"
        );
    }
}

#[test]
fn validate_rope_type_accepts_0_and_2_and_refuses_1_and_7() {
    assert_eq!(validate_rope_type(ROPE_TYPE_NORM), Ok(ROPE_TYPE_NORM));
    assert_eq!(validate_rope_type(ROPE_TYPE_NEOX), Ok(ROPE_TYPE_NEOX));

    for bad in [1u32, 7, 3, 99, u32::MAX] {
        let err = validate_rope_type(bad).expect_err("invalid rope_type must be refused");
        assert!(
            err.contains("rope_type") && err.contains(&bad.to_string()),
            "error must name 'rope_type' and value {bad}, got: {err}"
        );
    }
}

#[test]
fn resolve_apr_rope_type_overrides_legacy_zero_for_neox_and_refuses_invalid() {
    for &arch in NEOX_ARCHITECTURES {
        assert_eq!(
            resolve_apr_rope_type(Some(ROPE_TYPE_NORM), Some(arch)),
            Ok(ROPE_TYPE_NEOX),
            "legacy stored 0 on NEOX arch '{arch}' must resolve to NEOX (2)"
        );
        assert_eq!(
            resolve_apr_rope_type(None, Some(arch)),
            Ok(ROPE_TYPE_NEOX),
            "omitted rope_type on NEOX arch '{arch}' must resolve to NEOX (2)"
        );
        assert_eq!(
            resolve_apr_rope_type(Some(ROPE_TYPE_NEOX), Some(arch)),
            Ok(ROPE_TYPE_NEOX)
        );
    }

    for arch in ["llama", "mistral", "custom_unknown_arch"] {
        assert_eq!(
            resolve_apr_rope_type(Some(ROPE_TYPE_NORM), Some(arch)),
            Ok(ROPE_TYPE_NORM)
        );
        assert_eq!(
            resolve_apr_rope_type(Some(ROPE_TYPE_NEOX), Some(arch)),
            Ok(ROPE_TYPE_NEOX),
            "explicit stored 2 on '{arch}' must be honored"
        );
        assert_eq!(resolve_apr_rope_type(None, Some(arch)), Ok(ROPE_TYPE_NORM));
    }

    for bad in [1u32, 7] {
        for arch in ["llama", "gemma2", "custom_unknown_arch"] {
            let err = resolve_apr_rope_type(Some(bad), Some(arch))
                .expect_err("invalid stored rope_type must be refused");
            assert!(
                err.contains("rope_type") && err.contains(&bad.to_string()),
                "error for arch '{arch}' bad={bad} must name rope_type and {bad}, got: {err}"
            );
        }
    }
}

#[test]
fn apr_v2_readers_and_metadata_refuse_invalid_rope_type_1_and_7() {
    use apr_format::v2::{AprV2Metadata, AprV2Reader, AprV2ReaderRef, AprV2Writer};

    for valid in [None, Some(ROPE_TYPE_NORM), Some(ROPE_TYPE_NEOX)] {
        let mut meta = AprV2Metadata::new("llama");
        meta.architecture = Some("llama".to_string());
        meta.rope_type = valid;
        let mut writer = AprV2Writer::new(meta);
        writer.add_f32_tensor("w", vec![2], &[1.0, 2.0]);
        let bytes = writer.write().expect("write valid apr");
        assert_eq!(
            AprV2Reader::from_bytes(&bytes)
                .expect("AprV2Reader accepts valid rope_type")
                .metadata()
                .rope_type,
            valid
        );
        assert_eq!(
            AprV2ReaderRef::from_bytes(&bytes)
                .expect("AprV2ReaderRef accepts valid rope_type")
                .metadata()
                .rope_type,
            valid
        );
    }

    for bad in [1u32, 7] {
        let mut meta = AprV2Metadata::new("llama");
        meta.architecture = Some("llama".to_string());
        meta.rope_type = Some(bad);
        let json = meta.to_json().expect("serialize metadata json");
        let err = AprV2Metadata::from_json(&json)
            .expect_err("AprV2Metadata::from_json must refuse invalid rope_type");
        let msg = err.to_string();
        assert!(
            msg.contains("rope_type") && msg.contains(&bad.to_string()),
            "AprV2Metadata::from_json error must name rope_type and {bad}, got: {msg}"
        );

        let mut writer = AprV2Writer::new(meta);
        writer.add_f32_tensor("w", vec![2], &[1.0, 2.0]);
        let bytes = writer.write().expect("write bad apr");

        let err = AprV2Reader::from_bytes(&bytes)
            .expect_err("AprV2Reader::from_bytes must refuse invalid rope_type");
        let msg = err.to_string();
        assert!(
            msg.contains("rope_type") && msg.contains(&bad.to_string()),
            "AprV2Reader error must name rope_type and {bad}, got: {msg}"
        );

        let err = AprV2ReaderRef::from_bytes(&bytes)
            .expect_err("AprV2ReaderRef::from_bytes must refuse invalid rope_type");
        let msg = err.to_string();
        assert!(
            msg.contains("rope_type") && msg.contains(&bad.to_string()),
            "AprV2ReaderRef error must name rope_type and {bad}, got: {msg}"
        );
    }
}

#[test]
fn phi_boundary_and_hyphenated_arch_variants() {
    for norm_arch in [
        "dolphin-llama3",
        "dolphin-mistral",
        "gpt-j",
        "gpt_j",
        "command-r",
        "command_r",
        "starcoder",
        "olmo",
        "internlm",
    ] {
        assert_eq!(
            known_rope_type(norm_arch),
            Some(ROPE_TYPE_NORM),
            "'{norm_arch}' must resolve to NORM (0), not NEOX"
        );
    }

    for unknown_arch in ["delphi", "delphi2", "delphi-3", "graphite", "sophia"] {
        assert_eq!(
            known_rope_type(unknown_arch),
            None,
            "'{unknown_arch}' must not match 'phi' substring; must be unknown (None)"
        );
    }

    for neox_arch in [
        "phi",
        "phi2",
        "phi3",
        "phi4",
        "phi-2",
        "phi-3.5",
        "PhiForCausalLM",
        "Phi3ForCausalLM",
        "microsoft-phi-3",
        "my_phi_model",
        "starcoder-2",
        "starcoder_2",
        "olmo-2",
        "olmo_2",
        "internlm-2",
        "internlm_2",
    ] {
        assert_eq!(
            known_rope_type(neox_arch),
            Some(ROPE_TYPE_NEOX),
            "'{neox_arch}' must resolve to NEOX (2)"
        );
    }
}

#[test]
fn parse_json_and_v2_metadata_refuse_non_u32_and_handle_text_config_rope_type() {
    use apr_format::v2::AprV2Metadata;

    for (label, val) in [
        ("neg1", serde_json::json!(-1)),
        ("str_neox", serde_json::json!("neox")),
        ("float", serde_json::json!(2.5)),
        ("overflow_u32", serde_json::json!(4_294_967_296u64)),
        ("bool", serde_json::json!(true)),
        ("array", serde_json::json!([])),
    ] {
        let doc = serde_json::json!({"architecture": "llama", "rope_type": val});
        let err = parse_json_rope_type(&doc)
            .expect_err("parse_json_rope_type must refuse non-u32 rope_type");
        assert!(
            err.contains("rope_type"),
            "{label}: parse_json_rope_type error must name rope_type, got: {err}"
        );

        let raw = serde_json::to_vec(&doc).expect("serialize json");
        let err = AprV2Metadata::from_json(&raw)
            .expect_err("AprV2Metadata::from_json must refuse non-u32 rope_type");
        let msg = err.to_string();
        assert!(
            msg.contains("rope_type"),
            "{label}: AprV2Metadata::from_json error must name rope_type, got: {msg}"
        );
    }

    // Invalid nested text_config.rope_type = 7 must be refused even when top-level is absent or 0.
    for doc in [
        serde_json::json!({"architecture": "llama", "text_config": {"rope_type": 7}}),
        serde_json::json!({"architecture": "llama", "rope_type": 0, "text_config": {"rope_type": 7}}),
    ] {
        let raw = serde_json::to_vec(&doc).expect("serialize");
        let err = AprV2Metadata::from_json(&raw)
            .expect_err("AprV2Metadata::from_json must refuse text_config.rope_type=7");
        let msg = err.to_string();
        assert!(
            msg.contains("rope_type") && msg.contains('7'),
            "expected rope_type=7 refusal, got: {msg}"
        );
    }

    // Valid nested text_config.rope_type = 2 populates meta.rope_type when top-level is absent.
    let doc = serde_json::json!({"architecture": "llama", "text_config": {"rope_type": 2}});
    let raw = serde_json::to_vec(&doc).expect("serialize");
    let meta = AprV2Metadata::from_json(&raw).expect("valid text_config.rope_type=2");
    assert_eq!(meta.rope_type, Some(ROPE_TYPE_NEOX));
}
