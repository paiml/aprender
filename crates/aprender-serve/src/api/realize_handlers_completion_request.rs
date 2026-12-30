
    #[test]
    fn test_completion_request_full() {
        let request = CompletionRequest {
            stream: false,
            n: crate::api::ChoiceCount::ONE,
            model: "llama2".to_string(),
            prompt: "Once upon a time".to_string(),
            max_tokens: Some(100),
            temperature: Some(0.7),
            top_p: Some(0.9),
            stop: Some(vec!["\n".to_string(), "END".to_string()]),
            echo: false,
            logprobs: None,
            seed: None,
            user: None,
            stream_options: None,
        };
        let json = serde_json::to_string(&request).expect("serialize");
        assert!(json.contains("llama2"));
        assert!(json.contains("Once upon a time"));
        assert!(json.contains("100"));
        assert!(json.contains("0.7"));
        assert!(json.contains("0.9"));
        assert!(json.contains("END"));
    }

    #[test]
    fn test_completion_request_optional_fields_skipped() {
        let request = CompletionRequest {
            stream: false,
            n: crate::api::ChoiceCount::ONE,
            model: "test".to_string(),
            prompt: "hi".to_string(),
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            echo: false,
            logprobs: None,
            seed: None,
            user: None,
            stream_options: None,
        };
        let json = serde_json::to_string(&request).expect("serialize");
        assert!(!json.contains("max_tokens"));
        assert!(!json.contains("temperature"));
        assert!(!json.contains("top_p"));
        assert!(!json.contains("stop"));
    }

    #[test]
    fn test_completion_request_debug() {
        let request = CompletionRequest {
            stream: false,
            n: crate::api::ChoiceCount::ONE,
            model: "debug_test".to_string(),
            prompt: "test".to_string(),
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            echo: false,
            logprobs: None,
            seed: None,
            user: None,
            stream_options: None,
        };
        let debug = format!("{:?}", request);
        assert!(debug.contains("CompletionRequest"));
        assert!(debug.contains("debug_test"));
    }

    #[test]
    fn test_completion_request_clone() {
        let request = CompletionRequest {
            stream: false,
            n: crate::api::ChoiceCount::ONE,
            model: "test".to_string(),
            prompt: "hello".to_string(),
            max_tokens: Some(50),
            temperature: Some(0.5),
            top_p: None,
            stop: None,
            echo: false,
            logprobs: None,
            seed: None,
            user: None,
            stream_options: None,
        };
        let cloned = request.clone();
        assert_eq!(cloned.model, "test");
        assert_eq!(cloned.prompt, "hello");
        assert_eq!(cloned.max_tokens, Some(50));
    }

    // =========================================================================
    // CompletionResponse serialization/deserialization
    // =========================================================================

    #[test]
    fn test_completion_response_basic() {
        let response = CompletionResponse {
            used_gpu: None,
            id: "cmpl-123".to_string(),
            object: "text_completion".to_string(),
            created: 1234567890,
            model: "llama2".to_string(),
            choices: vec![CompletionChoice {
                text: "generated text".to_string(),
                index: 0,
                logprobs: None,
                finish_reason: "stop".to_string(),
            }],
            usage: Usage {
                prompt_tokens: 5,
                completion_tokens: 10,
                total_tokens: 15,
            },
        };
        assert_eq!(response.choices.len(), 1);
        assert_eq!(response.choices[0].text, "generated text");
        assert_eq!(response.usage.total_tokens, 15);
    }

    #[test]
    fn test_completion_response_serialization() {
        let response = CompletionResponse {
            used_gpu: None,
            id: "cmpl-test".to_string(),
            object: "text_completion".to_string(),
            created: 1000,
            model: "test".to_string(),
            choices: vec![CompletionChoice {
                text: "output".to_string(),
                index: 0,
                logprobs: None,
                finish_reason: "length".to_string(),
            }],
            usage: Usage {
                prompt_tokens: 3,
                completion_tokens: 7,
                total_tokens: 10,
            },
        };
        let json = serde_json::to_string(&response).expect("serialize");
        assert!(json.contains("text_completion"));
        assert!(json.contains("output"));
        assert!(json.contains("length"));
    }

    #[test]
    fn test_completion_response_clone() {
        let response = CompletionResponse {
            used_gpu: None,
            id: "test".to_string(),
            object: "text_completion".to_string(),
            created: 0,
            model: "m".to_string(),
            choices: vec![],
            usage: Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
        };
        let cloned = response.clone();
        assert_eq!(cloned.id, "test");
    }

    #[test]
    fn test_completion_response_debug() {
        let response = CompletionResponse {
            used_gpu: None,
            id: "debug-id".to_string(),
            object: "text_completion".to_string(),
            created: 0,
            model: "m".to_string(),
            choices: vec![],
            usage: Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
        };
        let debug = format!("{:?}", response);
        assert!(debug.contains("CompletionResponse"));
        assert!(debug.contains("debug-id"));
    }

    // =========================================================================
    // CompletionChoice
    // =========================================================================

    #[test]
    fn test_completion_choice_with_logprobs() {
        let choice = CompletionChoice {
            text: "hello".to_string(),
            index: 0,
            logprobs: Some(serde_json::json!({"tokens": ["hello"], "token_logprobs": [-0.5]})),
            finish_reason: "stop".to_string(),
        };
        assert!(choice.logprobs.is_some());
        let json = serde_json::to_string(&choice).expect("serialize");
        assert!(json.contains("logprobs"));
        assert!(json.contains("token_logprobs"));
    }

    #[test]
    fn test_completion_choice_no_logprobs() {
        let choice = CompletionChoice {
            text: "world".to_string(),
            index: 1,
            logprobs: None,
            finish_reason: "length".to_string(),
        };
        let json = serde_json::to_string(&choice).expect("serialize");
        assert!(!json.contains("logprobs"));
        assert!(json.contains("length"));
    }

    #[test]
    fn test_completion_choice_clone() {
        let choice = CompletionChoice {
            text: "test".to_string(),
            index: 0,
            logprobs: None,
            finish_reason: "stop".to_string(),
        };
        let cloned = choice.clone();
        assert_eq!(cloned.text, "test");
        assert_eq!(cloned.index, 0);
    }

    #[test]
    fn test_completion_choice_debug() {
        let choice = CompletionChoice {
            text: "debug".to_string(),
            index: 0,
            logprobs: None,
            finish_reason: "stop".to_string(),
        };
        let debug = format!("{:?}", choice);
        assert!(debug.contains("CompletionChoice"));
    }

    // =========================================================================
    // epoch_secs / epoch_millis
    // =========================================================================

    #[test]
    fn test_epoch_secs_returns_reasonable_value() {
        let secs = epoch_secs();
        // Should be after Jan 1, 2020 (1577836800)
        assert!(secs > 1_577_836_800);
    }

    #[test]
    fn test_epoch_millis_returns_reasonable_value() {
        let millis = epoch_millis();
        // Should be after Jan 1, 2020 in millis
        assert!(millis > 1_577_836_800_000);
    }

    #[test]
    fn test_epoch_millis_greater_than_secs() {
        let secs = epoch_secs() as u128;
        let millis = epoch_millis();
        assert!(millis >= secs * 1000);
        assert!(millis < (secs + 2) * 1000);
    }

    // =========================================================================
    // completion_resp helper
    // =========================================================================

    #[test]
    fn test_completion_resp_stop_reason() {
        let resp = completion_resp(
            "cmpl-test",
            "model-x".to_string(),
            "output text".to_string(),
            10,
            5,
            100, // max_tokens = 100, completion_tokens = 5 < 100 => "stop"
            None,
            None,
        );
        assert_eq!(resp.choices[0].finish_reason, "stop");
        assert_eq!(resp.usage.prompt_tokens, 10);
        assert_eq!(resp.usage.completion_tokens, 5);
        assert_eq!(resp.usage.total_tokens, 15);
        assert!(resp.id.starts_with("cmpl-test-"));
        assert_eq!(resp.model, "model-x");
        assert_eq!(resp.object, "text_completion");
    }

    #[test]
    fn test_completion_resp_length_reason() {
        let resp = completion_resp(
            "cmpl-len",
            "model-y".to_string(),
            "long output".to_string(),
            5,
            100,
            100, // max_tokens = 100, completion_tokens = 100 >= 100 => "length"
            None,
            None,
        );
        assert_eq!(resp.choices[0].finish_reason, "length");
    }

    #[test]
    fn test_completion_resp_length_reason_exceeds() {
        let resp = completion_resp(
            "cmpl",
            "m".to_string(),
            "text".to_string(),
            1,
            200,
            100, // completion_tokens = 200 > max_tokens = 100 => "length"
            None,
            None,
        );
        assert_eq!(resp.choices[0].finish_reason, "length");
    }

    #[test]
    fn test_completion_resp_zero_tokens() {
        let resp = completion_resp("cmpl", "m".to_string(), String::new(), 0, 0, 100, None, None);
        assert_eq!(resp.choices[0].finish_reason, "stop");
        assert_eq!(resp.usage.total_tokens, 0);
        assert!(resp.choices[0].text.is_empty());
    }

    #[test]
    fn test_completion_resp_single_choice() {
        let resp = completion_resp(
            "prefix",
            "model".to_string(),
            "text".to_string(),
            1,
            1,
            10,
            None,
            None,
        );
        assert_eq!(resp.choices.len(), 1);
        assert_eq!(resp.choices[0].index, 0);
        assert!(resp.choices[0].logprobs.is_none());
    }

    /// #2465(2): `completion_resp` is where stop sequences are applied for every
    /// `/v1/completions` backend. A stop that matches must truncate at its EARLIEST
    /// position AND report `finish_reason: "stop"` even at the token budget — the
    /// pre-fix builder ignored `stops` and answered `"length"` with the stop string
    /// still in the text.
    #[test]
    fn test_completion_resp_applies_stops_and_stop_beats_length() {
        let stops = vec!["-c".to_string(), "-b".to_string()];
        let resp = completion_resp(
            "cmpl",
            "m".to_string(),
            "a0-b0-c0".to_string(),
            1,
            100,
            100, // budget exhausted: without a stop match this would be "length"
            Some(&stops),
            None,
        );
        assert_eq!(resp.choices[0].text, "a0");
        assert_eq!(resp.choices[0].finish_reason, "stop");
    }

    // =========================================================================
    // EmbeddingRequest edge cases
    // =========================================================================

    #[test]
    fn test_embedding_request_empty_input() {
        // A single empty string is still ONE input (len 1); round-trips as a JSON string.
        let request = EmbeddingRequest {
            dimensions: None,
            input: String::new().into(),
            model: None,
        };
        let json = serde_json::to_string(&request).expect("serialize");
        let parsed: EmbeddingRequest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed.input.len(), 1);
    }

    #[test]
    fn test_embedding_request_long_input() {
        // input.len() is the NUMBER OF INPUTS (OpenAI semantics), not the char count.
        let request = EmbeddingRequest {
            dimensions: None,
            input: "word ".repeat(1000).into(),
            model: Some("ada".to_string()),
        };
        assert_eq!(request.input.len(), 1);
    }

    #[test]
    fn test_embedding_request_debug() {
        let request = EmbeddingRequest {
            dimensions: None,
            input: "test".to_string().into(),
            model: None,
        };
        let debug = format!("{:?}", request);
        assert!(debug.contains("EmbeddingRequest"));
    }

    #[test]
    fn test_embedding_request_clone() {
        use crate::api::realize_handlers::EmbeddingInput;
        let request = EmbeddingRequest {
            dimensions: None,
            input: "clone test".to_string().into(),
            model: Some("model-a".to_string()),
        };
        let cloned = request.clone();
        assert_eq!(cloned.input, EmbeddingInput::Single("clone test".to_string()));
        assert_eq!(cloned.model, Some("model-a".to_string()));
    }

    // =========================================================================
    // PMAT-802 FALSIFIER: OpenAI `/v1/embeddings` accepts `input` as a single
    // string OR an array of strings. Before the fix, `input` was typed `String`,
    // so an array request was rejected at deserialization (4xx) — every OpenAI SDK
    // that batches embeddings failed against this server. These tests pin the
    // string-or-array contract and the untagged serialization shape.
    // =========================================================================

    #[test]
    fn test_embedding_request_accepts_batch_array_input() {
        use crate::api::realize_handlers::EmbeddingInput;
        // FALSIFIER: this JSON array body MUST deserialize. Pre-fix (`input: String`)
        // this returned a serde error, not a request.
        let json = r#"{"input":["alpha","beta","gamma"],"model":"m"}"#;
        let req: EmbeddingRequest =
            serde_json::from_str(json).expect("array input must deserialize (OpenAI contract)");
        assert_eq!(
            req.input,
            EmbeddingInput::Batch(vec![
                "alpha".to_string(),
                "beta".to_string(),
                "gamma".to_string(),
            ])
        );
        assert_eq!(req.input.len(), 3);
        // Index order is preserved by `iter()` (so response data[i].index == i).
        let collected: Vec<&str> = req.input.iter().collect();
        assert_eq!(collected, vec!["alpha", "beta", "gamma"]);
    }

    #[test]
    fn test_embedding_request_still_accepts_single_string() {
        use crate::api::realize_handlers::EmbeddingInput;
        // Backward compatibility: the single-string form is unchanged.
        let json = r#"{"input":"just one"}"#;
        let req: EmbeddingRequest =
            serde_json::from_str(json).expect("string input must still deserialize");
        assert_eq!(req.input, EmbeddingInput::Single("just one".to_string()));
        assert_eq!(req.input.len(), 1);
    }

    #[test]
    fn test_embedding_input_untagged_serialize_roundtrip() {
        use crate::api::realize_handlers::EmbeddingInput;
        // Single serializes as a bare JSON string; batch as a JSON array (untagged).
        let single = EmbeddingInput::Single("x".to_string());
        assert_eq!(serde_json::to_string(&single).expect("ser"), r#""x""#);
        let batch = EmbeddingInput::Batch(vec!["a".to_string(), "b".to_string()]);
        assert_eq!(serde_json::to_string(&batch).expect("ser"), r#"["a","b"]"#);
        // Round-trip both forms.
        for v in [single, batch] {
            let j = serde_json::to_string(&v).expect("ser");
            let back: EmbeddingInput = serde_json::from_str(&j).expect("de");
            assert_eq!(v, back);
        }
    }

    // =========================================================================
    // ReloadRequest/Response deserialization edge cases
    // =========================================================================

    #[test]
    fn test_reload_request_deserialization_empty_json() {
        let json = "{}";
        let request: ReloadRequest = serde_json::from_str(json).expect("deserialize");
        assert!(request.model.is_none());
        assert!(request.path.is_none());
    }

    #[test]
    fn test_reload_request_full_deserialization() {
        let json = r#"{"model": "llama3", "path": "/models/llama3.gguf"}"#;
        let request: ReloadRequest = serde_json::from_str(json).expect("deserialize");
        assert_eq!(request.model, Some("llama3".to_string()));
        assert_eq!(request.path, Some("/models/llama3.gguf".to_string()));
    }

    #[test]
    fn test_reload_response_deserialization() {
        let json = r#"{"success": true, "message": "OK", "reload_time_ms": 42}"#;
        let response: ReloadResponse = serde_json::from_str(json).expect("deserialize");
        assert!(response.success);
        assert_eq!(response.message, "OK");
        assert_eq!(response.reload_time_ms, 42);
    }

    #[test]
    fn test_reload_request_debug() {
        let request = ReloadRequest {
            model: Some("test".to_string()),
            path: Some("/path".to_string()),
        };
        let debug = format!("{:?}", request);
        assert!(debug.contains("ReloadRequest"));
    }

    // =========================================================================
    // ModelMetadataResponse edge cases
    // =========================================================================

    #[test]
    fn test_model_metadata_response_deserialization() {
        let json = r#"{"id":"m1","name":"Model 1","format":"GGUF","size_bytes":100,"context_length":4096,"loaded":true}"#;
        let response: ModelMetadataResponse = serde_json::from_str(json).expect("deserialize");
        assert_eq!(response.id, "m1");
        assert_eq!(response.name, "Model 1");
        assert!(response.loaded);
        assert!(response.quantization.is_none());
        assert!(response.lineage.is_none());
    }

    #[test]
    fn test_model_metadata_response_debug() {
        let response = ModelMetadataResponse {
            id: "debug".to_string(),
            name: "Debug Model".to_string(),
            format: Some("APR".to_string()),
            size_bytes: Some(0),
            quantization: None,
            context_length: Some(2048),
            model_max_context_length: None,
            architecture: None,
            lineage: None,
            loaded: false,
        };
        let debug = format!("{:?}", response);
        assert!(debug.contains("ModelMetadataResponse"));
    }

    #[test]
    fn test_model_metadata_response_clone() {
        let response = ModelMetadataResponse {
            id: "c".to_string(),
            name: "Clone".to_string(),
            format: Some("GGUF".to_string()),
            size_bytes: Some(42),
            quantization: Some("Q4_K_M".to_string()),
            context_length: Some(4096),
            model_max_context_length: None,
            architecture: None,
            lineage: None,
            loaded: true,
        };
        let cloned = response.clone();
        assert_eq!(cloned.id, "c");
        assert_eq!(cloned.quantization, Some("Q4_K_M".to_string()));
    }
