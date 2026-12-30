// #3990 acceptance: the rendered prompt must EQUAL llama.cpp's /apply-template output, for
// (Qwen2.5, Qwen3, Qwen3.5) x (system-less, with system) x (thinking off, on).
//
// The oracle is llama.cpp @ df03399 (the tree the gguf-py decoder proofs used), run
// CPU-only; its prompts and token ids are committed in fixtures/chat_template_3990/, and
// the three templates were extracted verbatim from the GGUFs' tokenizer.chat_template.
#[cfg(test)]
mod official_chat_template_3990 {
    use super::*;

    const ORACLE: &str = include_str!("fixtures/chat_template_3990/llama_cpp_df03399.json");
    const QWEN25: &str = include_str!("fixtures/chat_template_3990/qwen25.jinja");
    const QWEN3: &str = include_str!("fixtures/chat_template_3990/qwen3.jinja");
    const QWEN35: &str = include_str!("fixtures/chat_template_3990/qwen35.jinja");
    /// TinyLlama uses BARE `{% %}` tags and appends `eos_token`. The Qwen templates use `-`
    /// whitespace control everywhere and never name bos/eos, so against them alone
    /// trim_blocks, lstrip_blocks and bos/eos passing were equivalent mutants (all survived).
    const TINYLLAMA: &str = include_str!("fixtures/chat_template_3990/tinyllama.jinja");

    fn template_for(model: &str) -> &'static str {
        match model {
            "qwen25" => QWEN25,
            "qwen3" => QWEN3,
            "qwen35" => QWEN35,
            "tinyllama" => TINYLLAMA,
            m => panic!("no fixture template for {m}"),
        }
    }

    fn cells() -> Vec<serde_json::Value> {
        let v: Vec<serde_json::Value> =
            serde_json::from_str(ORACLE).expect("oracle fixture parses");
        assert_eq!(
            v.len(),
            16,
            "the matrix is 4 models x 2 system x 2 thinking"
        );
        v
    }

    fn messages_of(cell: &serde_json::Value) -> Vec<ChatMessage> {
        cell["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .map(|m| ChatMessage::new(m["role"].as_str().unwrap(), m["content"].as_str().unwrap()))
            .collect()
    }

    /// HERMETIC: needs no model file, so it runs in CI. Every one of the 16 cells must render
    /// BYTE-FOR-BYTE what llama.cpp renders. A mismatch names the cell and the first byte
    /// that differs, with both sides around it.
    #[test]
    fn the_official_renderer_equals_llama_cpp_on_every_cell_3990() {
        let mut bad = Vec::new();
        for c in cells() {
            let (model, sys, think) = (
                c["model"].as_str().unwrap(),
                c["system"].as_bool().unwrap(),
                c["thinking"].as_bool().unwrap(),
            );
            let want = c["prompt"].as_str().unwrap();
            // bos/eos are the GGUF's own token strings, recorded per cell by the oracle.
            let (bos, eos) = (c["bos"].as_str(), c["eos"].as_str());
            let got = render_official(
                template_for(model),
                bos,
                eos,
                &messages_of(&c),
                true,
                Some(think),
            )
            .unwrap_or_else(|e| panic!("{model} system={sys} thinking={think}: {e}"));
            if got != want {
                let at = got
                    .bytes()
                    .zip(want.bytes())
                    .position(|(a, b)| a != b)
                    .unwrap_or(got.len().min(want.len()));
                let win = |s: &str| {
                    s.get(at.saturating_sub(24)..(at + 24).min(s.len()))
                        .unwrap_or("")
                        .to_string()
                };
                bad.push(format!(
                    "\n  {model} system={sys} thinking={think}: first difference at byte {at} (apr {} bytes, llama.cpp {})\n      apr      ...{:?}...\n      llama.cpp ...{:?}...",
                    got.len(), want.len(), win(&got), win(&want)
                ));
            }
        }
        assert!(
            bad.is_empty(),
            "apr's render differs from llama.cpp's /apply-template:{}",
            bad.concat()
        );
    }

    /// The three behaviours #3990 was filed for, asserted by name so a regression reads as
    /// what it is rather than as a byte offset.
    #[test]
    fn the_three_measured_defects_are_gone_3990() {
        let user = [ChatMessage::new("user", "hi")];
        // Qwen2.5 system-less keeps the template's default system prompt.
        let q25 = render_official(QWEN25, None, None, &user, true, None).unwrap();
        assert!(
            q25.contains("You are Qwen, created by Alibaba Cloud. You are a helpful assistant."),
            "{q25:?}"
        );
        // Qwen3.5 thinking OFF prefills with TWO newlines, as the template does.
        let off = render_official(QWEN35, None, None, &user, true, Some(false)).unwrap();
        assert!(
            off.ends_with("assistant\n<think>\n\n</think>\n\n"),
            "{off:?}"
        );
        // Qwen3.5 thinking ON OPENS the block.
        let on = render_official(QWEN35, None, None, &user, true, Some(true)).unwrap();
        assert!(on.ends_with("assistant\n<think>\n"), "{on:?}");
    }

    /// REAL MODELS: the acceptance criterion as written -- token IDS. Render through the
    /// GGUF, tokenize with apr's own tokenizer, compare to llama.cpp's ids. Says SKIP, by
    /// name, for a model not on this host rather than passing.
    ///
    /// TinyLlama was pinned RED to #3993 here (apr's SentencePiece encode split `</s>` as
    /// `.</` `s` `>`). #3993 partitions specials by `tokenizer.ggml.token_type`, the pin's
    /// own tripwire fired ("ids now MATCH"), and the pin is gone: all 16 cells must EQUAL.
    #[test]
    fn rendered_prompt_ids_equal_llama_cpp_on_every_cell_3990() {
        let mut ran = 0usize;
        let mut bad = Vec::new();
        for c in cells() {
            let path = c["path"].as_str().unwrap();
            if !std::path::Path::new(path).exists() {
                eprintln!("SKIP: {path} not on this host -- this cell's id check did NOT run");
                continue;
            }
            let (model, sys, think) = (
                c["model"].as_str().unwrap(),
                c["system"].as_bool().unwrap(),
                c["thinking"].as_bool().unwrap(),
            );
            let mapped = crate::gguf::MappedGGUFModel::from_path(path).expect("map");
            let prompt = render_official_for_model(&mapped.model, &messages_of(&c), Some(think))
                .unwrap_or_else(|e| panic!("{model}: {e}"));
            let got = mapped
                .model
                .encode(&prompt)
                .expect("apr encodes the rendered prompt");
            let want: Vec<u32> = c["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
                .collect();
            if got != want {
                let at = got
                    .iter()
                    .zip(&want)
                    .position(|(a, b)| a != b)
                    .unwrap_or(got.len().min(want.len()));
                bad.push(format!("\n  {model} system={sys} thinking={think}: {} vs {} ids, first differ at {at}: apr {:?} llama.cpp {:?}",
                    got.len(), want.len(), got.get(at), want.get(at)));
            }
            ran += 1;
        }
        eprintln!("#3990 ids: {ran}/16 cells compared");
        assert!(
            bad.is_empty(),
            "rendered prompt ids differ from llama.cpp:{}",
            bad.concat()
        );
    }

    /// The SafeTensors entry point: TinyLlama's HuggingFace `tokenizer_config.json` (its
    /// template is byte-identical to the GGUF's, bos/eos too) renders every TinyLlama oracle
    /// cell exactly as llama.cpp does -- eos comes from the JSON, not from a GGUF.
    #[test]
    fn a_tokenizer_config_json_renders_equal_to_llama_cpp_3990() {
        const CFG: &str =
            include_str!("fixtures/chat_template_3990/tinyllama_tokenizer_config.json");
        let mut ran = 0usize;
        for c in cells().into_iter().filter(|c| c["model"] == "tinyllama") {
            let got = render_official_from_tokenizer_config(
                CFG,
                &messages_of(&c),
                c["thinking"].as_bool(),
            )
            .expect("renders");
            assert_eq!(got, c["prompt"].as_str().unwrap(), "system={}", c["system"]);
            ran += 1;
        }
        assert_eq!(ran, 4, "all four TinyLlama cells");
    }

    /// Both special-token forms, and the list-of-templates form, parse; no template is a
    /// named error.
    #[test]
    fn tokenizer_config_shapes_3990() {
        let msgs = [ChatMessage::new("user", "hi")];
        let obj = r#"{"chat_template": "{{ bos_token }}{{ messages[0]['content'] }}{{ eos_token }}",
                      "bos_token": {"content": "<B>", "lstrip": false}, "eos_token": "<E>"}"#;
        assert_eq!(
            render_official_from_tokenizer_config(obj, &msgs, None).unwrap(),
            "<B>hi<E>"
        );
        let list = r#"{"chat_template": [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "D{{ messages[0]['content'] }}"}]}"#;
        assert_eq!(
            render_official_from_tokenizer_config(list, &msgs, None).unwrap(),
            "Dhi"
        );
        let none = render_official_from_tokenizer_config(r#"{"eos_token": "<E>"}"#, &msgs, None)
            .unwrap_err();
        assert!(
            none.to_string().contains("no usable chat_template"),
            "{none}"
        );
    }
}

// #4650: a request's OpenAI `tools` must reach the model's own template. The context used
// to carry no `tools` key; `{% if tools %}` on an UNDEFINED variable is false with no error,
// so the whole `# Tools` block was skipped and tool calling was dead, silently. Yokoten:
// Qwen2.5 and Qwen3 gate their tools block the same way, so all three are checked.
#[cfg(test)]
mod tools_reach_the_template_4650 {
    use super::*;

    const QWEN25: &str = include_str!("fixtures/chat_template_3990/qwen25.jinja");
    const QWEN3: &str = include_str!("fixtures/chat_template_3990/qwen3.jinja");
    const QWEN35: &str = include_str!("fixtures/chat_template_3990/qwen35.jinja");

    fn tools() -> serde_json::Value {
        serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city, when a < b & c > d",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }])
    }

    fn render(tpl: &str, tools: Option<&serde_json::Value>) -> String {
        let msgs = vec![ChatMessage::user("What is the weather in Paris?")];
        render_official_with_tools(tpl, None, None, &msgs, true, Some(false), tools)
            .expect("renders")
    }

    /// The tool with `json.dumps(tool, ensure_ascii=False)`'s separators (`", "` / `": "`) and
    /// no HTML escaping. NOT json.dumps byte for byte: minijinja is built without
    /// `preserve_order`, so every object's keys come out sorted, where HF keeps the client's
    /// order. That is a known gap (see the PR's out-of-scope list), pinned here so a change
    /// to it is seen.
    const TOOL_JSON: &str = r#"{"function": {"description": "Weather for a city, when a < b & c > d", "name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}, "type": "function"}"#;

    /// must-RED on the pre-#4650 renderer: the tools block is absent.
    #[test]
    fn every_qwen_template_renders_the_tools_block_4650() {
        for (name, tpl) in [("qwen25", QWEN25), ("qwen3", QWEN3), ("qwen35", QWEN35)] {
            let got = render(tpl, Some(&tools()));
            let block = format!("<tools>\n{TOOL_JSON}\n</tools>");
            assert!(
                got.contains(&block),
                "{name}: no tools block {block:?} in:\n{got}"
            );
            assert!(
                got.contains("<tool_call>"),
                "{name}: no call format in:\n{got}"
            );
            assert!(
                got.contains("What is the weather in Paris?"),
                "{name}: the user turn is gone:\n{got}"
            );
        }
    }

    /// Qwen3.5 is told to call in XML -- the format the response parser must read.
    #[test]
    fn qwen35_instructs_the_xml_call_format_4650() {
        let got = render(QWEN35, Some(&tools()));
        assert!(
            got.contains("<function=example_function_name>\n<parameter=example_parameter_1>"),
            "{got}"
        );
    }

    /// No tools is byte-identical to the renderer without the parameter: the #3990 cells
    /// (which carry no tools) cannot move.
    #[test]
    fn no_tools_renders_exactly_what_render_official_renders_4650() {
        let msgs = vec![ChatMessage::user("What is the weather in Paris?")];
        for tpl in [QWEN25, QWEN3, QWEN35] {
            let plain =
                render_official(tpl, None, None, &msgs, true, Some(false)).expect("renders");
            assert_eq!(render(tpl, None), plain);
            assert!(!plain.contains("<tools>"));
        }
    }

    fn tojson_in(tpl: &str) -> Result<String, minijinja::Error> {
        let mut env = minijinja::Environment::new();
        env.add_filter("tojson", py_tojson);
        let v = serde_json::json!({"a": [1, "x<y&z>'"], "b": null});
        env.render_str(tpl, minijinja::context! { v => v })
    }

    /// `tojson` is `json.dumps`: no `<` escapes, Python separators. minijinja's own
    /// filter fails both.
    #[test]
    fn tojson_writes_what_json_dumps_writes_4650() {
        let got = tojson_in("{{ v | tojson }}").expect("serializes");
        assert_eq!(got, r#"{"a": [1, "x<y&z>'"], "b": null}"#);
    }

    /// must-RED on a one-argument filter (C129 F1 on #4866): Llama 3.x templates call
    /// `tojson(indent=4)`, and a refused argument failed the whole render. With an indent
    /// the text is `json.dumps(v, indent=4)`, keyword or positional.
    #[test]
    fn tojson_takes_indent_as_json_dumps_does_4866() {
        let want = "{\n    \"a\": [\n        1,\n        \"x<y&z>'\"\n    ],\n    \"b\": null\n}";
        for tpl in ["{{ v | tojson(indent=4) }}", "{{ v | tojson(4) }}"] {
            assert_eq!(tojson_in(tpl).expect("renders"), want, "{tpl}");
        }
        assert_eq!(
            tojson_in("{{ v | tojson(indent=none) }}").expect("renders"),
            r#"{"a": [1, "x<y&z>'"], "b": null}"#
        );
        assert!(tojson_in("{{ v | tojson(sort_keys=true) }}").is_err());
    }

    /// The Llama 3.x shape end to end: `tools` defined, each rendered with `tojson(indent=4)`.
    #[test]
    fn a_llama3_style_tools_block_renders_4866() {
        let tpl = "{%- if tools is not none %}{%- for t in tools %}{{ t | tojson(indent=4) }}\n\n{%- endfor %}{%- endif %}{{ messages[0].content }}";
        let got = render(tpl, Some(&tools()));
        assert!(got.contains("\n    \"type\": \"function\"\n}"), "{got}");
        assert!(got.contains("What is the weather in Paris?"), "{got}");
    }

    #[test]
    fn normalize_generation_blocks_rewrites_variants_and_preserves_neighbors() {
        let tpl = concat!(
            "{%- if add_generation_prompt %}",
            "{% generation %}A{% endgeneration %}",
            "{%- generation -%}B{%- endgeneration -%}",
            "{%- endif %}"
        );
        let got = apr_format::chat_template_norm::normalize_generation_blocks(tpl);
        assert_eq!(
            got,
            concat!(
                "{%- if add_generation_prompt %}",
                "{# generation #}A{# endgeneration #}",
                "{#- generation -#}B{#- endgeneration -#}",
                "{%- endif %}"
            )
        );
        // Non-generation templates borrow without allocation.
        assert!(matches!(
            apr_format::chat_template_norm::normalize_generation_blocks(
                "{%- if add_generation_prompt %}hi{%- endif %}"
            ),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn render_official_compiles_qwen4_template_with_generation_blocks() {
        let Some(qwen4_jinja) = crate::lean_cases::workspace_file_or_skip(
            "render_official_compiles_qwen4_template_with_generation_blocks",
            "crates/aprender-core/src/text/chat_template/golden/qwen4_exp/chat_template.jinja",
        ) else {
            return;
        };
        let msgs = vec![
            ChatMessage::user("What is 2+2?"),
            ChatMessage::assistant("4"),
            ChatMessage::user("And 3+3?"),
        ];
        let got = render_official(&qwen4_jinja, None, None, &msgs, true, Some(false))
            .expect("Qwen4 chat_template.jinja with {% generation %} must compile and render");
        assert!(
            got.contains("<|im_start|>user\nWhat is 2+2?<|im_end|>"),
            "{got}"
        );
        assert!(got.contains("<|im_start|>assistant\n"), "{got}");
        assert!(got.contains("4<|im_end|>"), "{got}");
        assert!(got.contains("And 3+3?"), "{got}");
    }

    #[test]
    fn hf_template_new_compiles_generation_blocks() {
        let tpl = "{% for m in messages %}{% if m.role == 'assistant' %}{%- generation -%}{{ m.content }}{%- endgeneration -%}{% else %}{{ m.content }}{% endif %}{% endfor %}";
        let hf = crate::chat_template::HuggingFaceTemplate::new(
            tpl.to_string(),
            crate::chat_template::SpecialTokens::default(),
            crate::chat_template::TemplateFormat::Custom,
        )
        .expect("HuggingFaceTemplate::new must accept {% generation %} blocks");
        let out = crate::chat_template::ChatTemplateEngine::format_conversation(
            &hf,
            &[ChatMessage::user("hi "), ChatMessage::assistant("there")],
        )
        .expect("render");
        assert_eq!(out, "hi there");
    }

    #[test]
    fn normalize_generation_blocks_skips_comments_strings_and_raw_blocks() {
        let msgs = vec![ChatMessage::user("hi")];
        // 1. Inside Jinja comment -> renders empty
        let c = "{# uses {% generation %} blocks #}{{ messages[0].content }}";
        assert_eq!(
            render_official(c, None, None, &msgs, false, None).expect("comment"),
            "hi"
        );
        // 2. Inside quoted string literal in {{ ... }} and {% ... %} -> preserved literally
        let s = "{{ \"{% generation %}\" }}|{% set x = '{% endgeneration %}' %}{{ x }}";
        assert_eq!(
            render_official(s, None, None, &msgs, false, None).expect("string"),
            "{% generation %}|{% endgeneration %}"
        );
        // 3. Inside {% raw %}...{% endraw %} and {%- raw -%}...{%- endraw -%} -> preserved literally
        let r =
            "{% raw %}{% generation %}{% endraw %}|{%- raw -%}{% endgeneration %}{%- endraw -%}";
        assert_eq!(
            render_official(r, None, None, &msgs, false, None).expect("raw"),
            "{% generation %}|{% endgeneration %}"
        );
    }
}

// #8079: the template a public Qwen4 GGUF carries reads its messages as dicts
// (`message.get('role')`). The goldens were derived by reading it; see the README beside them.
#[cfg(test)]
mod qwen4_gguf_template_8079 {
    use super::*;

    fn golden_or_skip(test: &str, file: &str) -> Option<String> {
        crate::lean_cases::workspace_file_or_skip(
            test,
            &format!("crates/aprender-serve/tests/fixtures/qwen4_gguf_unsloth/{file}"),
        )
    }

    fn render(template: &str, messages: &[ChatMessage], thinking: Option<bool>) -> String {
        render_official(template, None, None, messages, true, thinking)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn one_user_message_is_the_golden_prompt() {
        let Some(template) = golden_or_skip(
            "one_user_message_is_the_golden_prompt",
            "chat_template.jinja",
        ) else {
            return;
        };
        let Some(no_thinking) =
            golden_or_skip("one_user_message_is_the_golden_prompt", "no_thinking.txt")
        else {
            return;
        };
        let Some(thinking) =
            golden_or_skip("one_user_message_is_the_golden_prompt", "thinking.txt")
        else {
            return;
        };
        let hi = [ChatMessage::user("Hi")];
        assert_eq!(render(&template, &hi, Some(false)), no_thinking);
        assert_eq!(render(&template, &hi, Some(true)), thinking);
        // Left undefined, the template thinks.
        assert_eq!(render(&template, &hi, None), thinking);
    }

    #[test]
    fn system_and_earlier_turns_are_the_golden_prompt() {
        let Some(template) = golden_or_skip(
            "system_and_earlier_turns_are_the_golden_prompt",
            "chat_template.jinja",
        ) else {
            return;
        };
        let Some(two_turns) = golden_or_skip(
            "system_and_earlier_turns_are_the_golden_prompt",
            "system_two_turns.txt",
        ) else {
            return;
        };
        let Some(earlier) = golden_or_skip(
            "system_and_earlier_turns_are_the_golden_prompt",
            "earlier_assistant.txt",
        ) else {
            return;
        };
        let history = [
            ChatMessage::system("Be brief."),
            ChatMessage::user("Hi"),
            ChatMessage::assistant("Hello!"),
            ChatMessage::user("2+2?"),
            ChatMessage::assistant("4"),
            ChatMessage::user("Bye"),
        ];
        let got = render(&template, &history, Some(false));
        assert_eq!(got, two_turns);
        let one_turn = [
            ChatMessage::user("Hi"),
            ChatMessage::assistant(" Hello!\n"),
            ChatMessage::user("Bye"),
        ];
        let got = render(&template, &one_turn, Some(true));
        assert_eq!(got, earlier);
    }

    const END: &str = "<|im_end|>\n";

    /// The model of `Inference/Qwen4Messages.lean`, line by line: `opening`, `block`, `closing`.
    fn lean_prompt(messages: &[ChatMessage], thinking: bool) -> String {
        let effort = if thinking { "high" } else { "off" };
        let mut prompt = format!("<|im_start|>system\nReasoning effort is set to {effort}.{END}");
        for m in messages {
            let (name, body) = match m.role.as_str() {
                "assistant" => ("assistant", format!("<think></think>{}", m.content.trim())),
                "tool" => ("tool", format!("{}\n", m.content)),
                "developer" => ("system", m.content.clone()),
                role => (role, m.content.clone()),
            };
            prompt.push_str(&format!("<|im_start|>{name}\n{body}{END}"));
        }
        let closed = if thinking { "" } else { "</think>" };
        prompt + "<|im_start|>assistant\n<think>" + closed
    }

    /// The role and the text of each message, read from the prompt alone.
    fn read_back(prompt: &str) -> Vec<(String, String)> {
        let mut blocks: Vec<&str> = prompt.split(END).collect();
        blocks.pop();
        let read = blocks[1..].iter().map(|block| {
            let block = block.strip_prefix("<|im_start|>").expect("a block");
            let (role, body) = block.split_once('\n').expect("a role");
            let text = match role {
                "assistant" => body.strip_prefix("<think></think>").expect("no thinking"),
                "tool" => body.strip_suffix('\n').expect("a line end"),
                _ => body,
            };
            (role.to_string(), text.to_string())
        });
        read.collect()
    }

    /// The rows of `cases` in the Lean file: messages, thinking and the prompt in pieces.
    fn the_rows_of_the_lean_table_are_rendered(template: &str) {
        let Some(lean) = crate::lean_cases::workspace_file_or_skip(
            "the_rows_of_the_lean_table_are_rendered",
            "crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/Qwen4Messages.lean",
        ) else {
            return;
        };
        type Row = (Vec<(String, String)>, bool, Vec<String>);
        for (said, thinking, prompt) in crate::lean_cases::rows::<Row>(&lean, "cases") {
            let said = said.iter();
            let talk: Vec<ChatMessage> = said.map(|m| ChatMessage::new(&*m.0, &*m.1)).collect();
            let got = render(template, &talk, Some(thinking));
            assert_eq!(got, prompt.concat(), "{talk:?}");
        }
    }

    /// FALSIFY-QWEN4-PROMPT-8079: no message is lost or moved, and the Lean model is the prompt
    #[test]
    fn falsify_qwen4_prompt_8079_every_message_is_in_the_prompt() {
        let Some(template) = golden_or_skip(
            "falsify_qwen4_prompt_8079_every_message_is_in_the_prompt",
            "chat_template.jinja",
        ) else {
            return;
        };
        the_rows_of_the_lean_table_are_rendered(&template);
        let texts = ["", " Grüße\n\n", "a <b> </think>\nuser\tx"];
        let roles = ["system", "developer", "user", "assistant", "tool"];
        let all: Vec<ChatMessage> = roles
            .iter()
            .flat_map(|role| texts.map(|text| ChatMessage::new(*role, text)))
            .collect();
        let mut talks: Vec<Vec<ChatMessage>> = vec![Vec::new()];
        for first in &all {
            talks.push(vec![first.clone()]);
            talks.extend(all.iter().map(|m| vec![first.clone(), m.clone()]));
        }
        // Longer ones: digits to the base 15 of a few hundred spread numbers
        for n in 0..400_usize {
            let digits = (0..3 + n % 4).map(|place| n * 7919 / 15_usize.pow(place as u32) % 15);
            talks.push(digits.map(|digit| all[digit].clone()).collect());
        }
        for talk in &talks {
            let said = talk.iter().map(|m| match m.role.as_str() {
                "developer" => ("system".to_string(), m.content.clone()),
                "assistant" => (m.role.clone(), m.content.trim().to_string()),
                _ => (m.role.clone(), m.content.clone()),
            });
            let said: Vec<_> = said.collect();
            for thinking in [false, true] {
                let prompt = render(&template, talk, Some(thinking));
                assert_eq!(prompt, lean_prompt(talk, thinking), "{talk:?}");
                assert_eq!(read_back(&prompt), said, "{talk:?}");
            }
        }
        let critic = [ChatMessage::new("critic", "Hi")];
        assert!(render_official(&template, None, None, &critic, true, None).is_err());
    }

    #[test]
    fn a_tool_schema_reaches_the_prompt() {
        let Some(template) =
            golden_or_skip("a_tool_schema_reaches_the_prompt", "chat_template.jinja")
        else {
            return;
        };
        let tools = serde_json::json!([{"function": {"name": "now"}, "type": "function"}]);
        let hi = [ChatMessage::user("Hi")];
        let got = render_official_with_tools(&template, None, None, &hi, true, None, Some(&tools))
            .expect("tools render");
        let block =
            "<tools>\n{\"function\": {\"name\": \"now\"}, \"type\": \"function\"}\n</tools>";
        assert!(got.contains(block), "{got}");
    }

    #[test]
    fn dict_get_answers_as_python_does() {
        let hi = [ChatMessage::user("Hi")];
        let probe = concat!(
            "{{ messages[0].get('role') }}|{{ messages[0].get('no') is none }}|",
            "{{ messages[0].get('no', 'd') }}|{{ {'a': none}.get('a', 'd') is none }}",
        );
        assert_eq!(render(probe, &hi, None), "user|true|d|true");
    }

    /// `get` of `ProvableContracts/Theorems/Inference/DictGet.lean`; `none` is `None`.
    fn lean_get<'a>(
        dict: &[(&str, Option<&'a str>)],
        key: &str,
        default: Option<Option<&'a str>>,
    ) -> Option<&'a str> {
        match dict.iter().find(|entry| entry.0 == key) {
            Some(entry) => entry.1,
            None => default.unwrap_or(None),
        }
    }

    /// The rows of `cases` in the Lean file: entries, key, default and answer. `none` is `[]` there.
    fn the_rows_of_the_lean_table_are_answered() {
        use minijinja::Value;
        let Some(lean) = crate::lean_cases::workspace_file_or_skip(
            "the_rows_of_the_lean_table_are_answered",
            "crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/DictGet.lean",
        ) else {
            return;
        };
        type Held = Vec<String>;
        type Row = (Vec<(String, Held)>, String, Vec<Held>, Held);
        let value = |held: &Held| Value::from_serialize(held.first());
        for (dict, key, default, answer) in crate::lean_cases::rows::<Row>(&lean, "cases") {
            let map = dict.iter().map(|(key, held)| (key.clone(), value(held)));
            let map: std::collections::BTreeMap<String, Value> = map.collect();
            let mut args = vec![Value::from(key.as_str())];
            args.extend(default.iter().map(value));
            let got = dict_get(&Value::from_serialize(&map), &args).expect("dict.get answers");
            assert!(!got.is_undefined(), "{dict:?}.get({key}, {default:?})");
            let text = (!got.is_none()).then(|| got.to_string());
            assert_eq!(
                text.as_ref(),
                answer.first(),
                "{dict:?}.get({key}, {default:?})"
            );
        }
    }

    /// FALSIFY-TEMPLATE-GET-8079: `dict_get` is the function the Lean file speaks about.
    #[test]
    fn falsify_template_get_8079_dict_get_is_that_of_the_lean_model() {
        use minijinja::Value;
        the_rows_of_the_lean_table_are_answered();
        let stored = [None, Some(""), Some("x")];
        // Each of the three keys is missing or holds one of the three values
        for n in 0..64_usize {
            let digits = [("a", n % 4), ("b", n / 4 % 4), ("c", n / 16)];
            let held = digits.iter().filter(|digit| digit.1 > 0);
            let dict: Vec<_> = held.map(|&(key, i)| (key, stored[i - 1])).collect();
            let map: std::collections::BTreeMap<_, _> = dict.iter().copied().collect();
            let map = Value::from_serialize(&map);
            for (key, i) in ["a", "b", "c", "d"]
                .iter()
                .flat_map(|key| (0..4).map(move |i| (key, i)))
            {
                let default = (i > 0).then(|| stored[i - 1]);
                let mut args = vec![Value::from(*key)];
                args.extend(default.map(Value::from_serialize));
                let got = dict_get(&map, &args).expect("dict.get answers");
                assert!(!got.is_undefined(), "{dict:?}.get({key}, {default:?})");
                let text = (!got.is_none()).then(|| got.to_string());
                let lean = lean_get(&dict, key, default);
                assert_eq!(text.as_deref(), lean, "{dict:?}.get({key}, {default:?})");
            }
        }
    }

    #[test]
    fn every_other_dict_method_and_a_bad_get_are_errors() {
        let hi = [ChatMessage::user("Hi")];
        for (probe, named) in [
            ("{{ messages[0].keys() }}", "keys"),
            ("{{ messages[0].items() }}", "items"),
            ("{{ messages[0].get() }}", "get"),
            ("{{ messages[0].get('a', 1, 2) }}", "get"),
            ("{{ messages[0].get('a', default=1) }}", "get"),
            ("{{ 'x'.get('a') }}", "get"),
        ] {
            let got = render_official(probe, None, None, &hi, false, None);
            let error = got.expect_err(probe).to_string();
            assert!(error.contains(named), "{probe}: {error}");
        }
    }
}
