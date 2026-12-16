//! Single source of the `qwen4_exp` refusal (paiml/aprender#7169).
//!
//! Shared by the inference converter (`aprender-serve`), the CUDA loader and
//! `apr import` (`aprender-core`), so every entry point refuses with the same text.

/// HF `model_type` of the composite checkpoint (experimental / pre-release name).
pub const MODEL_TYPE: &str = "qwen4_exp";
/// HF `model_type` of its text sub-config.
pub const TEXT_MODEL_TYPE: &str = "qwen4_exp_text";
/// Official HF `model_type` of the Qwen4-MoE checkpoint (e.g. `Qwen/Qwen4-35B-A3B`, #8079).
pub const MOE_MODEL_TYPE: &str = "qwen4_moe";
/// Official HF `model_type` of the Qwen4-MoE text sub-config (#8079).
pub const MOE_TEXT_MODEL_TYPE: &str = "qwen4_moe_text";
/// GGUF `general.architecture` identifier for Qwen4-Exp / Qwen4-MoE (#8079).
pub const GGUF_ARCH_EXP: &str = "qwen4exp";
/// GGUF `general.architecture` identifier for Qwen4-MoE (#8079).
pub const GGUF_ARCH_MOE: &str = "qwen4moe";
/// HF `architectures[0]` of the experimental checkpoint.
pub const ARCHITECTURE: &str = "Qwen4ExpForConditionalGeneration";
/// Official HF `architectures[0]` of Qwen4-MoE causal LM checkpoints (#8079).
pub const MOE_ARCHITECTURE: &str = "Qwen4MoeForCausalLM";
/// Official HF `architectures[0]` of Qwen4-MoE conditional generation checkpoints (#8079).
pub const MOE_COND_ARCHITECTURE: &str = "Qwen4MoeForConditionalGeneration";

/// Names of the ops this build has no forward for, in refusal order.
pub const UNSUPPORTED_OP_NAMES: [&str; 6] = [
    "sparse-attention indexer",
    "ngram embedding",
    "ple",
    "hc residual",
    "sigmoid output gate",
    "mtp",
];

fn fold_confusable(c: char) -> char {
    match c {
        'а' | 'А' => 'a',
        'е' | 'Е' => 'e',
        'о' | 'О' => 'o',
        'р' | 'Р' => 'p',
        'с' | 'С' => 'c',
        'х' | 'Х' => 'x',
        'м' | 'М' => 'm',
        'т' | 'Т' => 't',
        'н' | 'Н' => 'h',
        'к' | 'К' => 'k',
        'в' | 'В' => 'b',
        'у' | 'У' => 'y',
        other => other,
    }
}

fn normalize_id(s: &str) -> String {
    s.chars()
        .map(fold_confusable)
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Is this `model_type` / `architectures` pair a Qwen4 (`qwen4_exp` or `qwen4_moe` / `qwen4exp`) checkpoint?
#[must_use]
pub fn is_qwen4_exp(model_type: Option<&str>, architectures: &[String]) -> bool {
    let type_match = model_type.is_some_and(|mt| {
        matches!(
            normalize_id(mt).as_str(),
            "qwen4" | "qwen4exp" | "qwen4exptext" | "qwen4moe" | "qwen4moetext"
        )
    });
    type_match
        || architectures
            .iter()
            .any(|a| normalize_id(a).starts_with("qwen4"))
}

/// The named refusal text for the given op names.
#[must_use]
pub fn refusal_reason(op_names: &[&str]) -> String {
    format!(
        "architecture '{MODEL_TYPE}' is recognised but this build has no forward for its new \
         ops: [{}]. This is a refusal, not a fallback: no tensor data was read (headers may \
         have been parsed) and nothing was generated (paiml/aprender#7169 S2/S3).",
        op_names.join(", ")
    )
}

/// Refusal for a `qwen4_exp` config, `None` for any other arch.
#[must_use]
pub fn refusal_for(model_type: Option<&str>, architectures: &[String]) -> Option<String> {
    is_qwen4_exp(model_type, architectures).then(|| refusal_reason(&UNSUPPORTED_OP_NAMES))
}

/// Refusal for a raw `config.json` value (top level or `text_config`), `None` otherwise.
#[must_use]
pub fn refusal_for_json(raw: &serde_json::Value) -> Option<String> {
    let mt = |v: &serde_json::Value| {
        v.get("model_type")
            .and_then(|m| m.as_str())
            .map(String::from)
    };
    let archs: Vec<String> = raw
        .get("architectures")
        .and_then(|a| a.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|s| s.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    refusal_for(mt(raw).as_deref(), &archs).or_else(|| {
        raw.get("text_config")
            .and_then(|t| refusal_for(mt(t).as_deref(), &[]))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_refusal_matches_by_type_text_config_and_arch() {
        for j in [
            r#"{"model_type":"qwen4_exp"}"#,
            r#"{"model_type":"qwen4_exp_text"}"#,
            r#"{"model_type":"qwen4-exp"}"#,
            r#"{"model_type":"qwen4_moe"}"#,
            r#"{"model_type":"qwen4_moe_text"}"#,
            r#"{"model_type":"qwen4-moe"}"#,
            r#"{"model_type":"qwen4exp"}"#,
            r#"{"model_type":"qwen4moe"}"#,
            r#"{"model_type":"qwen4moe "}"#,
            r#"{"model_type":" QWEN4-MOE "}"#,
            r#"{"model_type":"qwen4 moe"}"#,
            "{\"model_type\":\"qwen4\u{200b}moe\"}",
            "{\"model_type\":\"qwen4mo\u{0435}\"}",
            r#"{"model_type":"qwen4"}"#,
            r#"{"architectures":["Qwen4ExpForConditionalGeneration"]}"#,
            r#"{"architectures":["Qwen4MoeForCausalLM"]}"#,
            r#"{"architectures":["Qwen4MoeForConditionalGeneration"]}"#,
            r#"{"architectures":["qwen4moeforcausallm"]}"#,
            r#"{"architectures":["qwen4expforconditionalgeneration"]}"#,
            r#"{"model_type":"x","text_config":{"model_type":"qwen4_exp_text"}}"#,
            r#"{"model_type":"x","text_config":{"model_type":"qwen4_moe_text"}}"#,
        ] {
            let v: serde_json::Value = serde_json::from_str(j).expect("json");
            let r = refusal_for_json(&v).unwrap_or_else(|| panic!("no refusal: {j}"));
            assert!(r.contains("refusal, not a fallback") && r.contains("mtp"));
        }
        for other in [
            r#"{"model_type":"qwen3"}"#,
            r#"{"model_type":"qwen3_5"}"#,
            r#"{"model_type":"qwen35"}"#,
        ] {
            let v: serde_json::Value = serde_json::from_str(other).expect("json");
            assert!(refusal_for_json(&v).is_none(), "{other}");
        }
    }
}
