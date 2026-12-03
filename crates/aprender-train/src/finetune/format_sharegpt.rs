//! ShareGPT single-turn rows as `InstructSample` (FT-11a, `data.format`).
//!
//! Pure converter. Loader wiring lands in a later PR.

use super::instruct_corpus::InstructSample;

/// Converts one ShareGPT JSON row. Accepts exactly an optional `system` turn, then one
/// `human` turn, then one `gpt` turn. Anything else (other order, more turns, an empty
/// value, or no `conversations` array) is an error.
pub fn sample_from_sharegpt(line: &str) -> Result<InstructSample, String> {
    let v: serde_json::Value =
        serde_json::from_str(line).map_err(|e| format!("invalid JSON: {e}"))?;
    let turns = v
        .get("conversations")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing conversations array")?;

    let mut pairs: Vec<(&str, &str)> = Vec::with_capacity(turns.len());
    for turn in turns {
        let from =
            turn.get("from").and_then(serde_json::Value::as_str).ok_or("turn missing from")?;
        let value =
            turn.get("value").and_then(serde_json::Value::as_str).ok_or("turn missing value")?;
        // F-INST-001: whitespace-only counts as empty, as in `load_instruct_corpus`.
        if value.trim().is_empty() {
            return Err(format!("empty value in '{from}' turn"));
        }
        pairs.push((from, value));
    }

    let (system, rest) = match pairs.first() {
        Some(("system", s)) => (Some((*s).to_string()), &pairs[1..]),
        _ => (None, &pairs[..]),
    };
    match rest {
        [("human", q), ("gpt", a)] => Ok(InstructSample {
            instruction: (*q).to_string(),
            response: (*a).to_string(),
            system,
            metadata: None,
        }),
        _ => Err("expected [system], human, gpt turns in that order".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FT-11a: system, one human turn and one gpt turn map to the sample; a second
    /// human turn is refused, never truncated.
    #[test]
    fn sharegpt_single_turn_maps_to_sample() {
        let line = r#"{"conversations":[{"from":"system","value":"S"},{"from":"human","value":"Q"},{"from":"gpt","value":"A"}]}"#;
        let s = sample_from_sharegpt(line).expect("single turn must convert");
        assert_eq!(s.system.as_deref(), Some("S"));
        assert_eq!(s.instruction, "Q");
        assert_eq!(s.response, "A");
        assert!(s.metadata.is_none());

        let two_human = r#"{"conversations":[{"from":"human","value":"Q"},{"from":"gpt","value":"A"},{"from":"human","value":"Q2"}]}"#;
        assert!(sample_from_sharegpt(two_human).is_err(), "multi-turn must be refused");
    }

    #[test]
    fn no_system_turn_gives_none_system() {
        let line = r#"{"conversations":[{"from":"human","value":"Q"},{"from":"gpt","value":"A"}]}"#;
        let s = sample_from_sharegpt(line).expect("pair without system must convert");
        assert!(s.system.is_none());
        assert_eq!(s.instruction, "Q");
    }

    #[test]
    fn wrong_order_empty_value_and_bad_json_are_refused() {
        let gpt_first =
            r#"{"conversations":[{"from":"gpt","value":"A"},{"from":"human","value":"Q"}]}"#;
        let empty = r#"{"conversations":[{"from":"human","value":""},{"from":"gpt","value":"A"}]}"#;
        let no_array = r#"{"turns":[]}"#;
        assert!(sample_from_sharegpt(gpt_first).is_err());
        assert!(sample_from_sharegpt(empty).is_err());
        assert!(sample_from_sharegpt(no_array).is_err());
        assert!(sample_from_sharegpt("not json").is_err());
    }

    /// F-INST-001: whitespace-only turns are empty, as `load_instruct_corpus` treats them.
    #[test]
    fn whitespace_only_turns_are_refused() {
        for line in [
            r#"{"conversations":[{"from":"human","value":"   "},{"from":"gpt","value":"A"}]}"#,
            r#"{"conversations":[{"from":"human","value":"Q"},{"from":"gpt","value":"\n\t"}]}"#,
            r#"{"conversations":[{"from":"system","value":" "},{"from":"human","value":"Q"},{"from":"gpt","value":"A"}]}"#,
        ] {
            assert!(sample_from_sharegpt(line).is_err(), "accepted: {line}");
        }
    }
}
