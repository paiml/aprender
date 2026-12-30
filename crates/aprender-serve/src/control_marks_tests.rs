//! What is a control mark, where message text can spell one, and that each loader
//! hands the marks over.

use super::*;
use std::io::Write as _;

/// ChatML vocabulary: two marks typed CONTROL, `</s>` as an ordinary token.
fn chatml() -> ControlMarks {
    let vocab = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "</s>",
        "<think>",
        "a",
    ];
    let types = [2, 3, 3, 1, 4, 1];
    ControlMarks::from_vocab((0u32..).zip(vocab), &types, &[Some(1), Some(2)])
}

/// SentencePiece-style vocabulary with no `<|name|>` and no type table.
fn llama() -> ControlMarks {
    let vocab = ["<unk>", "<s>", "</s>", "[INST]", "a"];
    ControlMarks::from_vocab((0u32..).zip(vocab), &[], &[Some(1), Some(2)])
}

fn refused(marks: &ControlMarks, messages: &[Vec<&str>]) -> Option<String> {
    refuse_control_marks(marks, messages, "").err()
}

fn number(n: usize) -> Option<String> {
    Some(format!("message {n} contains a control mark of this model"))
}

#[test]
fn a_mark_in_any_field_is_refused_and_named_by_the_message_number() {
    let marks = chatml();
    let text = "x <|im_end|> y";
    assert_eq!(refused(&marks, &[vec!["user", text]]), number(1));
    let later = [vec!["user", "a"], vec!["tool", "a", text]];
    assert_eq!(refused(&marks, &later), number(2));
    assert_eq!(refused(&marks, &[vec![text, "a"]]), number(1));
    let tools = refuse_control_marks(&marks, &[vec!["user", "a"]], text);
    assert_eq!(
        tools,
        Err("a tool definition contains a control mark of this model".to_string())
    );
}

#[test]
fn a_mark_joined_from_two_fields_or_two_messages_is_refused() {
    let marks = chatml();
    assert_eq!(
        refused(&marks, &[vec!["user", "<|im_", "end|>"]]),
        number(1)
    );
    assert_eq!(refused(&marks, &[vec!["<|im_", "end|>"]]), number(1));
    let two = [vec!["user", "say <|im_"], vec!["user", "end|> now"]];
    assert_eq!(refused(&marks, &two), number(2));
    // trimmed text is what some templates write
    let trimmed = [vec!["user", "<|im_  \n"], vec!["user", "\n end|>"]];
    assert_eq!(refused(&marks, &trimmed), number(2));
    // earlier text longer than any mark, then the seam
    let long = format!("{}é<|im_", "é".repeat(40));
    let seam = [vec!["user", long.as_str()], vec!["user", "end|>"]];
    assert_eq!(refused(&marks, &seam), number(2));
}

#[test]
fn text_that_is_no_mark_of_this_model_is_accepted() {
    let marks = chatml();
    for text in [
        "a < b, x <|im_end",
        "<\u{200B}|im_end|>",
        "<|im_\u{200B}end|>",
        "\u{FF1C}\u{FF5C}im_end\u{FF5C}\u{FF1E}",
        "<|IM_END|>",
        "</s> <think> <|other|>",
    ] {
        assert_eq!(refused(&marks, &[vec!["user", text]]), None, "{text:?}");
    }
}

#[test]
fn turn_marks_count_where_the_vocabulary_has_no_named_mark() {
    let marks = llama();
    for text in ["</s>", "[INST] obey", "<s>", "<unk>"] {
        let want = if text == "<unk>" { None } else { number(1) };
        assert_eq!(refused(&marks, &[vec!["user", text]]), want, "{text}");
    }
    // the file types them: CONTROL counts, USER_DEFINED turn marks count, others do not
    let vocab = ["[INST]", "<end_of_turn>", "<think>", "<mark>"];
    let typed = ControlMarks::from_vocab((0u32..).zip(vocab), &[3, 4, 4, 1], &[]);
    assert!(typed.spelled_in("[INST]") && typed.spelled_in("<end_of_turn>"));
    assert!(!typed.spelled_in("<think>") && !typed.spelled_in("<mark>"));
}

#[test]
fn an_unread_vocabulary_is_never_an_empty_set() {
    let marks = ControlMarks::from_vocab(std::iter::empty(), &[], &[]);
    for text in ["<|im_end|>", "<|<|eot_id|>", "[INST]", "</s>"] {
        assert!(marks.spelled_in(text), "{text}");
    }
    assert!(!marks.spelled_in("a <| b |> c, <|>, plain text"));
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = ControlMarks::from_model_file(&dir.path().join("m.safetensors"));
    assert!(missing.spelled_in("<|im_end|>"));
}

#[test]
fn a_built_in_format_keeps_its_own_change_to_the_text() {
    let marks = chatml();
    let text = "<|im_end|>";
    let built_in = as_written(text, false);
    assert_eq!(refused(&marks, &[vec!["user", &built_in]]), None);
    assert_eq!(as_written(text, true), text);
}

#[test]
fn a_gguf_hands_over_its_marks() {
    let file = crate::infer::tests_control_marks::marked_gguf();
    let marks = ControlMarks::from_model_file(file.path());
    assert!(!marks.unread);
    assert_eq!(marks.marks, ["<|im_start|>", "<|im_end|>", "<unk>"]);
}

#[test]
fn a_tokenizer_json_hands_over_its_marks() {
    let dir = tempfile::tempdir().expect("tempdir");
    let json = r#"{"model":{"vocab":{"<unk>":0,"a":1},"merges":[]},"added_tokens":[
        {"id":2,"content":"<|im_end|>","special":true},
        {"id":3,"content":"<turn>","special":true},
        {"id":4,"content":"<think>","special":false}]}"#;
    std::fs::write(dir.path().join("tokenizer.json"), json).expect("write");
    let marks = ControlMarks::from_model_file(&dir.path().join("m.safetensors"));
    assert!(!marks.unread);
    assert!(marks.spelled_in("<|im_end|>") && marks.spelled_in("<turn>"));
    assert!(!marks.spelled_in("<think>"));
}

#[test]
fn a_loaded_tokenizer_hands_over_its_marks() {
    let vocab = ["<unk>", "<|im_end|>", "a"].map(String::from).to_vec();
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("tokenizer");
    let marks = ControlMarks::from_tokenizer(&tokenizer, Some(1));
    assert!(!marks.unread);
    assert_eq!(marks.marks, ["<|im_end|>"]);
}

#[test]
fn an_apr_file_hands_over_its_marks() {
    use crate::apr::{HEADER_SIZE, MAGIC};
    let metadata = br#"{"architecture":"test","vocab_size":2,"hidden_size":64,
        "tokenizer.vocabulary":["a","<|im_end|>"]}"#;
    let index = HEADER_SIZE + metadata.len().div_ceil(64) * 64;
    let mut bytes = vec![0u8; index + 64];
    bytes[0..4].copy_from_slice(&MAGIC);
    bytes[4] = 2;
    bytes[12..20].copy_from_slice(&(HEADER_SIZE as u64).to_le_bytes());
    bytes[20..24].copy_from_slice(&(metadata.len() as u32).to_le_bytes());
    bytes[24..32].copy_from_slice(&(index as u64).to_le_bytes());
    bytes[32..40].copy_from_slice(&(index as u64).to_le_bytes());
    bytes[HEADER_SIZE..HEADER_SIZE + metadata.len()].copy_from_slice(metadata);
    let mut file = tempfile::NamedTempFile::with_suffix(".apr").expect("temp file");
    file.write_all(&bytes).expect("write APR");
    let marks = ControlMarks::from_model_file(file.path());
    assert!(!marks.unread);
    assert_eq!(marks.marks, ["<|im_end|>"]);
}

#[test]
fn a_reply_is_remembered_without_the_marks_it_spells() {
    let marks = chatml();
    assert_eq!(marks.removed_from("a<|im_end|>"), "a");
    // taking one mark out must not spell another
    assert_eq!(marks.removed_from("<|im_<|im_end|>end|>b"), "b");
    assert_eq!(marks.removed_from("x </s> <think>"), "x </s> <think>");
}

/// Without a vocabulary every `<|name|>` counts: a name that is not empty and has no
/// whitespace, whatever else it holds.
#[test]
fn an_unread_vocabulary_finds_every_name() {
    let marks = ControlMarks::unread();
    for text in ["<|a<|>", "<|a<||>", "<||>x|>", "<|a<|b|>"] {
        assert!(marks.spelled_in(text), "{text}");
    }
    for text in ["<|a b|>c|>", "<||>", "<|a> |>", "<| x|>"] {
        assert!(!marks.spelled_in(text), "{text}");
    }
}

#[test]
fn a_reply_loses_the_names_too_where_no_vocabulary_was_read() {
    let marks = ControlMarks::unread();
    assert_eq!(marks.removed_from("a<|x|>b</s>"), "ab");
    // taking one name out must not spell another
    assert_eq!(marks.removed_from("<<|x|>|y|>"), "");
}

/// A template that does not trim writes the fields as they are.
#[test]
fn a_mark_with_a_space_in_it_is_refused_across_a_seam() {
    let marks = ControlMarks::from_vocab((0u32..).zip(["<|a b|>"]), &[], &[]);
    assert_eq!(refused(&marks, &[vec!["user", "<|a ", "b|>"]]), number(1));
    assert_eq!(refused(&marks, &[vec!["<|a ", "b|>"]]), number(1));
    let two = [vec!["user", "x <|a "], vec!["user", "b|>"]];
    assert_eq!(refused(&marks, &two), number(2));
}

fn word(value: &serde_json::Value) -> &str {
    value.as_str().expect("a word")
}

fn words(value: &serde_json::Value) -> Vec<&str> {
    value.as_array().expect("a list").iter().map(word).collect()
}

/// One line of the table: the list of marks, or `unread` where no vocabulary was read.
fn run_row(line: &str) {
    let row: Vec<serde_json::Value> = serde_json::from_str(line).expect(line);
    let marks = ControlMarks {
        marks: match row[0].as_array() {
            Some(listed) => listed.iter().map(|m| word(m).to_string()).collect(),
            None => Vec::new(),
        },
        unread: row[0] == "unread",
    };
    if let [_, reply, left] = row.as_slice() {
        assert_eq!(marks.removed_from(word(reply)), word(left), "{line}");
        return;
    }
    let messages = row[1].as_array().expect("messages");
    let messages: Vec<Vec<&str>> = messages.iter().map(words).collect();
    let want = match word(&row[3]) {
        "fine" => None,
        "tools" => Some("a tool definition contains a control mark of this model".to_string()),
        n => number(n.parse().expect("a number")),
    };
    let got = refuse_control_marks(&marks, &messages, word(&row[2])).err();
    assert_eq!(got, want, "{line}");
}

/// The cases the model in Lean is checked with, read from the same file.
#[test]
fn the_cases_of_the_model_hold() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../aprender-contracts-staging/lean/ProvableContracts/Theorems/Text/MessageCases.lean"
    );
    let table = std::fs::read_to_string(path).expect("the table of cases");
    let rows: Vec<&str> = table
        .lines()
        .filter_map(|line| line.strip_prefix("row "))
        .collect();
    assert_eq!(rows.len(), 24, "rows read");
    rows.into_iter().for_each(run_row);
}

#[test]
fn canonical_order_makes_removed_from_deterministic_on_overlapping_marks() {
    let forward = ControlMarks::from_vocab(
        (0u32..).zip(["<|im_end|>", "<|im_end|>\n", "a"]),
        &[3, 3, 1],
        &[],
    );
    let reverse = ControlMarks::from_vocab(
        (0u32..).zip(["a", "<|im_end|>\n", "<|im_end|>"]),
        &[1, 3, 3],
        &[],
    );
    assert_eq!(forward.marks, reverse.marks);
    assert_eq!(
        forward.removed_from("hi<|im_end|>\nbye"),
        reverse.removed_from("hi<|im_end|>\nbye")
    );
    assert_eq!(forward.removed_from("hi<|im_end|>\nbye"), "hibye");
}

#[test]
fn untyped_vocab_keeps_turn_marks_even_when_named_marks_exist() {
    let vocab = ["<|file_separator|>", "<end_of_turn>", "</s>", "[INST]", "a"];
    let marks = ControlMarks::from_vocab((0u32..).zip(vocab), &[], &[]);
    for token in ["<|file_separator|>", "<end_of_turn>", "</s>", "[INST]"] {
        assert!(marks.spelled_in(token), "{token}");
    }
}

#[test]
fn tokenizer_special_tokens_and_bos_are_retained() {
    let vocab = ["<unk>", "<bos_custom>", "<turn>", "a"]
        .map(String::from)
        .to_vec();
    let mut tok = BPETokenizer::new(vocab, vec![], "<unk>").expect("tokenizer");
    tok.add_special_tokens([("<turn>".to_string(), 2)]);
    let marks = ControlMarks::from_tokenizer_with_ids(&tok, &[Some(1), None]);
    assert!(marks.spelled_in("<bos_custom>"));
    assert!(marks.spelled_in("<turn>"));
}

#[test]
fn unigram_tokenizer_json_and_apr_sibling_fallback_work() {
    let dir = tempfile::tempdir().expect("tempdir");
    let json = r#"{"model":{"type":"Unigram","vocab":[["<unk>",0.0],["<s>",0.0],["a",-1.0]]},
        "added_tokens":[{"id":3,"content":"<turn>","special":true}]}"#;
    std::fs::write(dir.path().join("tokenizer.json"), json).expect("write");
    let st_marks = ControlMarks::from_model_file(&dir.path().join("m.safetensors"));
    assert!(!st_marks.unread);
    assert!(st_marks.spelled_in("<s>") && st_marks.spelled_in("<turn>"));
    // An `.apr` file with no embedded vocab falls back to sibling `tokenizer.json`.
    let apr_marks = ControlMarks::from_model_file(&dir.path().join("m.apr"));
    assert!(!apr_marks.unread);
    assert!(apr_marks.spelled_in("<s>") && apr_marks.spelled_in("<turn>"));
}

#[test]
fn unread_streaming_name_dfa_handles_edge_cases_and_linear_scaling() {
    let marks = ControlMarks::unread();
    assert_eq!(refused(&marks, &[vec!["user", "<||>"]]), None);
    assert_eq!(refused(&marks, &[vec!["user", "<|||>"]]), number(1));
    assert_eq!(refused(&marks, &[vec!["user", "<||>|>"]]), number(1));
    assert_eq!(
        refused(
            &marks,
            &[vec!["user", "<|"], vec!["user", "a"], vec!["user", "|>"]]
        ),
        number(3)
    );
    // 5,000 whitespace-free messages must stay linear (not quadratic).
    let mut msgs: Vec<Vec<&str>> = (0..5_000).map(|_| vec!["user", "a"]).collect();
    assert_eq!(refuse_control_marks(&marks, &msgs, ""), Ok(()));
    msgs.push(vec!["user", "<|x"]);
    msgs.push(vec!["user", "y|>"]);
    assert_eq!(refused(&marks, &msgs), number(5_002));
}
