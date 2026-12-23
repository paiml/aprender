use std::fmt::Write as _;

use crate::{ArrowDataset, Dataset};

fn build_jsonl_with_late_field() -> String {
    let mut jsonl = String::new();
    for i in 0..1004 {
        let _ = writeln!(jsonl, r#"{{"id":{i},"label":{}}}"#, i % 2);
    }
    jsonl.push_str("{\"id\":1004,\"label\":0,\"late_field\":\"appeared_after_1000\"}\n");
    jsonl
}

#[test]
fn from_json_infers_fields_appearing_after_row_1000() {
    let dir = tempfile::tempdir().expect("tempdir");
    let input_path = dir.path().join("late_field.jsonl");
    let output_path = dir.path().join("roundtrip.jsonl");
    std::fs::write(&input_path, build_jsonl_with_late_field()).expect("write jsonl");

    let dataset = ArrowDataset::from_json(&input_path).expect("load jsonl");
    assert_eq!(dataset.len(), 1005);
    assert!(
        dataset.schema().column_with_name("late_field").is_some(),
        "field introduced after row 1000 must be present in inferred schema"
    );

    dataset.to_json(&output_path).expect("write jsonl");
    let written = std::fs::read_to_string(&output_path).expect("read output");
    assert!(
        written.contains("appeared_after_1000"),
        "field introduced after row 1000 must survive to_json round trip"
    );
}

#[test]
fn from_json_str_infers_fields_appearing_after_row_1000() {
    let jsonl = build_jsonl_with_late_field();
    let dataset = ArrowDataset::from_json_str(&jsonl).expect("load jsonl str");
    assert_eq!(dataset.len(), 1005);
    assert!(
        dataset.schema().column_with_name("late_field").is_some(),
        "from_json_str must infer schema from all rows, not only the first 1000"
    );
}
