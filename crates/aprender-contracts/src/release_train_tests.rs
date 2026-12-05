//! Gate rule for the 0.76.1 to 0.84.0 release train (orders R116 and R122).
//! Every release row in the plan table must name the same three gates, must
//! not name CRUX certification as a gate, and the rule must be stated once.

use std::path::PathBuf;

const DOC: &str = "docs/specifications/release-train-0.76-0.84.md";

const RELEASES: [&str; 12] = [
    "0.76.1", "0.76.2", "0.76.3", "0.76.4", "0.77.0", "0.78.0", "0.79.0", "0.80.0", "0.81.0",
    "0.82.0", "0.83.0", "0.84.0",
];

fn doc_text() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(DOC);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// (release, exit gate cell) for every row of the plan table.
/// Columns: | Release | Theme | Issues | Exit gate | Bars (not gates) | Open at ship |
fn release_rows(doc: &str) -> Vec<(String, String)> {
    doc.lines()
        .filter(|line| line.starts_with("| 0."))
        .map(|line| {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            let exit_gate = cells.get(4).copied().unwrap_or_default();
            (
                cells.get(1).copied().unwrap_or_default().to_string(),
                exit_gate.to_string(),
            )
        })
        .collect()
}

#[test]
fn plan_table_has_one_row_per_release() {
    let rows = release_rows(&doc_text());
    assert!(!rows.is_empty(), "plan table has no release rows");
    let names: Vec<&str> = rows.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, RELEASES);
}

#[test]
fn every_exit_gate_names_the_three_release_gates() {
    assert!(
        !release_rows(&doc_text()).is_empty(),
        "plan table has no release rows"
    );
    for (release, gate) in release_rows(&doc_text()) {
        for required in ["main CI", "downstream CI", "clean-room-p1"] {
            assert!(
                gate.contains(required),
                "{release}: exit gate lacks `{required}`: {gate}"
            );
        }
    }
}

#[test]
fn exit_gate_cell_is_exactly_the_three_gates() {
    assert!(
        !release_rows(&doc_text()).is_empty(),
        "plan table has no release rows"
    );
    for (release, gate) in release_rows(&doc_text()) {
        assert_eq!(
            gate, "main CI, downstream CI, clean-room-p1",
            "{release}: exit gate cell must hold exactly the three gates, bars go in the bars column"
        );
    }
}

#[test]
fn no_exit_gate_names_crux_certification() {
    assert!(
        !release_rows(&doc_text()).is_empty(),
        "plan table has no release rows"
    );
    for (release, gate) in release_rows(&doc_text()) {
        assert!(
            !gate.to_ascii_uppercase().contains("CRUX"),
            "{release}: CRUX certification is not a release gate: {gate}"
        );
    }
}

#[test]
fn rule_section_states_the_gate_rule() {
    let doc = doc_text();
    for phrase in [
        "main CI, downstream CI and clean-room-p1",
        "no CRUX certification",
        "Speed work is not a release gate",
    ] {
        assert!(doc.contains(phrase), "gate rule missing phrase: {phrase}");
    }
}
