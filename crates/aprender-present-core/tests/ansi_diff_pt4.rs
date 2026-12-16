//! Falsification tests for #8970 PT-4 (double-buffered ANSI diff & DEC 2026 single flush).

use presentar_core::ansi_diff::{
    diff_grids_to_ansi, TuiCell, TuiCellGrid, DEC_2026_BSU, DEC_2026_ESU,
};

#[test]
fn pt4_identical_grids_emit_zero_bytes_and_single_change_emits_minimal_dec2026_run() {
    let prev = TuiCellGrid::new(240, 80);
    let mut next = prev.clone();
    assert!(diff_grids_to_ansi(&prev, &next).is_empty());

    assert!(next.set(
        10,
        5,
        TuiCell {
            ch: 'A',
            fg: 2,
            bg: 0
        }
    ));
    assert!(next.set(
        11,
        5,
        TuiCell {
            ch: 'B',
            fg: 2,
            bg: 0
        }
    ));
    let ansi = diff_grids_to_ansi(&prev, &next);
    assert!(ansi.starts_with(DEC_2026_BSU));
    assert!(ansi.ends_with(DEC_2026_ESU));
    assert!(ansi.contains("\x1b[6;11H"));
    assert!(ansi.contains("AB"));
    // Minimal diff must be tiny (< 128 bytes) even for a 240x80 (19,200-cell) terminal.
    assert!(
        ansi.len() < 128,
        "expected minimal diff, got {} bytes",
        ansi.len()
    );
}
