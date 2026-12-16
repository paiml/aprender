//! #8970 PT-4: Double-buffered TUI cell-diff renderer emitting minimal ANSI
//! runs wrapped in DEC 2026 synchronized output (`BSU`/`ESU`) into a single
//! flush buffer (TP-20..22).

use std::fmt::Write as _;

/// DEC 2026 Begin Synchronized Update escape sequence (TP-20).
pub const DEC_2026_BSU: &str = "\x1b[?2026h";
/// DEC 2026 End Synchronized Update escape sequence (TP-20).
pub const DEC_2026_ESU: &str = "\x1b[?2026l";

/// Compact terminal cell (inline char + fg/bg palette index, zero heap alloc; TP-21).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuiCell {
    pub ch: char,
    pub fg: u8,
    pub bg: u8,
}

impl Default for TuiCell {
    fn default() -> Self {
        Self {
            ch: ' ',
            fg: 7,
            bg: 0,
        }
    }
}

/// Fixed-dimension cell grid for double-buffered TUI diffing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuiCellGrid {
    pub width: usize,
    pub height: usize,
    cells: Vec<TuiCell>,
}

impl TuiCellGrid {
    /// Allocate a blank `width x height` grid.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            cells: vec![TuiCell::default(); width.saturating_mul(height)],
        }
    }

    /// Set a cell at `(x, y)` if in bounds.
    pub fn set(&mut self, x: usize, y: usize, cell: TuiCell) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        self.cells[y * self.width + x] = cell;
        true
    }

    /// Read cell at `(x, y)`.
    #[must_use]
    pub fn get(&self, x: usize, y: usize) -> Option<TuiCell> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.cells[y * self.width + x])
    }
}

struct AnsiEmitState {
    out: String,
    last_fg: Option<u8>,
    last_bg: Option<u8>,
}

impl AnsiEmitState {
    fn emit_cell(&mut self, x: usize, y: usize, cursor_x: &mut Option<usize>, c: TuiCell) {
        if self.out.is_empty() {
            self.out.push_str(DEC_2026_BSU);
        }
        if *cursor_x != Some(x) {
            let _ = write!(self.out, "\x1b[{};{}H", y + 1, x + 1);
        }
        if self.last_fg != Some(c.fg) || self.last_bg != Some(c.bg) {
            let _ = write!(self.out, "\x1b[38;5;{};48;5;{}m", c.fg, c.bg);
            self.last_fg = Some(c.fg);
            self.last_bg = Some(c.bg);
        }
        self.out.push(c.ch);
        *cursor_x = Some(x + 1);
    }

    fn diff_row(&mut self, y: usize, prev_row: &[TuiCell], next_row: &[TuiCell]) {
        let mut cursor_x: Option<usize> = None;
        for (x, (&p, &n)) in prev_row.iter().zip(next_row.iter()).enumerate() {
            if p == n {
                cursor_x = None;
            } else {
                self.emit_cell(x, y, &mut cursor_x, n);
            }
        }
    }
}

/// Diff `prev` -> `next` into a single ANSI output buffer wrapped in DEC 2026
/// BSU/ESU (returns empty string when grids are identical so zero bytes are written).
#[must_use]
pub fn diff_grids_to_ansi(prev: &TuiCellGrid, next: &TuiCellGrid) -> String {
    if prev.width != next.width || prev.height != next.height {
        return render_full_grid(next);
    }
    let mut state = AnsiEmitState {
        out: String::new(),
        last_fg: None,
        last_bg: None,
    };
    for y in 0..next.height {
        let start = y * next.width;
        let end = start + next.width;
        state.diff_row(y, &prev.cells[start..end], &next.cells[start..end]);
    }
    if !state.out.is_empty() {
        state.out.push_str(DEC_2026_ESU);
    }
    state.out
}

fn render_full_grid(grid: &TuiCellGrid) -> String {
    let mut out = String::from(DEC_2026_BSU);
    let mut last_fg: Option<u8> = None;
    let mut last_bg: Option<u8> = None;
    for y in 0..grid.height {
        let _ = write!(out, "\x1b[{};1H", y + 1);
        for x in 0..grid.width {
            let c = grid.cells[y * grid.width + x];
            if last_fg != Some(c.fg) || last_bg != Some(c.bg) {
                let _ = write!(out, "\x1b[38;5;{};48;5;{}m", c.fg, c.bg);
                last_fg = Some(c.fg);
                last_bg = Some(c.bg);
            }
            out.push(c.ch);
        }
    }
    out.push_str(DEC_2026_ESU);
    out
}

#[cfg(test)]
#[path = "ansi_diff_tests.rs"]
mod tests;
