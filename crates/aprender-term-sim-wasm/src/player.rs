//! Deterministic integer-clock terminal player with dirty-frame gating,
//! row-span batching, and zero-`core::fmt` 64-sample ring telemetry.

use crate::tape::{FrameOp, Style, TapeFrame, TermTape};

/// Maximum per-tick delta in milliseconds (clamps tab-background jumps).
pub const MAX_DT_MS: u64 = 50;

/// Cursor blink half-period in milliseconds.
pub const CURSOR_BLINK_MS: u64 = 500;

/// Fixed capacity of the telemetry ring buffer.
pub const RING_CAP: usize = 64;

/// Minimum playback speed in tenths (`5` = `0.5x`).
pub const MIN_SPEED_X10: u16 = 5;

/// Maximum playback speed in tenths (`40` = `4.0x`).
pub const MAX_SPEED_X10: u16 = 40;

/// Single character cell on the terminal grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub ch: char,
    pub style: Style,
}

impl Cell {
    pub const BLANK: Self = Self {
        ch: ' ',
        style: Style::Default,
    };
}

/// Coalesced same-style character span on a single terminal row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowSpan {
    pub row: u8,
    pub col_start: u8,
    pub style: Style,
    pub text: String,
}

/// Render state key used for dirty-frame gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderKey {
    pub frame_idx: usize,
    pub typing_chars_shown: usize,
    pub cursor_row: u8,
    pub cursor_col: u8,
    pub cursor_blink_phase: bool,
}

/// Append a `u64` in base-10 ASCII without pulling in `core::fmt`.
pub fn push_u64_ascii(out: &mut String, mut v: u64) {
    let mut digits = [0u8; 20];
    let mut n = 0usize;
    if v == 0 {
        out.push('0');
        return;
    }
    while v > 0 {
        digits[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(digits[n] as char);
    }
}

/// Append a tenths value (e.g. `167` -> `"16.7"`) without `core::fmt`.
pub fn push_tenths_ascii(out: &mut String, tenths: u32) {
    push_u64_ascii(out, u64::from(tenths / 10));
    out.push('.');
    out.push((b'0' + (tenths % 10) as u8) as char);
}

/// Fixed 64-sample ring buffer for draw-time percentiles and drift telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TelemetryRing {
    samples_tenths: [u32; RING_CAP],
    len: usize,
    head: usize,
    pub boot_ms: u32,
    pub raf_drift_ms: u32,
    pub step_count: u64,
}

impl Default for TelemetryRing {
    fn default() -> Self {
        Self {
            samples_tenths: [0; RING_CAP],
            len: 0,
            head: 0,
            boot_ms: 0,
            raf_drift_ms: 0,
            step_count: 0,
        }
    }
}

impl TelemetryRing {
    /// Record one active draw duration (in tenths of a millisecond) and rAF drift.
    pub fn record_frame(&mut self, draw_tenths_ms: u32, raf_drift_ms: u32) {
        self.samples_tenths[self.head] = draw_tenths_ms;
        self.head = (self.head + 1) % RING_CAP;
        if self.len < RING_CAP {
            self.len += 1;
        }
        self.raf_drift_ms = raf_drift_ms;
    }

    /// Number of recorded frame samples (`0..=64`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero frame samples have been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn percentile_tenths(&self, pct: usize) -> u32 {
        if self.len == 0 {
            return 0;
        }
        let mut sorted = [0u32; RING_CAP];
        sorted[..self.len].copy_from_slice(&self.samples_tenths[..self.len]);
        sorted[..self.len].sort_unstable();
        let idx = ((self.len - 1) * pct) / 100;
        sorted[idx]
    }

    /// Median draw time in tenths of a millisecond.
    #[must_use]
    pub fn frame_p50_tenths(&self) -> u32 {
        self.percentile_tenths(50)
    }

    /// 95th-percentile draw time in tenths of a millisecond.
    #[must_use]
    pub fn frame_p95_tenths(&self) -> u32 {
        self.percentile_tenths(95)
    }

    /// Format compact ASCII telemetry without `core::fmt`.
    #[must_use]
    pub fn format_metric_ascii(&self) -> String {
        let mut s = String::with_capacity(64);
        s.push_str("boot=");
        push_u64_ascii(&mut s, u64::from(self.boot_ms));
        s.push_str("ms p50=");
        push_tenths_ascii(&mut s, self.frame_p50_tenths());
        s.push_str("ms p95=");
        push_tenths_ascii(&mut s, self.frame_p95_tenths());
        s.push_str("ms drift=");
        push_u64_ascii(&mut s, u64::from(self.raf_drift_ms));
        s.push_str("ms steps=");
        push_u64_ascii(&mut s, self.step_count);
        s
    }
}

/// Deterministic integer-clock terminal player.
#[derive(Debug, Clone)]
pub struct TerminalPlayer {
    tape: TermTape,
    elapsed_ms: u64,
    speed_x10: u16,
    paused: bool,
    looping: bool,
    applied_frames: usize,
    typing_chars_shown: usize,
    grid: Vec<Cell>,
    cursor_row: u8,
    cursor_col: u8,
    last_prompt: String,
    last_render_key: Option<RenderKey>,
    dirty: bool,
    pub telemetry: TelemetryRing,
}

impl TerminalPlayer {
    /// Construct a new player initialized to `elapsed_ms = 0` with an empty grid.
    #[must_use]
    pub fn new(tape: TermTape) -> Self {
        let cap = usize::from(tape.cols) * usize::from(tape.rows);
        let mut player = Self {
            tape,
            elapsed_ms: 0,
            speed_x10: 10,
            paused: false,
            looping: true,
            applied_frames: 0,
            typing_chars_shown: 0,
            grid: vec![Cell::BLANK; cap],
            cursor_row: 0,
            cursor_col: 0,
            last_prompt: String::new(),
            last_render_key: None,
            dirty: true,
            telemetry: TelemetryRing::default(),
        };
        player.advance_due_frames();
        player
    }

    /// Borrow the underlying [`TermTape`].
    #[must_use]
    pub const fn tape(&self) -> &TermTape {
        &self.tape
    }

    /// Current integer clock in milliseconds.
    #[must_use]
    pub const fn elapsed_ms(&self) -> u64 {
        self.elapsed_ms
    }

    /// Current playback speed in tenths (`10` = `1.0x`).
    #[must_use]
    pub const fn speed_x10(&self) -> u16 {
        self.speed_x10
    }

    /// Whether playback is currently paused.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Whether the grid/cursor changed since the last [`Self::mark_drawn`].
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Current cursor position `(row, col)`.
    #[must_use]
    pub const fn cursor(&self) -> (u8, u8) {
        (self.cursor_row, self.cursor_col)
    }

    /// Cursor blink phase (`true` = visible).
    #[must_use]
    pub const fn cursor_blink_phase(&self) -> bool {
        ((self.elapsed_ms / CURSOR_BLINK_MS) & 1) == 0
    }

    /// Most recent `Prompt` command text (stripped of leading `$ ` when present).
    #[must_use]
    pub fn active_prompt(&self) -> &str {
        self.last_prompt
            .strip_prefix("$ ")
            .unwrap_or(&self.last_prompt)
    }

    /// Set playback speed in tenths (`5..=40`, clamped).
    pub fn set_speed_x10(&mut self, speed_x10: u16) {
        self.speed_x10 = speed_x10.clamp(MIN_SPEED_X10, MAX_SPEED_X10);
    }

    /// Set paused state.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// Toggle paused state and return the new `paused` value.
    pub fn toggle_pause(&mut self) -> bool {
        self.paused = !self.paused;
        self.paused
    }

    /// Enable or disable automatic looping.
    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
    }

    /// Reset playback clock, grid, and dirty state bit-identically to frame 0.
    pub fn reset(&mut self) {
        self.elapsed_ms = 0;
        self.applied_frames = 0;
        self.typing_chars_shown = 0;
        self.clear_grid();
        self.last_prompt.clear();
        self.last_render_key = None;
        self.dirty = true;
        self.advance_due_frames();
    }

    /// Mark the current render state as drawn so unchanged ticks skip redraw.
    pub fn mark_drawn(&mut self) {
        self.last_render_key = Some(self.current_render_key());
        self.dirty = false;
    }

    fn current_render_key(&self) -> RenderKey {
        RenderKey {
            frame_idx: self.applied_frames,
            typing_chars_shown: self.typing_chars_shown,
            cursor_row: self.cursor_row,
            cursor_col: self.cursor_col,
            cursor_blink_phase: self.cursor_blink_phase(),
        }
    }

    fn update_dirty(&mut self) {
        let key = self.current_render_key();
        if self.last_render_key != Some(key) {
            self.dirty = true;
        }
    }

    /// Advance the deterministic integer clock by `raw_dt_ms` (clamped to `<= 50 ms`).
    ///
    /// Returns `true` when the Canvas2D surface needs to be redrawn.
    pub fn tick(&mut self, raw_dt_ms: u64) -> bool {
        if self.paused {
            return self.dirty;
        }
        let clamped = raw_dt_ms.min(MAX_DT_MS);
        let scaled = (clamped * u64::from(self.speed_x10)) / 10;
        self.elapsed_ms = self.elapsed_ms.saturating_add(scaled);
        self.telemetry.step_count = self.telemetry.step_count.saturating_add(1);

        let loop_end = self.total_duration_ms();
        if self.looping && loop_end > 0 && self.elapsed_ms >= loop_end {
            self.reset();
            return self.dirty;
        }

        self.advance_due_frames();
        self.update_dirty();
        self.dirty
    }

    /// Advance immediately to the next frame (works while paused or playing).
    pub fn step_next(&mut self) -> bool {
        if self.applied_frames >= self.tape.frames.len() {
            if self.looping {
                self.reset();
            }
            return self.dirty;
        }
        let next_at = u64::from(self.tape.frames[self.applied_frames].at_ms);
        let frame_dur = frame_typing_duration_ms(&self.tape.frames[self.applied_frames]);
        self.elapsed_ms = next_at.saturating_add(frame_dur);
        self.telemetry.step_count = self.telemetry.step_count.saturating_add(1);
        self.advance_due_frames();
        self.update_dirty();
        self.dirty
    }

    /// Total duration of one full loop in milliseconds (including `loop_pause_ms`).
    #[must_use]
    pub fn total_duration_ms(&self) -> u64 {
        let Some(last) = self.tape.frames.last() else {
            return 0;
        };
        u64::from(last.at_ms)
            .saturating_add(frame_typing_duration_ms(last))
            .saturating_add(u64::from(self.tape.loop_pause_ms))
    }

    fn advance_due_frames(&mut self) {
        while self.applied_frames < self.tape.frames.len() {
            let at_ms = u64::from(self.tape.frames[self.applied_frames].at_ms);
            if self.elapsed_ms < at_ms {
                break;
            }
            let op = self.tape.frames[self.applied_frames].op;
            let style = self.tape.frames[self.applied_frames].style;
            let cadence = u64::from(self.tape.frames[self.applied_frames].typing_ms_per_char);
            let text_len_chars = self.tape.frames[self.applied_frames].text.chars().count();

            if op == FrameOp::Clear {
                self.clear_grid();
                self.applied_frames += 1;
                self.typing_chars_shown = 0;
                continue;
            }

            if op == FrameOp::Prompt && self.typing_chars_shown == 0 {
                self.last_prompt = self.tape.frames[self.applied_frames].text.clone();
            }

            let elapsed_in_frame = self.elapsed_ms.saturating_sub(at_ms);
            let target_chars = elapsed_in_frame
                .checked_div(cadence)
                .map_or(text_len_chars, |q| {
                    usize::try_from(q)
                        .map_or(text_len_chars, |v| v.saturating_add(1).min(text_len_chars))
                });

            if target_chars > self.typing_chars_shown {
                let slice: Vec<char> = self.tape.frames[self.applied_frames]
                    .text
                    .chars()
                    .skip(self.typing_chars_shown)
                    .take(target_chars - self.typing_chars_shown)
                    .collect();
                for ch in slice {
                    self.put_char(ch, style);
                }
                self.typing_chars_shown = target_chars;
            }

            if self.typing_chars_shown < text_len_chars {
                break;
            }
            self.newline();
            self.applied_frames += 1;
            self.typing_chars_shown = 0;
        }
    }

    fn clear_grid(&mut self) {
        self.grid.fill(Cell::BLANK);
        self.cursor_row = 0;
        self.cursor_col = 0;
    }

    fn put_char(&mut self, ch: char, style: Style) {
        if ch == '\n' {
            self.newline();
            return;
        }
        let cols = usize::from(self.tape.cols);
        if usize::from(self.cursor_col) >= cols {
            self.newline();
        }
        let idx = usize::from(self.cursor_row) * cols + usize::from(self.cursor_col);
        self.grid[idx] = Cell { ch, style };
        self.cursor_col = self.cursor_col.saturating_add(1);
    }

    fn newline(&mut self) {
        self.cursor_col = 0;
        let last_row = self.tape.rows.saturating_sub(1);
        if self.cursor_row < last_row {
            self.cursor_row += 1;
        } else {
            self.scroll_up_one();
        }
    }

    fn scroll_up_one(&mut self) {
        let cols = usize::from(self.tape.cols);
        let rows = usize::from(self.tape.rows);
        if rows <= 1 {
            self.grid.fill(Cell::BLANK);
            return;
        }
        self.grid.copy_within(cols.., 0);
        let start = (rows - 1) * cols;
        self.grid[start..].fill(Cell::BLANK);
    }

    /// Coalesce adjacent non-blank same-style cells per row into minimal [`RowSpan`]s.
    #[must_use]
    pub fn row_spans(&self) -> Vec<RowSpan> {
        let cols = usize::from(self.tape.cols);
        let rows = usize::from(self.tape.rows);
        let mut spans = Vec::with_capacity(rows * 2);
        for r in 0..rows {
            let row_slice = &self.grid[r * cols..(r + 1) * cols];
            collect_row_spans(r as u8, row_slice, &mut spans);
        }
        spans
    }

    /// Compact ASCII status readout without `core::fmt`.
    #[must_use]
    pub fn readout_ascii(&self) -> String {
        let mut s = String::with_capacity(48);
        s.push_str("frame=");
        push_u64_ascii(&mut s, self.applied_frames as u64);
        s.push('/');
        push_u64_ascii(&mut s, self.tape.frames.len() as u64);
        s.push_str(" speed=");
        push_tenths_ascii(&mut s, u32::from(self.speed_x10));
        s.push_str("x state=");
        s.push_str(if self.paused { "PAUSE" } else { "PLAY" });
        s
    }
}

fn frame_typing_duration_ms(frame: &TapeFrame) -> u64 {
    let cadence = u64::from(frame.typing_ms_per_char);
    if cadence == 0 {
        return 0;
    }
    let chars = frame.text.chars().count() as u64;
    chars.saturating_mul(cadence)
}

fn collect_row_spans(row: u8, cells: &[Cell], out: &mut Vec<RowSpan>) {
    let mut col = 0usize;
    while col < cells.len() {
        if cells[col].ch == ' ' {
            col += 1;
            continue;
        }
        let style = cells[col].style;
        let start = col;
        let mut text = String::new();
        while col < cells.len() && cells[col].style == style {
            text.push(cells[col].ch);
            col += 1;
        }
        let trimmed = text.trim_end_matches(' ');
        out.push(RowSpan {
            row,
            col_start: start as u8,
            style,
            text: trimmed.to_string(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_tape() -> TermTape {
        TermTape {
            cols: 40,
            rows: 4,
            loop_pause_ms: 200,
            transcript_sha256: [0x11; 32],
            frames: vec![
                TapeFrame {
                    at_ms: 0,
                    op: FrameOp::Prompt,
                    style: Style::Accent,
                    typing_ms_per_char: 20,
                    text: "$ apr check".to_string(),
                },
                TapeFrame {
                    at_ms: 300,
                    op: FrameOp::Line,
                    style: Style::Ok,
                    typing_ms_per_char: 0,
                    text: "PASS: ok".to_string(),
                },
                TapeFrame {
                    at_ms: 400,
                    op: FrameOp::Line,
                    style: Style::Info,
                    typing_ms_per_char: 0,
                    text: "line-2".to_string(),
                },
                TapeFrame {
                    at_ms: 500,
                    op: FrameOp::Line,
                    style: Style::Warn,
                    typing_ms_per_char: 0,
                    text: "line-3\nline-4".to_string(),
                },
                TapeFrame {
                    at_ms: 600,
                    op: FrameOp::Clear,
                    style: Style::Default,
                    typing_ms_per_char: 0,
                    text: String::new(),
                },
            ],
        }
    }

    #[test]
    fn deterministic_replay_dirty_gating_and_row_spans() {
        let mut p1 = TerminalPlayer::new(demo_tape());
        let mut p2 = TerminalPlayer::new(demo_tape());
        assert_eq!(p1.tape().cols, 40);
        assert!(p1.is_dirty());
        assert_eq!(p1.active_prompt(), "apr check");
        p1.mark_drawn();
        assert!(!p1.is_dirty());

        // Small tick within same typing char and blink phase must stay clean (dirty == false)
        assert!(!p1.tick(5));
        assert_eq!(p1.elapsed_ms(), 5);

        // Large dt_ms is clamped to MAX_DT_MS (50)
        assert!(p1.tick(999));
        assert_eq!(p1.elapsed_ms(), 55);

        // Identical sequence produces bit-identical row spans
        p2.mark_drawn();
        p2.tick(5);
        p2.tick(999);
        assert_eq!(p1.row_spans(), p2.row_spans());
        assert_eq!(p1.cursor(), p2.cursor());

        // Advance through all lines + scrolling + clear + loop wrap
        for _ in 0..30 {
            if p1.tick(50) {
                let spans = p1.row_spans();
                assert!(spans.len() <= 8);
                p1.mark_drawn();
            }
        }
        assert_eq!(p1.total_duration_ms(), 800);
    }

    #[test]
    fn controls_pause_step_speed_loop_and_single_row_scroll() {
        let mut p = TerminalPlayer::new(demo_tape());
        p.set_speed_x10(20);
        assert_eq!(p.speed_x10(), 20);
        assert_eq!(p.readout_ascii(), "frame=0/5 speed=2.0x state=PLAY");

        assert!(p.toggle_pause());
        assert!(p.is_paused());
        assert_eq!(p.readout_ascii(), "frame=0/5 speed=2.0x state=PAUSE");
        p.mark_drawn();
        assert!(!p.tick(50));

        // Step works while paused
        assert!(p.step_next());
        p.set_paused(false);
        p.set_looping(false);
        for _ in 0..8 {
            p.step_next();
        }
        // Step when finished with looping=true wraps back to 0
        p.set_looping(true);
        p.step_next();
        assert_eq!(p.elapsed_ms(), 0);

        // Single-row scroll and line wrapping coverage
        let wrap_tape = TermTape {
            cols: 5,
            rows: 1,
            loop_pause_ms: 0,
            transcript_sha256: [0; 32],
            frames: vec![TapeFrame {
                at_ms: 0,
                op: FrameOp::Line,
                style: Style::Default,
                typing_ms_per_char: 0,
                text: "abcdef".to_string(),
            }],
        };
        let wp = TerminalPlayer::new(wrap_tape);
        assert_eq!(wp.row_spans().len(), 0);

        // Empty tape total_duration_ms == 0
        let empty = TermTape {
            cols: 10,
            rows: 2,
            loop_pause_ms: 0,
            transcript_sha256: [0; 32],
            frames: Vec::new(),
        };
        let ep = TerminalPlayer::new(empty);
        assert_eq!(ep.total_duration_ms(), 0);

        // Multi-line typed frame where cursor_col matches across rows must still mark dirty
        let ml_tape = TermTape {
            cols: 20,
            rows: 4,
            loop_pause_ms: 500,
            transcript_sha256: [0; 32],
            frames: vec![TapeFrame {
                at_ms: 0,
                op: FrameOp::Prompt,
                style: Style::Accent,
                typing_ms_per_char: 20,
                text: "a\nb".to_string(),
            }],
        };
        let mut mp = TerminalPlayer::new(ml_tape);
        assert_eq!(mp.cursor(), (0, 1));
        mp.mark_drawn();
        // Advance 40ms -> types '\n' and 'b': cursor moves from (0, 1) to (1, 1) (same cursor_col!)
        assert!(mp.tick(40));
        assert_eq!(mp.cursor(), (2, 0));
    }

    #[test]
    fn telemetry_ring_percentiles_and_ascii_formatter() {
        let mut ring = TelemetryRing::default();
        assert!(ring.is_empty());
        assert_eq!(ring.len(), 0);
        assert_eq!(ring.frame_p50_tenths(), 0);
        assert_eq!(ring.frame_p95_tenths(), 0);

        ring.boot_ms = 14;
        ring.step_count = 42;
        for i in 1..=80u32 {
            ring.record_frame(i * 2, 1);
        }
        assert!(!ring.is_empty());
        assert_eq!(ring.len(), RING_CAP);
        assert!(ring.frame_p50_tenths() > 0);
        assert!(ring.frame_p95_tenths() >= ring.frame_p50_tenths());
        let metric = ring.format_metric_ascii();
        assert!(metric.starts_with("boot=14ms p50="));
        assert!(metric.ends_with("drift=1ms steps=42"));
    }
}
