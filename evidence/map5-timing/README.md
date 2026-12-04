# MAP-5 lab timing (PMAT-7783)

LAB only: run by hand with `scripts/lab/map_lab.sh --timing`. The timing harness adds no CI fragment and no workflow change; this PR changes no gate.
One invocation builds the wasm once on kfocus (`scripts/lab/map_lab.sh:5`), then runs the lab page twice, back to back, in
headless Chrome on the real clock on the receipt host (noah-Lambda-Vector). Each run writes one receipt here.

- Grid: 10,530 cells (117 columns, 4 px cells).
- Per measurement: 6 warm-up calls (`WARMUP = 6` in `crates/aprender-present-lib/tests/map_lab/index.html`),
  then 50 samples. Each sample is 10 calls closed by a 1-pixel `getImageData` readback, which waits
  for the deferred canvas draws. The total is divided back to per-call milliseconds.
- Machine: noah-Lambda-Vector, AMD Ryzen Threadripper 7960X 24-Cores.
- Browser: Google Chrome 157.0.8103.38, headless, `--disable-gpu` (software canvas).
- Commit: `72315447012c780487e0ad00c5e8d1152ef0022c` (`723154470`, the pan-blit and timing-log fix).

**Measured under load: not representative.** The load during these two runs (12:19Z and 12:20Z) is
unknown: the receipts predate load recording. A later `uptime` reading at 13:21Z, about an hour
after, showed load average 73 / 186 / 140 on 32 threads; it is context only, not a measurement of
these runs. No idle receipt is committed. `--timing` now
records `load1_before` / `load1_after` and refuses to time when load1 > nproc/4. These receipts will
be replaced by an idle-host run.

The pan-blit path is timed with alternating 1 px and -1 px deltas. The timing check confirms the blit
ran (every `pan_blit` call returned `0,0,0`, so no layer re-rendered). It does not confirm that the
pixels moved.

| Measurement | Run 1 p50 (ms) | Run 1 p95 (ms) | Run 2 p50 (ms) | Run 2 p95 (ms) |
|---|---|---|---|---|
| pan-blit | 0.01 | 0.07 | 0.01 | 0.05 |
| base_render call (full repaint of the active lens) | 51.21 | 73.52 | 59.04 | 82.3 |
| lens_render call (lens switch, then the same repaint) | 56.73 | 90.61 | 59.29 | 79.78 |

Receipts: `20261203T121901Z-run1.json`, `20261203T122006Z-run2.json`.

A pan served from the layer cache is at the timer floor: every receipt value is a multiple of
0.01 ms, which is one 0.1 ms `performance.now()` tick spread over REPS = 10 calls. Both clock reads
are quantized to 0.1 ms, so a sample that reads one tick has a true duration anywhere in (0, 0.2 ms),
and the pan-blit p50 (0.01 ms) only supports "under 0.02 ms per call", not a measurement. The ratio against a full repaint is NOT measured: the repaint rows come from a loaded host (above)
and the pan row is a timer-floor bound, so no "at least N times cheaper" figure is claimed until an
idle-host run replaces these receipts. Design item 3 (pan blits the cached raster) is what the pan row exercises.
Note on the two repaint rows: the lab has one full-paint path. `base_render` and the repaint inside
`lens_render` both paint the active lens's values, so the rows differ only by the lens switch; they are
not a base-layer vs lens-layer comparison.
On these runs, a full
repaint of all 10,530 cells takes about 51 to 59 ms at p50 on the software canvas. That is
about three frames at 16.7 ms, so a lens switch costs about three to four frames here. These numbers
are a record, not a gate.
