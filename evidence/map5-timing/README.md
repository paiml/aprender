# MAP-5 lab timing (PMAT-7783)

LAB only: run by hand with `scripts/lab/map_lab.sh --timing`. No CI fragment and no workflow change.
One invocation builds the wasm once on kfocus, then runs the lab page twice, back to back, in
headless Chrome on the real clock. Each run writes one receipt here.

- Grid: 10,530 cells (117 columns, 4 px cells).
- Per measurement: 5 warm-up calls, then 50 samples. Each sample is 10 calls closed by a 1-pixel
  `getImageData` readback, which waits for the deferred canvas draws. The total is divided back to
  per-call milliseconds.
- Machine: noah-Lambda-Vector, AMD Ryzen Threadripper 7960X 24-Cores.
- Browser: Google Chrome 157.0.8103.38, headless, `--disable-gpu` (software canvas).
- Commit: `3406bb20645797761215a6662f4456679425ab92`.

| Measurement | Run 1 p50 (ms) | Run 1 p95 (ms) | Run 2 p50 (ms) | Run 2 p95 (ms) |
|---|---|---|---|---|
| pan-blit | 0.030 | 0.050 | 0.030 | 0.040 |
| base-render | 24.640 | 36.400 | 27.680 | 34.580 |
| lens-render | 26.880 | 30.890 | 27.890 | 31.660 |

Receipts: `20261203T094203Z-run1.json`, `20261203T094230Z-run2.json`.

A pan served from the layer cache is about 1/800th of a full repaint, which is the point of
design item 3 (pan blits the cached raster). A full base or lens repaint of all 10,530 cells takes
about 25 to 28 ms at p50 on the software canvas. That is above one 16.7 ms frame, so a lens
switch costs about two frames here. These numbers are a record, not a gate.
