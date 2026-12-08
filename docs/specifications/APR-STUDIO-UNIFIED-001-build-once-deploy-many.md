# `APR-STUDIO-UNIFIED-001` — Build Once, Deploy Many (v2 — Review-Hardened)

> **Status:** **v2 — Ready for Implementation (Phase 1–3 under `/goal`).** Locked via `/grill-me` (5/5 decisions signed off) and hardened against all **4 independent expert reviews**:
> 1. **Reviewer #1 — Neon (`pro`) Adversarial Reviewer** (reconciled `SIM-001` `Renderable`, `SafeAssetLoader` + cardinality caps, rational `dt_ns` clock, `set_param_live` keyframe continuity, `wgpu::Backends::PRIMARY`, full-stream frozen-frame detector, `board-receipt-v2`).
> 2. **Reviewer #2 — Neon (`pro`) Film Engineering Architect** (`Rgba32Float` linear HDR -> ACES -> post-tone-map 2D UI/OKLab LUTs, 12-step OKLCh chroma bisection, deterministic spatial IGN dithering `f(x, y)`, `yuv420p10le` 4K HEVC Main10 `aq-mode=3:no-sao=1`, BT.709 VUI + legal `Y=16` black, `>= 2px/3px` 4:2:0 stroke floors, 93%/90%/12% 16:9 safe zones, 180°-shutter sub-stepping, 48 kHz rational `CueAnchor` A/V sync `<= ±15 ms`).
> 3. **Reviewer #3 — Rust/WASM Performance Architect** (zero-leak crate graph: `aprender-scene-ir` `no_std`+`alloc` `libm`-only leaf crate, `Copy` `ContractStatus { rule_id, residual }`, pre-baked `const` OKLab LUTs, per-kind feature-sliced WASM targets `<= 58,368 B` gz each, `texSubImage2D` / cached `ImageData`, safe baseline `wasm-opt`, WGSL compute RGBA->BT.709 limited-range `YUV420p` 3-slot `MAP_READ` ring cutting 4K PCIe readback `-62.5%` to `746.5 MB/s`).
> 4. **Reviewer #4 — Former Pixar Render Farm Engineer** (USD/Hydra `ScenePacket` IR separating simulation from 3 `RenderDelegate` backends, `checkpoint()/restore()/state_hash()` with full `Pcg64` state, Two-Phase Farm `Prep -> stateless Chunk -> Assemble`, `ChunkKeyV2` BLAKE3 + `fsync`ed `ChunkStore`, analytical SDF derivatives + stateless `hash4(seed, frame_idx, x, y)`, ROI-masked `roi_ssim >= 0.97` + worst-tile `>= 0.90` + `moov < mdat` faststart probe).

---

## 1. USD / Hydra Scene IR Architecture (`crates/aprender-scene-ir`)

Replaces naive `RenderFrame(rgba_u8)` and reconciles `SIM-001` (`Renderable`) into **ONE zero-leak leaf crate** (`#![no_std]` + `alloc`, `#![deny(unsafe_code)]`, **`libm`-only** default deps — zero `serde`, `serde_json`, `serde-saphyr`, `sha2`, `thiserror`, `ahash`, `getrandom`, `wgpu`, `fontdue`, `rayon`, `core::fmt::float`).

```rust
pub trait AprScene {
    fn kind(&self) -> SceneKind; // Sim | Term | Map | Gfx2d | Gfx3d | Game
    fn reset(&mut self, seed: u64);
    fn set_param_live(&mut self, param_id: u16, value: f64) -> Result<(), SceneError>;
    fn apply_keyframe(&mut self, kf: &Keyframe) -> Result<(), SceneError>;
    fn step(&mut self, tick: SimTick, dt_ns: u64, input: &SceneInput) -> StepOutcome;
    fn contract_status(&self) -> ContractStatus; // Ok | Falsified { rule_id: u16, residual: f64 }
    fn repair(&mut self) -> Result<(), u16>; // <= 8 passes, postcondition Ok
    fn checkpoint(&self) -> Result<SceneSnapshot, SceneError>;
    fn restore(&mut self, snap: &SceneSnapshot) -> Result<(), SceneError>;
    fn state_hash(&self) -> [u8; 32]; // deterministic canonical state digest
    fn extract_scene<'a>(&self, theme: &ResolvedTheme, arena: &'a mut ScenePacketArena) -> ScenePacketRef<'a>;
}
```

### Security & Sandboxing (`SafeAssetLoader` + Schema Caps)

PR 1 ships only the string-level `SafeAssetPath` check and the `SceneBudget` caps. `SafeAssetLoader` (symlink, canonicalize, read-cap and SHA-256 checks) is not implemented yet and must land before any asset is read from disk.

- **Path containment:** Forbid absolute paths, `..`, `\`, NUL bytes, and symlinks (`symlink_metadata` chain check); canonicalize inside `scene_root`; cap reads via `File::take(CAP + 1)`; verify SHA-256 on external weights/bundles.
- **Hard schema caps (checked `u64` math):** `MAX_YAML_BYTES = 1 MiB` (via `serde-saphyr` only, zero `serde_yaml`), `MAX_RESOLUTION = 3840×2160` (`<= 132,710,400 B` framebuffer: one 4K linear `f32` RGBA frame), `1 <= fps <= 240`, `0 < duration_sec <= 3600`, `MAX_BODIES <= 256`, `MAX_COLLISIONS <= 1024`, `MAX_EVENTS <= 64`, `MAX_PARAMS <= 128`, strict ascending finite `at_sec` / rational `CueAnchor` (`Frame | Rational | SrtCue`), reject `NaN`/`Inf`/`zoom <= 0.0`.

---

## 2. Three `RenderDelegate` Backends & Zero-Leak Crate Graph

Only item 1 (`aprender-scene-ir`) ships in PR 1. The three delegate backends below are planned for PR 2 onward and do not exist yet.

1. **`aprender-scene-ir` (`TIERS[1]` publishable leaf, `libm` only):** `AprScene`, `ScenePacket` (flat `instances_3d`, `lights`, `instances_2d`, `path_batches`, `text_runs`, `hud_layer`), pre-baked `const` 256-entry OKLab LUTs (`Viridis`, `Cividis`, `RdBu`, `Okabe-Ito`), 12-step OKLCh chroma-bisection gamut mapper, `Keyframe`/`Easing`. Planned, not in PR 1: a `.simbin` binary decoder, and an optional native-only `compile` feature adding `serde-saphyr` to compile `.apr.yaml` + `contracts/visual-theme-v1.yaml` -> `.simbin`.
2. **Backend 1 — `Wgpu4kPbrDelegate` (`aprender-render-wgpu`, `wgpu = "27"` + `Backends::PRIMARY`):**
   - **Stage A (HDR 3D):** `Rgba32Float` linear light (four `f32` channels, 16 B/px, the format `MAX_FRAMEBUFFER_BYTES` is sized for; PBR metallic-roughness, distance fog, separable bloom, premultiplied `over_linear`).
   - **Stage B (Tone Map):** ACES Filmic (Narkowicz/Hill) applied ONLY to Stage A.
   - **Stage C (2D UI / Typography / LUTs):** Composited post-tone-map in linear space (exact `#f59e0b`/`#10b981`/`#ef4444`/`#38bdf8` & OKLab LUT fidelity) + deterministic spatial IGN dithering `f(x, y)` (1 LSB peak-to-peak, zero temporal seed).
   - **Zero-Stall 4K Readback:** WGSL compute RGBA->BT.709 limited-range (`Y: 16..235`, `UV: 16..240`, `Range::MPEG`) `YUV420p` (`12.44 MB/frame` = `746.5 MB/s` @60fps, `-62.5%` vs RGBA) into a **3-slot async `MAP_READ` staging ring** -> `FileConsumer::encode_avframe()`.
3. **Backend 2 — `SimdSwDelegate` (`aprender-render-sw`, zero `wgpu`):** Pre-allocated row-SIMD `Framebuffer` (`0` per-frame heap allocs) for 2D/UI/vector (`sim`/`term`/`map`/`gfx2d`) and deterministic headless CI.
4. **Backend 3 — `WasmThinDelegate` (Per-Kind Feature-Sliced `<= 58,368 B` gz EACH):** Feature-gated per kind (`kind-sim`, `kind-term`, `kind-map`, `kind-gfx2d`, `kind-gfx3d`, `kind-game`), zero `wgpu`/`serde`/`ahash`/`core::fmt::float`, persistent WebGL2 `texSubImage2D` or cached `ImageData` (`<= 8.4 ms` p95 on SwiftShader, `< 15 ms` cold start), safe baseline `wasm-opt` (never `--all-features`; `WebAssembly.validate() == true`).

---

## 3. Sovereign Visual Design System (`contracts/visual-theme-v1.yaml`) & Broadcast Mastering

- **Color & Dithering:** Linear Rec.709 working space; SDR output (`bt709` primaries, `iec61966-2-1` or `bt709` TRC, `bt709` matrix, `color_range=tv`, legal black `Y=16`, explicit `sws_setColorspaceDetails` + all 4 VUI tags non-`unknown`); optional 4K HDR10 (`yuv420p10le`, `bt2020`, `smpte2084`, `203 nits` diffuse UI white).
- **4:2:0 Chroma-Safe Typography:** `>= 2.0 px` @1080p / `>= 3.0 px` @4K colored strokes; `>= 22px` body / `>= 18px` mono @1080p (`>= 44px / 36px` @4K); `yuv444p` intermediate + Lanczos-3 / Mitchell (`B=1/3, C=1/3`) downsampling.
- **16:9 Broadcast Safe Zones:** Action-Safe `93%` (`[68,38]..[1852,1042]` @1080p), Title-Safe `90%` (`[96,54]..[1824,1026]` @1080p; `[192,108]..[3648,2052]` @4K), Bottom Player Reserve `12%` (`y <= 950` @1080p / `<= 1900` @4K).
- **Encoding Ladder:** 1080p60 `libx264 High@L4.2 crf=16 maxrate=16M bf=2`; **4K60 Master `libx265 Main10@L5.1 yuv420p10le crf=16 maxrate=45M aq-mode=3 no-sao=1`** (+ `libx264 High@L5.2` fallback); AAC-LC 48 kHz Stereo `192 kbps`; in-muxer `movflags=+faststart`, to be verified (`moov_offset < mdat_offset`) by `verify_faststart` in PR 3 (`paiml/rmedia`); this PR ships no muxer or encoder.
- **Two-Phase Deterministic Farm (`rmedia`):**
  - **Phase A (`Prep`):** Sequential `AprScene` sim (`0..N`) -> zstd `ScenePacket` chunks (`150` frames) + boundary `SceneSnapshot`s + `state_hash`.
  - **Phase B (`Chunk`):** Stateless parallel render across workers with `ChunkKeyV2` (BLAKE3) + `fsync`ed `ChunkStore`.
  - **Phase C (`Assemble`):** Bitexact concat (`x264_threads=4`, matching SPS/VUI) + 48 kHz rational `CueAnchor` audio mux (`<= ±15 ms` A/V sync) + Multi-Signal QA (**ROI-masked `roi_ssim >= 0.97`**, worst-tile `>= 0.90`, `0` NaN/fireflies, timeline-aware post-encode frozen-frame falsifier, `moov < mdat` faststart, `board-receipt-v2` supporting `sim|game|term|map|gfx2d|gfx3d|apr_scene`).

---

## 4. Phased Implementation Plan (Under `/goal`)

- **PR 1 (`paiml/aprender`):** Commit canonical `docs/specifications/APR-STUDIO-UNIFIED-001-build-once-deploy-many.md`, `contracts/visual-theme-v1.yaml` (`pv validate`), and `crates/aprender-scene-ir` (`no_std`+`alloc`, `libm`-only leaf crate: `AprScene`, `ScenePacket`, `SafeAssetPath`, `Copy` `ContractStatus`, `Keyframe`/`CueAnchor`, pre-baked OKLab LUTs, 12-step OKLCh bisection, `ScenePacketRef::validate`).
- **PR 2 (`paiml/aprender`):** Implement `crates/aprender-render-sw` (zero-alloc row-SIMD `Framebuffer` + spatial IGN dithering + ROI-SSIM QA) + `apr render` CLI driver.
- **PR 3 (`paiml/rmedia`):** Add `ContentMode::AprScene` (`kind: apr_scene`) + BT.709 VUI / `Y=16` / `movflags=+faststart` / `verify_faststart` + `board-receipt-v2` (`map|gfx2d|gfx3d|apr_scene` + mastering telemetry) + 1080p/4K MP4 end-to-end proof.
