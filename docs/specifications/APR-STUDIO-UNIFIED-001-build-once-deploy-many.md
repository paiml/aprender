# `APR-STUDIO-UNIFIED-001` — Build Once, Deploy Many (v2 — Review-Hardened)

> **Status:** **v2 — Ready for Implementation (Phase 1–3 under `/goal`).** Locked via `/grill-me` (5/5 decisions signed off) and hardened against all **4 independent expert reviews**:
> 1. **Reviewer #1 — Neon (`pro`) Adversarial Reviewer** (reconciled `SIM-001` `Renderable`, `SafeAssetLoader` + cardinality caps, rational `dt_ns` clock, `set_param_live` keyframe continuity, `wgpu::Backends::PRIMARY`, full-stream frozen-frame detector, `board-receipt-v2`).
> 2. **Reviewer #2 — Neon (`pro`) Film Engineering Architect** (`Rgba32Float` linear HDR -> ACES -> post-tone-map 2D UI/OKLab LUTs, 12-step OKLCh chroma bisection, deterministic spatial IGN dithering `f(x, y)`, `yuv420p10le` 4K HEVC Main10 `aq-mode=3:no-sao=1`, BT.709 VUI + legal `Y=16` black, `>= 2px/3px` 4:2:0 stroke floors, 93%/90%/12% 16:9 safe zones, 180°-shutter sub-stepping, 48 kHz rational `CueAnchor` A/V sync `<= ±15 ms`).
> 3. **Reviewer #3 — Rust/WASM Performance Architect** (zero-leak crate graph: `aprender-scene-ir` `no_std`+`alloc` `libm`-only leaf crate, `Copy` `ContractStatus { rule_id, residual }`, pre-baked `const` OKLab LUTs, per-kind feature-sliced WASM targets `<= 58,368 B` gz each, `texSubImage2D` / cached `ImageData`, safe baseline `wasm-opt`, WGSL compute RGBA->BT.709 limited-range `YUV420p` 3-slot `MAP_READ` ring cutting 4K PCIe readback `-62.5%` to `746.5 MB/s`).
> 4. **Reviewer #4 — Former Pixar Render Farm Engineer** (USD/Hydra `ScenePacket` IR separating simulation from 3 `RenderDelegate` backends, `checkpoint()/restore()/state_hash()` with full `Pcg64` state, Two-Phase Farm `Prep -> stateless Chunk -> Assemble`, `ChunkKeyV2` BLAKE3 + `fsync`ed `ChunkStore`, analytical SDF derivatives + stateless `hash4(seed, frame_idx, x, y)`, ROI-masked `roi_ssim >= 0.97` + worst-tile `>= 0.90` + `moov < mdat` faststart probe).

> **Rev 7 (docs only, 2026-12-12):** render delegates withdrawn from aprender (§2); tone map is Khronos PBR Neutral, not ACES (§3); no 4K HEVC master (§3); `AprScene::step` takes `frame_index`, a Rational `fps`, `seed` and an `EventTape`, not `dt_ns` (scene-ir v2). The four reviews listed above are history: where one names something rev 7 withdraws (4K HEVC Main10, ACES, `dt_ns`, `wgpu` delegates), rev 7 governs. Changelog §5.

---

## 1. USD / Hydra Scene IR Architecture (`crates/aprender-scene-ir`)

Replaces naive `RenderFrame(rgba_u8)` and reconciles `SIM-001` (`Renderable`) into **ONE zero-leak leaf crate** (`#![no_std]` + `alloc`, `#![deny(unsafe_code)]`, **`libm`-only** default deps — zero `serde`, `serde_json`, `serde-saphyr`, `sha2`, `thiserror`, `ahash`, `getrandom`, `wgpu`, `fontdue`, `rayon`, `core::fmt::float`).

```rust
pub trait AprScene {
    fn kind(&self) -> SceneKind; // Sim | Term | Map | Gfx2d | Gfx3d | Game
    fn reset(&mut self, seed: u64);
    fn set_param_live(&mut self, param_id: u16, value: f64) -> Result<(), SceneError>;
    fn apply_keyframe(&mut self, kf: &Keyframe) -> Result<(), SceneError>;
    fn step(&mut self, frame_index: u64, fps: Rational, seed: u64, tape: &EventTape) -> Result<StepOutcome, SceneError>;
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

## 2. Zero-Leak Crate Graph (render backends withdrawn)

Only item 1 (`aprender-scene-ir`) is in aprender. Rendering is the consumer's job; `aprender-scene-ir` is the only interface between the repos.

1. **`aprender-scene-ir` (`TIERS[1]` publishable leaf, `libm` only):** `AprScene`, `ScenePacket` (flat `instances_3d`, `lights`, `instances_2d`, `path_batches`, `text_runs`, `hud_layer`), pre-baked `const` 256-entry OKLab LUTs (`Viridis`, `Cividis`, `RdBu`, `Okabe-Ito`), 12-step OKLCh chroma-bisection gamut mapper, `Keyframe`/`Easing`. Planned, not in PR 1: a `.simbin` binary decoder, and an optional native-only `compile` feature adding `serde-saphyr` to compile `.apr.yaml` + `contracts/visual-theme-v1.yaml` -> `.simbin`.
2. **Withdrawn (rev 7), not built and not planned for aprender:** the `wgpu` 27 delegate (`Wgpu4kPbrDelegate`, `aprender-render-wgpu`), the row-SIMD delegate (`aprender-render-sw`), and the per-kind WASM delegate. Browser drawing is the consumer's WebGL2 package. The tone map is Khronos PBR Neutral (§3), not ACES.

---

## 3. Sovereign Visual Design System (`contracts/visual-theme-v1.yaml`) & Broadcast Mastering

- **Color & Dithering:** Linear Rec.709 working space; SDR output (`bt709` primaries, `iec61966-2-1` or `bt709` TRC, `bt709` matrix, `color_range=tv`, legal black `Y=16`, explicit `sws_setColorspaceDetails` + all 4 VUI tags non-`unknown`).
- **Tone map:** Khronos PBR Neutral. ACES (Narkowicz/Hill) is not used. There is no 4K HDR10 master and no 4K HEVC master (rev 7).
- **4:2:0 Chroma-Safe Typography:** `>= 2.0 px` @1080p / `>= 3.0 px` @4K colored strokes; `>= 22px` body / `>= 18px` mono @1080p (`>= 44px / 36px` @4K); `yuv444p` intermediate + Lanczos-3 / Mitchell (`B=1/3, C=1/3`) downsampling.
- **16:9 Broadcast Safe Zones:** Action-Safe `93%` (`[68,38]..[1852,1042]` @1080p), Title-Safe `90%` (`[96,54]..[1824,1026]` @1080p; `[192,108]..[3648,2052]` @4K), Bottom Player Reserve `12%` (`y <= 950` @1080p / `<= 1900` @4K).
- **Encoding Ladder:** 1080p60 `libx264 High@L4.2 crf=16 maxrate=16M bf=2`; 4K60 `libx264 High@L5.2`, 8-bit (no 4K HEVC master, rev 7); AAC-LC 48 kHz Stereo `192 kbps`; in-muxer `movflags=+faststart`, to be verified (`moov_offset < mdat_offset`) by `verify_faststart` in PR 3 (`paiml/rmedia`); this PR ships no muxer or encoder.
- **Two-Phase Deterministic Farm (`rmedia`):**
  - **Phase A (`Prep`):** Sequential `AprScene` sim (`0..N`) -> zstd `ScenePacket` chunks (`150` frames) + boundary `SceneSnapshot`s + `state_hash`.
  - **Phase B (`Chunk`):** Stateless parallel render across workers with `ChunkKeyV2` (BLAKE3) + `fsync`ed `ChunkStore`.
  - **Phase C (`Assemble`):** Bitexact concat (`x264_threads=4`, matching SPS/VUI) + 48 kHz rational `CueAnchor` audio mux (`<= ±15 ms` A/V sync) + Multi-Signal QA (**ROI-masked `roi_ssim >= 0.97`**, worst-tile `>= 0.90`, `0` NaN/fireflies, timeline-aware post-encode frozen-frame falsifier, `moov < mdat` faststart, `board-receipt-v2` supporting `sim|game|term|map|gfx2d|gfx3d|apr_scene`).

---

## 4. Phased Implementation Plan (Under `/goal`)

- **PR 1 (`paiml/aprender`):** Commit canonical `docs/specifications/APR-STUDIO-UNIFIED-001-build-once-deploy-many.md`, `contracts/visual-theme-v1.yaml` (`pv validate`), and `crates/aprender-scene-ir` (`no_std`+`alloc`, `libm`-only leaf crate: `AprScene`, `ScenePacket`, `SafeAssetPath`, `Copy` `ContractStatus`, `Keyframe`/`CueAnchor`, pre-baked OKLab LUTs, 12-step OKLCh bisection, `ScenePacketRef::validate`).
- **PR 2 (withdrawn, rev 7):** `crates/aprender-render-sw` and the `apr render` driver are not built. Numbering is kept so later references stay valid.
- **PR 3 (`paiml/rmedia`):** Add `ContentMode::AprScene` (`kind: apr_scene`) + BT.709 VUI / `Y=16` / `movflags=+faststart` / `verify_faststart` + `board-receipt-v2` (`map|gfx2d|gfx3d|apr_scene` + mastering telemetry) + 1080p/4K MP4 end-to-end proof.

---

## 5. Changelog

### Rev 7 (2026-12-12, docs only)
- **Render backends withdrawn from aprender (§2, §4 PR 2):** `aprender-render-sw`, the `wgpu` 27 delegate and the per-kind WASM delegate are not built and not planned here. Browser drawing is the consumer's WebGL2 package. Only `aprender-scene-ir` remains in aprender.
- **Tone map (§3):** Khronos PBR Neutral. ACES is not used. The ACES stage in `aprender-scene-ir` is removed (on main).
- **No 4K HEVC master (§3):** the `libx265 Main10` 4K60 master and the 4K HDR10 option are removed. The 8-bit `libx264 High@L5.2` 4K60 rung is kept, as the 4K encode the PR 3 proof uses. The 1080p60 ladder and the 4K safe-zone and typography figures stay.
- **Clock (§1):** `AprScene::step` takes `frame_index: u64`, `fps: Rational`, `seed: u64` and `&EventTape`, replacing `tick` and `dt_ns`, and returns `Result<StepOutcome, SceneError>`. This signature is on main; the scene-ir v2 contract that states it is still in review.
- **Unchanged:** the safety caps, the `libm`-only rule, the two-phase farm and PR 1 and PR 3 scope.
