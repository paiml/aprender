# aprender-scene-ir

Zero-leak `#![no_std]` + `alloc` Scene Intermediate Representation for [`aprender`](https://github.com/paiml/aprender) (`APR-STUDIO-UNIFIED-001` — Build Once, Deploy Many).

## Overview

`aprender-scene-ir` is a `TIERS[1]` publishable leaf crate with `libm` as its sole default runtime dependency and `#![deny(unsafe_code)]`. It decouples deterministic simulation (`AprScene`) from rendering delegates (`Wgpu4kPbrDelegate`, `SimdSwDelegate`, `WasmThinDelegate`) via an immutable, zero-allocation-per-frame `ScenePacket` IR.

### Core Modules
- `scene`: `AprScene` trait, `SceneKind`, `SimTick`, `SceneInput`, `StepOutcome`, `Copy` `ContractStatus`, `SceneSnapshot`, `Keyframe`.
- `packet`: `ScenePacketArena`, `ScenePacketRef`, `PacketHeader`, `CameraRig`, `LightingRigId`, flat 3D/2D/path/text/HUD buffers.
- `safety`: `SafeAssetPath` lexical path validator (string only; the loader must still reject symlinks) and checked-`u64` `SceneBudget` schema caps.
- `time`: `CueAnchor`, `Easing`, exact 90 kHz PTS & 48 kHz audio sample math, and 180°-shutter sub-stepping.
- `color`: Sovereign Visual Design System palette (`contracts/visual-theme-v1.yaml`), pre-baked `const` 256-entry OKLab LUTs (`Viridis`, `Cividis`, `RdBu`, `Okabe-Ito`), 12-step OKLCh chroma-bisection gamut mapper, spatial IGN dithering, and 16:9 broadcast safe zones.
- `raster`: Zero-allocation `SimdSwRaster` reference helper, ACES Narkowicz tone mapper, premultiplied `over_linear`, ROI-masked `roi_ssim`, worst `64x64` tile SSIM, and HDR `NaN`/`Inf` firefly checks.

## License

MIT — see [paiml/aprender](https://github.com/paiml/aprender).
