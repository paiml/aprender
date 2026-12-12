# aprender-scene-ir

`#![no_std]` + `alloc` Scene Intermediate Representation for [`aprender`](https://github.com/paiml/aprender) (`APR-STUDIO-UNIFIED-001` — Build Once, Deploy Many).

## Overview

`aprender-scene-ir` is a leaf crate with `libm` as its only runtime dependency and `#![forbid(unsafe_code)]`. It separates deterministic simulation (`AprScene`) from rendering through an immutable `ScenePacketRef` IR built in a reusable `ScenePacketArena` (buffers keep their capacity across frames, so a frame that fits the reserved capacity appends without allocating). No renderer ships in this crate; `SimdSwRaster` is a scalar reference used for QA.

### Core Modules
- `scene`: `AprScene` trait, `SceneKind`, `SimTick`, `SceneInput`, `StepOutcome`, `Copy` `ContractStatus`, `SceneSnapshot`, `Keyframe`.
- `packet`: `ScenePacketArena`, `ScenePacketRef`, `PacketHeader`, `CameraRig`, `LightingRigId`, flat 3D/2D/path/text/HUD buffers, and `ScenePacketRef::validate`, which enforces the field rules (finite values, PBR ranges, stroke and text floors, HUD safe zones, in-range indexes).
- `safety`: `SafeAssetPath` lexical path validator (string only; the loader must still reject symlinks) and checked-`u64` `SceneBudget` schema caps.
- `time`: `CueAnchor`, `Easing`, exact 90 kHz PTS & 48 kHz audio sample math, and 180°-shutter sub-stepping.
- `color`: Sovereign Visual Design System palette (`contracts/visual-theme-v1.yaml`), pre-baked `const` 256-entry LUTs interpolated in OKLab between anchor colors of `viridis`, `cividis`, `RdBu` and Okabe-Ito (approximations of those maps, not copies), 12-step OKLCh chroma-bisection gamut mapper, spatial IGN dithering (1 LSB peak-to-peak), and 16:9 broadcast safe zones with whole-pixel bounds that match the contract tables, plus stroke and text-size floors.
- `raster`: allocation-free scalar `SimdSwRaster` reference (Stage B is Khronos PBR Neutral via `color::pbr_neutral_tonemap`), premultiplied `over_linear`, `roi_ssim` (mean SSIM over 8x8 windows at stride 4 inside a rectangular ROI), worst `64x64` tile SSIM, and HDR `NaN`/`Inf` firefly checks.

## License

MIT — see [paiml/aprender](https://github.com/paiml/aprender).
