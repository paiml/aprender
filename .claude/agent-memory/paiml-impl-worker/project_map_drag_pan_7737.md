---
name: map drag pan sign + history refusal reach (PMAT-7737)
description: Interaction::drag in aprender-present-core map/interact.rs; pan sign convention; why pan does not roll back layers on a history refusal
metadata:
  type: project
---

`Interaction::drag(prev, next, now_ms)` pans by `next - prev` through the private `pan`. Sign: `Camera2D::pan(dx)` moves the centre by `-dx / scale`, so dragging content right by +50 px at scale 10 moves the centre -5 (same as arrow keys, which pass `-PAN_STEP_PX` for ArrowRight).

**Why:** the brief asked for pan to roll back layers when `HistoryPolicy::apply` refuses. `apply` can refuse a camera event only through `encode`, which fails only when the hash exceeds `MAX_URL_LEN` (4096). A camera-only state from Interaction is at most about 1.7 KB (five f64 fields bounded by `check_coord`/`check_zoom`, empty extra), so it is unreachable; `pan` was left unchanged.

**How to apply:** if a future change adds extra keys to Interaction's UrlState, re-check this: a refusal after `layers.handle(Pan)` would leave the camera and repainted caches moved. The fix would sit in urlstate (clone-then-commit or dry-run encode).

Related: [[project_map_tooltip_model_7735]]
