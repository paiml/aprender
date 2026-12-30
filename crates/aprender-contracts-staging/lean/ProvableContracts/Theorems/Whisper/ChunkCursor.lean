set_option autoImplicit false

/-!
# PV-WAPR-003: Streaming Chunk-Cursor Soundness (`WAPR-SOVEREIGN-001`)

Pure core Lean 4 proof (zero Mathlib, complete proofs) guaranteeing that every
streaming chunk transition in `whisper.apr` (`src/inference/chunk_cursor.rs`):
1. Never exceeds `maxEncoderFrames` (`chunk_never_exceeds_encoder_limit`).
2. Strictly advances while frames remain (`cursor_strictly_advances`).
3. Never overshoots `totalFrames` (`cursor_never_overshoots`).
-/

namespace ProvableContracts.Theorems.Whisper.ChunkCursor

structure ChunkConfig where
  totalFrames : Nat
  maxEncoderFrames : Nat
  hMaxPos : 0 < maxEncoderFrames

def chunkEnd (cfg : ChunkConfig) (pos : Nat) : Nat :=
  min (pos + cfg.maxEncoderFrames) cfg.totalFrames

def chunkLen (cfg : ChunkConfig) (pos : Nat) : Nat :=
  chunkEnd cfg pos - pos

/-- Advance by decoded progress, clamped to `[1, chunkLen]` while frames remain. -/
def nextPos (cfg : ChunkConfig) (pos decodedFrames : Nat) : Nat :=
  if pos < cfg.totalFrames then
    pos + max 1 (min decodedFrames (chunkLen cfg pos))
  else
    cfg.totalFrames

/-- Every emitted chunk strictly respects the encoder frame limit. -/
theorem chunk_never_exceeds_encoder_limit (cfg : ChunkConfig) (pos : Nat) :
    chunkLen cfg pos ≤ cfg.maxEncoderFrames := by
  unfold chunkLen chunkEnd
  have h1 : min (pos + cfg.maxEncoderFrames) cfg.totalFrames ≤ pos + cfg.maxEncoderFrames :=
    Nat.min_le_left _ _
  omega

/-- While audio frames remain, the chunk cursor strictly advances (no zero-progress stall). -/
theorem cursor_strictly_advances (cfg : ChunkConfig) (pos decodedFrames : Nat)
    (hRem : pos < cfg.totalFrames) :
    pos < nextPos cfg pos decodedFrames := by
  unfold nextPos
  simp [hRem]
  omega

/-- Cursor never overshoots `totalFrames` when advancing from a valid position. -/
theorem cursor_never_overshoots (cfg : ChunkConfig) (pos decodedFrames : Nat)
    (hValid : pos ≤ cfg.totalFrames) :
    nextPos cfg pos decodedFrames ≤ cfg.totalFrames := by
  unfold nextPos chunkLen chunkEnd
  split
  · rename_i hRem
    have hMax : 0 < cfg.maxEncoderFrames := cfg.hMaxPos
    omega
  · exact Nat.le_refl cfg.totalFrames

end ProvableContracts.Theorems.Whisper.ChunkCursor
