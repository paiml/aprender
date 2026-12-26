/-!
# APR Fine-Tuning Contract Theorems (`apr-finetune-v1`)
Discharges `AF-INV-001`..`AF-POST-006` in `contracts/aprender/apr-finetune-v1.yaml` aligned with
`crates/aprender-train-lora/src/{memory.rs,merge.rs,lib.rs}`. Pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.Training.AprFinetune
def validateRank (rank hiddenDim : Nat) : Option Nat :=
  if 1 ≤ rank ∧ rank ≤ hiddenDim / 8 then some rank else none
def defaultAlpha (rank : Nat) : Nat := rank * 2
/-- `AF-INV-001` & `AF-INV-003`: exact iff `validateRank rank hiddenDim = some r ↔ r = rank ∧ 1 ≤ r ≤ hiddenDim / 8`,
    rank 0 is rejected, and `defaultAlpha rank = 2 * rank` has exact ratio 2 for `rank > 0`. -/
theorem rank_bounds_and_alpha_ratio (rank hiddenDim : Nat) :
    (∀ r, validateRank rank hiddenDim = some r ↔ r = rank ∧ 1 ≤ r ∧ r ≤ hiddenDim / 8) ∧
    validateRank 0 hiddenDim = none ∧
    (rank > 0 → defaultAlpha rank / rank = 2 ∧ defaultAlpha rank % rank = 0 ∧ defaultAlpha rank > 0) := by
  refine ⟨fun r => ⟨fun h => ?_, fun ⟨heq, h1, h2⟩ => by subst heq; simp [validateRank, h1, h2]⟩,
    by simp [validateRank],
    fun hr => by unfold defaultAlpha; exact ⟨Nat.mul_div_cancel_left 2 hr, Nat.mul_mod_right rank 2, by omega⟩⟩
  unfold validateRank at h; split at h
  · rename_i hcond; cases h; exact ⟨rfl, hcond.1, hcond.2⟩
  · cases h
structure PlannerConfig where
  modelParams : Nat
  hiddenDim : Nat
  numLayers : Nat
  batchSize : Nat
  seqLen : Nat
def adapterAndOptBytes (cfg : PlannerConfig) (rank : Nat) : Nat :=
  let p := cfg.hiddenDim * rank * 2 * 4 * cfg.numLayers; p * 2 + p * 8
def activationBytes (cfg : PlannerConfig) : Nat := cfg.batchSize * cfg.seqLen * cfg.hiddenDim * 2 * 2 * cfg.numLayers
def loraVram (cfg : PlannerConfig) (rank : Nat) : Nat := cfg.modelParams * 2 + adapterAndOptBytes cfg rank + activationBytes cfg
def qloraVram (cfg : PlannerConfig) (rank bits : Nat) : Nat := cfg.modelParams * bits / 8 + adapterAndOptBytes cfg rank + activationBytes cfg
def vramFits (est avail : Nat) : Prop := est * 100 ≤ avail * 95
/-- `AF-INV-002`: 95% VRAM headroom `vramFits`, QLoRA strict reduction, and downward closure in `rank`. -/
theorem vram_feasibility (cfg : PlannerConfig) (rank bits avail : Nat) :
    (cfg.modelParams > 0 → bits < 16 → qloraVram cfg rank bits < loraVram cfg rank) ∧
    (vramFits (loraVram cfg rank) avail → cfg.modelParams > 0 → bits < 16 →
      qloraVram cfg rank bits * 100 < avail * 95) ∧
    (cfg.modelParams = 0 → qloraVram cfg rank bits = loraVram cfg rank) ∧
    (∀ r2, rank ≤ r2 → loraVram cfg rank ≤ loraVram cfg r2 ∧
      (vramFits (loraVram cfg r2) avail → vramFits (loraVram cfg rank) avail)) := by
  have hlt : cfg.modelParams > 0 → bits < 16 → qloraVram cfg rank bits < loraVram cfg rank := by
    intro hP hB; unfold qloraVram loraVram
    have hmul : cfg.modelParams * bits < cfg.modelParams * 16 := Nat.mul_lt_mul_of_pos_left hB hP
    have hdiv : cfg.modelParams * bits / 8 < cfg.modelParams * 2 := by omega
    omega
  refine ⟨hlt, fun hfit hP hB => ?_, fun hZ => by simp [qloraVram, loraVram, hZ], fun r2 hr => ?_⟩
  · have h := hlt hP hB; unfold vramFits at hfit; omega
  · have hle : loraVram cfg rank ≤ loraVram cfg r2 := by
      unfold loraVram adapterAndOptBytes; dsimp only
      have h1 : cfg.hiddenDim * rank ≤ cfg.hiddenDim * r2 := Nat.mul_le_mul_left _ hr
      have h2 : cfg.hiddenDim * rank * 2 * 4 * cfg.numLayers ≤ cfg.hiddenDim * r2 * 2 * 4 * cfg.numLayers :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h1))
      omega
    exact ⟨hle, fun hfit => by unfold vramFits at *; omega⟩
structure Matrix where
  rows : Nat
  cols : Nat
  data : List Int
  hLen : data.length = rows * cols
def loraDeltaAt (a b : List Int) (rank dIn row col : Nat) : Int :=
  (List.range rank).foldl (fun acc k => acc + b.getD (row * rank + k) 0 * a.getD (k * dIn + col) 0) 0
def mergeMatrix (base a b : Matrix) (scale alpha : Int) (rank : Nat) : Matrix :=
  let sf := scale * alpha / (rank : Int)
  let merged := base.data.mapIdx fun idx w =>
    w + sf * loraDeltaAt a.data b.data rank base.cols (idx / base.cols) (idx % base.cols)
  { rows := base.rows, cols := base.cols, data := merged, hLen := by simp [merged, base.hLen] }
/-- `AF-POST-004` & `AF-POST-006`: for positive `rank > 0`, LoRA merge preserves matrix shape
    and is exact identity at `alpha = 0` (no `0 / 0` reliance). -/
theorem merge_tensor_shape_and_identity (base a b : Matrix) (scale alpha : Int) (rank : Nat)
    (hRank : 0 < rank) :
    (mergeMatrix base a b scale alpha rank).rows = base.rows ∧
    (mergeMatrix base a b scale alpha rank).cols = base.cols ∧
    (mergeMatrix base a b scale alpha rank).data.length = base.data.length ∧
    mergeMatrix base a b scale 0 rank = base := by
  refine ⟨by simp [mergeMatrix], by simp [mergeMatrix], by simp [mergeMatrix], ?_⟩
  have _ : (0 : Int) < (rank : Int) := by omega
  cases base with
  | mk rows cols data hLen =>
    simp only [mergeMatrix, Int.mul_zero, Int.zero_ediv, Int.zero_mul, Int.add_zero]
    congr 1; exact List.ext_getElem (by simp) (fun i _ _ => by simp)
inductive FinetuneMethod where | full | lora | qlora | auto deriving DecidableEq
def FinetuneMethod.toTag : FinetuneMethod → String | .full => "full" | .lora => "lora" | .qlora => "qlora" | .auto => "auto"
def FinetuneMethod.fromTag : String → Option FinetuneMethod
  | "full" => some .full | "lora" => some .lora | "qlora" => some .qlora | "auto" => some .auto | _ => none
structure CheckpointConfig where
  rank : Nat
  alpha : Int
  method : FinetuneMethod
  deriving DecidableEq
structure AprMetadata where
  loraRank : Nat
  loraAlpha : Int
  methodTag : String
  deriving DecidableEq
def writeCheckpoint (cfg : CheckpointConfig) : AprMetadata := ⟨cfg.rank, cfg.alpha, cfg.method.toTag⟩
def readCheckpoint (md : AprMetadata) : Option CheckpointConfig :=
  match FinetuneMethod.fromTag md.methodTag with | some m => some ⟨md.loraRank, md.loraAlpha, m⟩ | none => none
/-- `AF-POST-005`: checkpoint rank/alpha/method roundtrips exactly through APR metadata. -/
theorem checkpoint_roundtrip (cfg : CheckpointConfig) : readCheckpoint (writeCheckpoint cfg) = some cfg := by
  cases cfg with | mk r a m => cases m <;> rfl
end ProvableContracts.Theorems.Training.AprFinetune
