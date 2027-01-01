/-
  EmbeddingGemma 2 Forward Pass (contracts/embeddinggemma2-forward-v1.yaml)
  Models: crates/aprender-serve/src/gguf/inference/forward/forward_embedding_gemma2.rs
          (`EmbeddingGemma2::embed`, `truncate_to`, `unit_length`) and
          `crates/aprender-serve/src/model_kind.rs` (`layer_attention_kinds`).
  Proves all 9 analytic POs (EG2-INV-001..009); EG2-EQ-010 (oracle parity) left open.

  ## Not Proved
  - `EG2-EQ-010` (empirical cosine parity against external llama.cpp golden vectors).
  - IEEE-754 `f32`/`f64` rounding, quantization noise, and overflow/NaN guards.
  - Full trunk layers (RMSNorm, NEOX RoPE, multi-head QKV, per-layer branch) are abstracted
    to layer-kind, attention-mask, gated-FFN, pooling, projection, and L2 invariants.
-/
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
namespace ProvableContracts.Theorems.Inference.EmbeddingGemma2Forward
open Finset

inductive LayerKind where | local | global deriving DecidableEq
def maxWidth {n : Nat} (widths : Fin n → Nat) (hn : 0 < n) : Nat := Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ widths
def layerKindAt {n : Nat} (widths : Fin n → Nat) (hn : 0 < n) (l : Fin n) : LayerKind :=
  if widths l = maxWidth widths hn then .global else .local

/-- **EG2-INV-001** (`equations.layer_attention_kind`): permutation-equivariant and yields both kinds. -/
theorem eg2f_layer_kind_from_file {n : Nat} (widths : Fin n → Nat) (hn : 0 < n)
    (σ : Equiv.Perm (Fin n)) (i₁ i₂ : Fin n) (hne : widths i₁ ≠ widths i₂) :
    (∀ l : Fin n, layerKindAt (widths ∘ σ) hn l = layerKindAt widths hn (σ l)) ∧
    (∃ g : Fin n, layerKindAt widths hn g = .global) ∧
    (∃ l : Fin n, layerKindAt widths hn l = .local) := by
  have hmax : maxWidth (widths ∘ σ) hn = maxWidth widths hn := by
    unfold maxWidth; apply le_antisymm
    · exact Finset.sup'_le _ _ fun b _ => Finset.le_sup' widths (Finset.mem_univ (σ b))
    · exact Finset.sup'_le _ _ fun b _ => by simpa using Finset.le_sup' (widths ∘ σ) (Finset.mem_univ (σ.symm b))
  refine ⟨fun l => by simp [layerKindAt, hmax], ?_, ?_⟩
  · obtain ⟨g, _, hg⟩ := Finset.exists_mem_eq_sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ widths
    exact ⟨g, by simp [layerKindAt, maxWidth, hg]⟩
  · by_cases h1 : widths i₁ = maxWidth widths hn
    · exact ⟨i₂, by simp [layerKindAt, show widths i₂ ≠ maxWidth widths hn by omega]⟩
    · exact ⟨i₁, by simp [layerKindAt, h1]⟩
noncomputable def localAttnWeight {n : Nat} (scores : Fin n → Fin n → ℝ) (W : Nat) (i j : Fin n) : ℝ :=
  let win := Finset.univ.filter (fun k : Fin n => Int.natAbs ((i : Int) - k) ≤ W / 2)
  if Int.natAbs ((i : Int) - j) ≤ W / 2 then Real.exp (scores i j) / ∑ k ∈ win, Real.exp (scores i k) else 0
/-- **EG2-INV-002** (`equations.local_attention`): symmetric half-width `h = W / 2` mask + partition of unity. -/
theorem eg2f_local_attention_window {n : Nat} (scores : Fin n → Fin n → ℝ) (W : Nat) (i j : Fin n) :
    (Int.natAbs ((i : Int) - j) > W / 2 → localAttnWeight scores W i j = 0) ∧
    (Int.natAbs ((i : Int) - j) ≤ W / 2 → localAttnWeight scores W i j > 0) ∧
    (Int.natAbs ((i : Int) - j) ≤ W / 2 ↔ Int.natAbs ((j : Int) - i) ≤ W / 2) ∧
    (∑ k : Fin n, localAttnWeight scores W i k = 1) := by
  set win := Finset.univ.filter (fun k : Fin n => Int.natAbs ((i : Int) - k) ≤ W / 2)
  have hpos : 0 < ∑ k ∈ win, Real.exp (scores i k) := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, by simp [win]⟩
  refine ⟨fun hgt => by unfold localAttnWeight; dsimp only; exact if_neg (Nat.not_le.mpr hgt),
    fun hle => by unfold localAttnWeight; dsimp only; rw [if_pos hle]; exact div_pos (Real.exp_pos _) hpos,
    by rw [show Int.natAbs ((i : Int) - j) = Int.natAbs ((j : Int) - i) by rw [← Int.natAbs_neg, neg_sub]], ?_⟩
  unfold localAttnWeight; dsimp only; rw [← Finset.sum_filter]
  simp_rw [div_eq_mul_inv, ← Finset.sum_mul]; exact mul_inv_cancel₀ (ne_of_gt hpos)
noncomputable def globalAttnWeight {n : Nat} (scores : Fin n → Fin n → ℝ) (isReal : Fin n → Bool) (i j : Fin n) : ℝ :=
  let reals := Finset.univ.filter (fun k : Fin n => isReal k = true)
  if isReal j = true then Real.exp (scores i j) / ∑ k ∈ reals, Real.exp (scores i k) else 0
/-- **EG2-INV-003** (`equations.global_attention`): bidirectional positive weights on real tokens. -/
theorem eg2f_global_attention_bidirectional {n : Nat} (scores : Fin n → Fin n → ℝ) (isReal : Fin n → Bool)
    (i j p : Fin n) (hi : isReal i = true) (hj : isReal j = true) (hp : isReal p = false) :
    globalAttnWeight scores isReal i j > 0 ∧ globalAttnWeight scores isReal j i > 0 ∧
    globalAttnWeight scores isReal i p = 0 ∧ (∑ k : Fin n, globalAttnWeight scores isReal i k = 1) := by
  set reals := Finset.univ.filter (fun k : Fin n => isReal k = true)
  have hsum : ∀ q : Fin n, 0 < ∑ k ∈ reals, Real.exp (scores q k) :=
    fun q => Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, by simp [reals, hi]⟩
  refine ⟨by unfold globalAttnWeight; dsimp only; rw [if_pos hj]; exact div_pos (Real.exp_pos _) (hsum i),
    by unfold globalAttnWeight; dsimp only; rw [if_pos hi]; exact div_pos (Real.exp_pos _) (hsum j),
    by unfold globalAttnWeight; dsimp only; rw [if_neg (by simp [hp])], ?_⟩
  unfold globalAttnWeight; dsimp only; rw [← Finset.sum_filter]
  simp_rw [div_eq_mul_inv, ← Finset.sum_mul]; exact mul_inv_cancel₀ (ne_of_gt (hsum i))
noncomputable def geluTanh (c x : ℝ) : ℝ := (x / 2) * (1 + Real.tanh (c * (x + (44715 / 1000000 : ℝ) * x ^ 3)))
noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))
def gatedFfn (act : ℝ → ℝ) (wDown gate up : ℝ) : ℝ := wDown * (act gate * up)
/-- **EG2-INV-004** (`equations.gated_gelu_ffn`): for `c ≥ 1/2`, `x > 0`, gated GELU differs from SwiGLU. -/
theorem eg2f_gated_gelu_distinct_from_silu (c x up wDown : ℝ)
    (hc : (1 / 2 : ℝ) ≤ c) (hx : 0 < x) (hu : up ≠ 0) (hw : wDown ≠ 0) :
    silu x < geluTanh c x ∧ gatedFfn (geluTanh c) wDown x up ≠ gatedFfn silu wDown x up := by
  set y := c * (x + (44715 / 1000000 : ℝ) * x ^ 3)
  have hgelu_eq : (1 + Real.tanh y) / 2 = 1 / (1 + Real.exp (-2 * y)) := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    have hne : Real.exp y + Real.exp (-y) ≠ 0 := by positivity
    have hne2 : 1 + Real.exp (-2 * y) ≠ 0 := by positivity
    have hmul : Real.exp y * Real.exp (-(y * 2)) = Real.exp (-y) := by rw [← Real.exp_add]; ring_nf
    field_simp [hne, hne2]; linarith [hmul]
  have hlt : silu x < geluTanh c x := by
    have h2y : x < 2 * y := by dsimp only [y]; nlinarith [pow_pos hx 3]
    have hexp : Real.exp (-2 * y) < Real.exp (-x) := Real.exp_lt_exp.mpr (by linarith)
    have hinv : 1 / (1 + Real.exp (-x)) < 1 / (1 + Real.exp (-2 * y)) :=
      one_div_lt_one_div_of_lt (by positivity) (by linarith)
    calc silu x = x * (1 / (1 + Real.exp (-x))) := by unfold silu; ring
      _ < x * (1 / (1 + Real.exp (-2 * y))) := mul_lt_mul_of_pos_left hinv hx
      _ = geluTanh c x := by unfold geluTanh; rw [← hgelu_eq]; ring
  exact ⟨hlt, fun heq => ne_of_gt hlt (mul_right_cancel₀ hu (mul_left_cancel₀ hw heq))⟩

def maskedSum {d : Nat} : List (Fin d → ℝ) → List Bool → Fin d → ℝ
  | h :: hs, true :: ms, i => h i + maskedSum hs ms i
  | _ :: hs, false :: ms, i => maskedSum hs ms i | _, _, _ => 0
def maskedCount : List Bool → Nat
  | true :: ms => 1 + maskedCount ms | false :: ms => maskedCount ms | [] => 0
noncomputable def meanPool {d : Nat} (H : List (Fin d → ℝ)) (mask : List Bool) : Fin d → ℝ :=
  fun i => maskedSum H mask i / (maskedCount mask : ℝ)

/-- **EG2-INV-005** (`equations.mean_pool`): padding rows never contribute to `meanPool`. -/
theorem eg2f_mean_pool_ignores_padding {d : Nat} (x pad : List (Fin d → ℝ)) :
    meanPool (x ++ pad) (List.replicate x.length true ++ List.replicate pad.length false) =
    meanPool x (List.replicate x.length true) := by
  have hsum : ∀ a : List (Fin d → ℝ),
      maskedSum (a ++ pad) (List.replicate a.length true ++ List.replicate pad.length false) =
      maskedSum a (List.replicate a.length true) := by
    intro a; induction a with
    | nil => simp only [List.nil_append, List.length_nil, List.replicate_zero]
             induction pad with | nil => rfl | cons _ _ ihp => simpa [maskedSum] using ihp
    | cons _ _ ih => simp only [List.cons_append, List.length_cons, List.replicate_succ, maskedSum]; rw [ih]
  have hcnt : ∀ k : Nat,
      maskedCount (List.replicate k true ++ List.replicate pad.length false) = maskedCount (List.replicate k true) := by
    intro k; induction k with
    | zero => simp only [List.replicate_zero, List.nil_append, maskedCount]
              induction pad.length with | zero => rfl | succ _ ihm => simpa [List.replicate_succ, maskedCount] using ihm
    | succ _ ih => simp only [List.replicate_succ, List.cons_append, maskedCount, ih]
  unfold meanPool; rw [hsum x, hcnt x.length]
def projectVec {d_in d_out : Nat} (W : Fin d_out → Fin d_in → ℝ) (p : Fin d_in → ℝ) : Fin d_out → ℝ :=
  fun i => ∑ j : Fin d_in, W i j * p j
/-- **EG2-INV-006** (`equations.projection`): per-token projection followed by mean pool equals `W_out · p`. -/
theorem eg2f_projected_output_shape {d_in d_out : Nat}
    (W : Fin d_out → Fin d_in → ℝ) (H : List (Fin d_in → ℝ)) (mask : List Bool) :
    meanPool (H.map (projectVec W)) mask = projectVec W (meanPool H mask) ∧
    (List.ofFn (projectVec W (meanPool H mask))).length = d_out := by
  have hlin : ∀ (hs : List (Fin d_in → ℝ)) (ms : List Bool) (i : Fin d_out),
      maskedSum (hs.map (projectVec W)) ms i = ∑ j : Fin d_in, W i j * maskedSum hs ms j := by
    intro hs; induction hs with
    | nil => intro ms i; cases ms <;> simp [maskedSum]
    | cons h t ih => intro ms i; cases ms with | nil => simp [maskedSum] | cons b bs =>
        cases b
        · simpa [maskedSum] using ih bs i
        · simp only [List.map_cons, maskedSum, ih bs i, projectVec]
          rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun j _ => by ring
  refine ⟨funext fun i => ?_, List.length_ofFn⟩
  simp only [meanPool, projectVec, hlin H mask i, div_eq_mul_inv, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => by ring
noncomputable def l2Norm {d : Nat} (v : Fin d → ℝ) : ℝ := Real.sqrt (∑ i : Fin d, (v i) ^ 2)
noncomputable def l2Normalize {d : Nat} (v : Fin d → ℝ) : Fin d → ℝ := fun i => v i / l2Norm v
/-- **EG2-BND-007** (`equations.l2_normalise`): L2 normalization yields exact unit norm (`≤ 1e-5`). -/
theorem eg2f_l2_normalize_unit_norm {d : Nat} (e : Fin d → ℝ) (hpos : 0 < l2Norm e) :
    l2Norm (l2Normalize e) = 1 ∧ |l2Norm (l2Normalize e) - 1| ≤ (1e-5 : ℝ) := by
  have hsq : (l2Norm e) ^ 2 = ∑ i : Fin d, (e i) ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg (e i))
  have hunit : l2Norm (l2Normalize e) = 1 := by
    unfold l2Norm l2Normalize
    have hsum : ∑ i : Fin d, (e i / l2Norm e) ^ 2 = 1 := by
      simp_rw [div_pow, div_eq_mul_inv, ← Finset.sum_mul, ← hsq]; exact mul_inv_cancel₀ (pow_ne_zero 2 (ne_of_gt hpos))
    rw [hsum, Real.sqrt_one]
  exact ⟨hunit, by rw [hunit]; norm_num⟩

def prefixVec {d_out k : Nat} (hk : k ≤ d_out) (u : Fin d_out → ℝ) : Fin k → ℝ :=
  fun i : Fin k => u ⟨i.val, Nat.lt_of_lt_of_le i.isLt hk⟩
noncomputable def truncateVec {d_out k : Nat} (hk : k ≤ d_out) (u : Fin d_out → ℝ) : Fin k → ℝ :=
  l2Normalize (prefixVec hk u)

/-- **EG2-INV-008** (`equations.truncation`): truncation re-normalizes the prefix and is scale-invariant. -/
theorem eg2f_truncation_renormalizes_prefix {d_out k : Nat} (hk : k ≤ d_out) (e : Fin d_out → ℝ)
    (he : 0 < l2Norm e) (hp : 0 < l2Norm (prefixVec hk e)) :
    l2Norm (truncateVec hk (l2Normalize e)) = 1 ∧ truncateVec hk (l2Normalize e) = truncateVec hk e := by
  have hns : l2Norm (prefixVec hk (l2Normalize e)) = l2Norm (prefixVec hk e) / l2Norm e := by
    have hsum : ∑ i : Fin k, (prefixVec hk (l2Normalize e) i) ^ 2 =
        (∑ i : Fin k, (prefixVec hk e i) ^ 2) / (l2Norm e) ^ 2 := by
      simp_rw [prefixVec, l2Normalize, div_pow, div_eq_mul_inv, ← Finset.sum_mul]
    rw [l2Norm, hsum, Real.sqrt_div (Finset.sum_nonneg fun _ _ => sq_nonneg _), Real.sqrt_sq (le_of_lt he)]; rfl
  have htr : truncateVec hk (l2Normalize e) = truncateVec hk e := by
    funext i; change prefixVec hk (l2Normalize e) i / l2Norm (prefixVec hk (l2Normalize e)) = _
    rw [hns]; simp only [truncateVec, prefixVec, l2Normalize]
    have hne : l2Norm e ≠ 0 := ne_of_gt he; have hpne : l2Norm (prefixVec hk e) ≠ 0 := ne_of_gt hp
    field_simp [hne, hpne]
  exact ⟨by rw [htr]; exact (eg2f_l2_normalize_unit_norm _ hp).1, htr⟩

noncomputable def embedPostTrunk {d_in d_out : Nat} (W : Fin d_out → Fin d_in → ℝ)
    (H : List (Fin d_in → ℝ)) (mask : List Bool) : Fin d_out → ℝ := l2Normalize (projectVec W (meanPool H mask))
noncomputable def embedPaddedBatch {d_in d_out : Nat} (W : Fin d_out → Fin d_in → ℝ)
    (batch pads : List (List (Fin d_in → ℝ))) : List (Fin d_out → ℝ) :=
  (batch.zip pads).map fun (s, pad) =>
    embedPostTrunk W (s ++ pad) (List.replicate s.length true ++ List.replicate pad.length false)

/-- **EG2-INV-009**: batch and order invariance under arbitrary batch-alignment padding. -/
theorem eg2f_batch_order_invariance {d_in d_out : Nat} (W : Fin d_out → Fin d_in → ℝ)
    (batch pads : List (List (Fin d_in → ℝ))) (hlen : batch.length = pads.length) (pos : Nat) (hpos : pos < batch.length) :
    (embedPaddedBatch W batch pads)[pos]? =
      some (embedPostTrunk W batch[pos] (List.replicate batch[pos].length true)) := by
  have hzp : pos < (batch.zip pads).length := by simp [hlen]; exact hlen ▸ hpos
  simp [embedPaddedBatch, List.getElem?_eq_getElem hzp, embedPostTrunk, eg2f_mean_pool_ignores_padding]

end ProvableContracts.Theorems.Inference.EmbeddingGemma2Forward
