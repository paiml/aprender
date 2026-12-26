import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Ring.Nat
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# The size of a KV cache, and layers without bias

Models, over the natural numbers: the `kv` term of `memory_breakdown` and the schedule in `hybrid_layers`
of `crates/aprender-core/src/format/model_arithmetic.rs`, and `estimate_memory_bytes` of
`StreamingKVCache` and `StreamingKVCacheFp16` in `crates/aprender-serve/src/gpu/streaming_kv.rs`. Also
`required_roles` of `crates/aprender-serve/src/arch_requirements.rs`, and one row of `Linear::forward`
of `crates/aprender-serve/src/layers/linear.rs`.
-/

namespace ProvableContracts.Serving.KvCacheBytes

open Finset

/-- `u64::MAX` -/
def top : ℕ := 2 ^ 64 - 1

/-- `u64::saturating_mul` -/
def satMul (a b : ℕ) : ℕ := min (a * b) top

/-- `memory_breakdown(..).kv` for a cache of f16 (`bpe = 2`) or f32 (`bpe = 4`) -/
def kvTerm (layers nKv dK S bpe : ℕ) : ℕ :=
  satMul (satMul (satMul (satMul (satMul layers nKv) dK) S) 2) bpe

/-- `estimate_memory_bytes`: `num_layers * max_positions * num_heads * head_dim * 2 * bpe` -/
def streamingBytes (layers S nKv dK bpe : ℕ) : ℕ := layers * S * nKv * dK * 2 * bpe

/-- The bytes of one position in one layer: a key and a value -/
def perToken (nKv dK bpe : ℕ) : ℕ := 2 * nKv * dK * bpe

theorem satMul_min (a b : ℕ) : satMul (min a top) b = min (a * b) top := by
  unfold satMul
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · simp
  rcases le_total a top with h | h
  · rw [min_eq_left h]
  · rw [min_eq_right h, min_eq_right (Nat.le_mul_of_pos_right _ hb),
      min_eq_right (h.trans (Nat.le_mul_of_pos_right _ hb))]

/-- The saturating product is the product, cut at `u64::MAX`. -/
theorem kvTerm_eq (layers nKv dK S bpe : ℕ) :
    kvTerm layers nKv dK S bpe = min (layers * S * perToken nKv dK bpe) top := by
  have h : satMul layers nKv = min (layers * nKv) top := rfl
  rw [kvTerm, h, satMul_min, satMul_min, satMul_min, satMul_min]
  congr 1; unfold perToken; ring

-- Status: proved
/-- **Bytes per token.** One position in one layer takes `2 * nKv * dK * bpe` bytes, the factor 2 for key
and value. The whole cache takes that for each layer and position. `memory_breakdown` gives this number,
or `u64::MAX` if it is larger. -/
theorem bytes_per_token (layers nKv dK S bpe : ℕ) :
    kvTerm layers nKv dK S bpe = min (layers * S * (2 * nKv * dK * bpe)) top ∧
      streamingBytes layers S nKv dK bpe = layers * S * (2 * nKv * dK * bpe) ∧
      kvTerm 1 nKv dK 1 bpe = min (2 * nKv * dK * bpe) top := by
  refine ⟨kvTerm_eq _ _ _ _ _, by unfold streamingBytes; ring, ?_⟩
  rw [kvTerm_eq]; simp [perToken]

-- Status: proved
/-- **A longer sequence takes more bytes**, for at least one layer, head, dimension and byte. The term of
`memory_breakdown` never falls, and strictly grows exactly as long as the shorter one is below
`u64::MAX`. -/
theorem longer_sequence_takes_more (layers nKv dK bpe : ℕ) (hl : 0 < layers) (hn : 0 < nKv)
    (hd : 0 < dK) (hb : 0 < bpe) (S T : ℕ) (h : S < T) :
    streamingBytes layers S nKv dK bpe < streamingBytes layers T nKv dK bpe ∧
      kvTerm layers nKv dK S bpe ≤ kvTerm layers nKv dK T bpe ∧
      (kvTerm layers nKv dK S bpe < kvTerm layers nKv dK T bpe ↔
        kvTerm layers nKv dK S bpe < top) := by
  have hp : 0 < perToken nKv dK bpe := by unfold perToken; positivity
  have hlt : layers * S * perToken nKv dK bpe < layers * T * perToken nKv dK bpe :=
    Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_left h hl) hp
  refine ⟨?_, ?_, ?_⟩
  · rw [(bytes_per_token layers nKv dK S bpe).2.1, (bytes_per_token layers nKv dK T bpe).2.1]
    exact hlt
  all_goals rw [kvTerm_eq, kvTerm_eq]; omega

/-- Layer `i` of `hybrid_layers` is an attention layer -/
def isAttention (interval i : ℕ) : Prop := (i + 1) % interval = 0

instance (interval i : ℕ) : Decidable (isAttention interval i) := Nat.decEq _ _

/-- The number of attention layers, which alone hold a KV cache -/
def attentionLayers (layers interval : ℕ) : ℕ :=
  ((range layers).filter (isAttention interval)).card

-- Status: proved
/-- **At most all layers hold a cache.** A hybrid model of `L` layers with an attention layer at the end
of each group of `interval` has `L / interval` of them. The two are equal exactly when every layer is
one (`interval = 1`), or when there are none at all. -/
theorem layers_with_attention_counted (layers interval : ℕ) (hi : 0 < interval) :
    attentionLayers layers interval = layers / interval ∧
      attentionLayers layers interval ≤ layers ∧
      (attentionLayers layers interval = layers ↔ interval = 1 ∨ layers = 0) := by
  have h : attentionLayers layers interval = layers / interval := by
    induction layers with
    | zero => simp [attentionLayers]
    | succ n ih =>
      unfold attentionLayers at ih ⊢
      rw [range_add_one, filter_insert, Nat.succ_div]
      by_cases hd : interval ∣ n + 1
      · rw [if_pos (show isAttention interval n from Nat.mod_eq_zero_of_dvd hd),
          card_insert_of_notMem (by simp), ih, if_pos hd]
      · rw [if_neg (fun e : isAttention interval n => hd (Nat.dvd_of_mod_eq_zero e)), ih, if_neg hd]
        rfl
  refine ⟨h, h ▸ Nat.div_le_self _ _, ?_⟩
  rw [h]
  constructor
  · intro e
    by_contra hc
    have := Nat.div_lt_self (by omega : 0 < layers) (by omega : 1 < interval)
    omega
  · rintro (rfl | rfl) <;> simp

/-- `WeightRole` -/
inductive Role where
  | attnNorm | ffnNorm | qProj | kProj | vProj | oProj | ffnGate | ffnUp | ffnDown
  | attnQNorm | attnKNorm | attnQBias | attnKBias | attnVBias
  deriving DecidableEq

/-- The bias weights -/
def Role.isBias : Role → Bool
  | .attnQBias | .attnKBias | .attnVBias => true
  | _ => false

/-- The nine roles that every architecture has -/
def baseRoles : List Role :=
  [.attnNorm, .ffnNorm, .qProj, .kProj, .vProj, .oProj, .ffnGate, .ffnUp, .ffnDown]

/-- `required_roles` for `(has_qk_norm, has_bias)` -/
def requiredRoles : Bool → Bool → List Role
  | false, false => baseRoles
  | false, true => baseRoles ++ [.attnQBias, .attnKBias, .attnVBias]
  | true, false => baseRoles ++ [.attnQNorm, .attnKNorm]
  | true, true => baseRoles ++ [.attnQNorm, .attnKNorm, .attnQBias, .attnKBias, .attnVBias]

-- Status: proved
/-- **No bias, no bias weight.** Without `has_bias` a layer requires no bias weight; with it, it requires
the three of query, key and value. QK norm makes no difference. -/
theorem no_bias_weight_without_bias (qkNorm hasBias : Bool) :
    (requiredRoles qkNorm hasBias).countP Role.isBias = if hasBias then 3 else 0 := by
  cases qkNorm <;> cases hasBias <;> rfl

/-- One output row of `Linear::forward`: the bias, then every input times its weight row -/
def linearRow {R : Type} [CommSemiring R] {rows cols : ℕ} (bias : Fin cols → R) (x : Fin rows → R)
    (W : Fin rows → Fin cols → R) (j : Fin cols) : R :=
  bias j + ∑ i, x i * W i j

-- Status: proved
/-- **Zero in, zero out.** On a zero input the output is the bias, whatever the weights. So it is zero
exactly for a layer without bias. -/
theorem zero_input_gives_the_bias {R : Type} [CommSemiring R] {rows cols : ℕ} (bias : Fin cols → R)
    (W : Fin rows → Fin cols → R) :
    linearRow bias 0 W = bias ∧ (linearRow bias 0 W = 0 ↔ bias = 0) := by
  have h : linearRow bias 0 W = bias := by funext j; simp [linearRow]
  exact ⟨h, by rw [h]⟩

end ProvableContracts.Serving.KvCacheBytes
