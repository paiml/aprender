import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Order.Interval.Finset.Nat

/-!
# Which keys a query sees in sliding window attention

Models `SlidingWindowAttention` of `crates/aprender-serve/src/layers/sliding_window.rs` for `n` keys:
`causalWindow` holds the bounds in `forward` for query `i`, `symmetricWindow` those in
`forward_with_mask` with `causal = false`. There can be more queries than keys, so `i` can be `n` or more. A query sees the keys from the first bound up to, but
without, the second. `new` refuses window size 0. `a - b` on naturals is `saturating_sub`.
-/

namespace ProvableContracts.Attention.SlidingWindowMasks

open Finset

/-- `(window_start, window_end)` in `forward` -/
def causalWindow (n W i : ℕ) : ℕ × ℕ := (min (i + 1 - W) (min (i + 1) n), min (i + 1) n)

/-- `(window_start, window_end)` in `forward_with_mask` for `causal = false` -/
def symmetricWindow (n W i : ℕ) : ℕ × ℕ := (min (i - W / 2) (min (i + W / 2 + 1) n), min (i + W / 2 + 1) n)

/-- Key `j` lies in the window -/
def Sees (w : ℕ × ℕ) (j : ℕ) : Prop := w.1 ≤ j ∧ j < w.2

instance (w : ℕ × ℕ) (j : ℕ) : Decidable (Sees w j) := instDecidableAnd

/-- The number of keys that a query sees -/
def seen (n : ℕ) (w : ℕ × ℕ) : ℕ := ((range n).filter (Sees w)).card

/-- `effective_context` -/
def effectiveContext (W position n : ℕ) : ℕ :=
  min (position + 1) n - min (position + 1 - W) (min (position + 1) n)

/-- `1 - (sum of the mask) / n ^ 2` -/
def sparsity (n : ℕ) (window : ℕ → ℕ × ℕ) : ℚ :=
  1 - (∑ i ∈ range n, (seen n (window i) : ℚ)) / (n : ℚ) ^ 2

theorem seen_eq (n : ℕ) (w : ℕ × ℕ) (h : w.2 ≤ n) : seen n w = w.2 - w.1 := by
  rw [seen, ← Nat.card_Ico]
  congr 1
  ext j
  simp only [mem_filter, mem_range, Sees, mem_Ico]; omega

-- Status: proved
/-- **The masks.** Query `i` of a causal layer sees key `j` when `j ≤ i` and `i - j < W`. In the
symmetric mode it sees the keys at most `W / 2` away, so `i` sees `j` when `j` sees `i`. In both modes
it sees itself. -/
theorem masks_and_diagonal (n W : ℕ) (hW : 0 < W) (i j : ℕ) (hi : i < n) (hj : j < n) :
    (Sees (causalWindow n W i) j ↔ j ≤ i ∧ i - j < W) ∧
      (Sees (symmetricWindow n W i) j ↔ i - j ≤ W / 2 ∧ j - i ≤ W / 2) ∧
      (Sees (symmetricWindow n W i) j ↔ Sees (symmetricWindow n W j) i) ∧
      Sees (causalWindow n W i) i ∧ Sees (symmetricWindow n W i) i := by
  simp only [Sees, causalWindow, symmetricWindow]
  generalize W / 2 = h
  omega

-- Status: proved
/-- **A causal layer never looks ahead.** -/
theorem causal_never_looks_ahead (n W i j : ℕ) (h : i < j) : ¬Sees (causalWindow n W i) j := by
  simp only [Sees, causalWindow]; omega

-- Status: proved
/-- **Queries past the last key.** Any query sees a key by the same rule as the others, in both modes: it is
the position that counts, not the number of keys left. A causal query `W - 1` or more past the last key
sees none, and the code gives zeros. -/
theorem queries_past_the_last_key (n W i : ℕ) :
    (∀ j, j < n → (Sees (causalWindow n W i) j ↔ j ≤ i ∧ i - j < W)) ∧
      (∀ j, j < n → (Sees (symmetricWindow n W i) j ↔ i - j ≤ W / 2 ∧ j - i ≤ W / 2)) ∧
      seen n (causalWindow n W i) ≤ W ∧
      (n ≤ i → seen n (causalWindow n W i) = n - (i + 1 - W)) ∧
      (n + W ≤ i + 1 → ∀ j, ¬Sees (causalWindow n W i) j) := by
  rw [seen_eq n _ (min_le_right _ _)]
  simp only [Sees, causalWindow, symmetricWindow]
  generalize W / 2 = h
  refine ⟨fun j hj => ?_, fun j hj => ?_, ?_, fun hi => ?_, fun hi j => ?_⟩ <;> omega

-- Status: proved
/-- **How many keys a query sees.** A causal query sees `min (i + 1) W`, so at most `W`. A symmetric one
sees at most `2 (W / 2) + 1`: at most `W` for an odd window, and up to `W + 1` for an even one. Query 1 of
3 with a window of 2 sees 3 keys. -/
theorem keys_seen_by_a_query (n W i : ℕ) (hi : i < n) :
    seen n (causalWindow n W i) = min (i + 1) W ∧ seen n (causalWindow n W i) ≤ W ∧
      seen n (symmetricWindow n W i) ≤ 2 * (W / 2) + 1 ∧
      seen n (symmetricWindow n W i) ≤ W + 1 ∧ seen 3 (symmetricWindow 3 2 1) = 3 := by
  rw [seen_eq n _ (min_le_right _ _), seen_eq n (symmetricWindow n W i) (min_le_right _ _)]
  refine ⟨?_, ?_, ?_, ?_, by decide⟩ <;> simp only [causalWindow, symmetricWindow] <;> omega

-- Status: proved
/-- **The context grows with the position** up to the last key, and is `min (i + 1) W` there. At every
position, also past the last key, it is the number of keys that a causal query sees. -/
theorem context_grows_with_position (n W : ℕ) :
    (∀ i j, i ≤ j → j < n → effectiveContext W i n ≤ effectiveContext W j n) ∧
      (∀ i, i < n → effectiveContext W i n = min (i + 1) W) ∧
      ∀ i, effectiveContext W i n = seen n (causalWindow n W i) := by
  refine ⟨fun i j h hj => ?_, fun i hi => ?_, fun i => ?_⟩
  · simp only [effectiveContext]; omega
  · simp only [effectiveContext]; omega
  · rw [seen_eq n _ (min_le_right _ _)]; rfl

-- Status: proved
/-- **Sparsity of a wide window.** With `W ≥ n` a causal layer keeps the lower triangle, so its
sparsity is `(n - 1) / (2 n)`, which is 0 for one position only. The symmetric mask has sparsity 0 exactly
if `W / 2 ≥ n - 1`. -/
theorem sparsity_of_wide_windows (n W : ℕ) (hn : 0 < n) :
    (n ≤ W → sparsity n (causalWindow n W) = ((n : ℚ) - 1) / (2 * n)) ∧
      (sparsity n (symmetricWindow n W) = 0 ↔ n ≤ W / 2 + 1) := by
  have hn' : (n : ℚ) ≠ 0 := by exact_mod_cast hn.ne'
  constructor
  · intro hW
    have h : ∑ i ∈ range n, (seen n (causalWindow n W i) : ℚ) = (n : ℚ) * (n + 1) / 2 := by
      have e : ∀ i ∈ range n, (seen n (causalWindow n W i) : ℚ) = (i : ℚ) + 1 := by
        intro i hi
        have hi := mem_range.mp hi
        rw [(keys_seen_by_a_query n W i hi).1, min_eq_left (by omega)]; push_cast; rfl
      rw [sum_congr rfl e]
      clear hW hn hn' e
      induction n with
      | zero => simp
      | succ n ih => rw [sum_range_succ, ih]; push_cast; ring
    rw [sparsity, h]; field_simp; ring
  · have hle : ∀ i ∈ range n, (seen n (symmetricWindow n W i) : ℚ) ≤ n := by
      intro i _
      have : seen n (symmetricWindow n W i) ≤ n := by
        simpa [seen] using card_filter_le (range n) (Sees (symmetricWindow n W i))
      exact_mod_cast this
    have hsq : (n : ℚ) ^ 2 = ∑ _i ∈ range n, (n : ℚ) := by simp [sq]
    rw [sparsity, sub_eq_zero, eq_comm, div_eq_one_iff_eq (pow_ne_zero 2 hn'), hsq,
      sum_eq_sum_iff_of_le hle]
    constructor
    · intro h
      have h0 : seen n (symmetricWindow n W 0) = n := by exact_mod_cast h 0 (mem_range.mpr hn)
      rw [seen_eq n _ (min_le_right _ _)] at h0
      simp only [symmetricWindow] at h0; omega
    · intro h i hi
      have hi := mem_range.mp hi
      have : seen n (symmetricWindow n W i) = n := by
        rw [seen_eq n _ (min_le_right _ _)]
        simp only [symmetricWindow]; omega
      exact_mod_cast this

/-- The reach of `L` layers: `1 + L (W - 1)` -/
def receptive (W L : ℕ) : ℕ := 1 + L * (W - 1)

/-- The output of `L` causal layers at `i` depends on the input at `j` -/
def Reaches (n W : ℕ) : ℕ → ℕ → ℕ → Prop
  | 0, i, j => i = j
  | L + 1, i, j => ∃ k, Sees (causalWindow n W i) k ∧ Reaches n W L k j

-- Status: proved
/-- **The receptive field.** `L` causal layers reach from `i` exactly the last `receptive W L` positions.
That number strictly grows with the layers for `W ≥ 2`. For `W = 1` it stays 1. -/
theorem receptive_field_of_layers (W : ℕ) (hW : 0 < W) :
    (∀ n L i j, i < n → (Reaches n W L i j ↔ j ≤ i ∧ i - j < receptive W L)) ∧
      (2 ≤ W → StrictMono (receptive W)) ∧ (∀ L, receptive 1 L = 1) ∧ receptive W 1 = W := by
  refine ⟨?_, fun h => strictMono_nat_of_lt_succ fun L => ?_, fun L => by simp [receptive],
    by simp only [receptive]; omega⟩
  · intro n L
    induction L with
    | zero => intro i j _; simp only [Reaches, receptive]; omega
    | succ L ih =>
      intro i j hi
      have hr : receptive W (L + 1) = receptive W L + (W - 1) := by simp only [receptive]; ring
      have hp : 0 < receptive W L := by simp only [receptive]; omega
      rw [hr]
      constructor
      · rintro ⟨k, hk, hkj⟩
        simp only [Sees, causalWindow] at hk
        have := (ih k j (by omega)).mp hkj
        omega
      · intro h
        refine ⟨max j (i - (W - 1)), ?_, (ih _ j (by omega)).mpr (by omega)⟩
        simp only [Sees, causalWindow]; omega
  · have hr : receptive W (L + 1) = receptive W L + (W - 1) := by simp only [receptive]; ring
    omega

/-- The weight of key `j`: `(score - m).exp() * (1.0 / exp_sum)` in the window, and 0 outside -/
noncomputable def weight (w : ℕ × ℕ) (s : ℕ → ℝ) (m : ℝ) (j : ℕ) : ℝ :=
  if Sees w j then Real.exp (s j - m) * (1 / ∑ k ∈ Ico w.1 w.2, Real.exp (s k - m)) else 0

-- Status: proved
/-- **The weights of a query sum to 1** in both modes, for all scores and whatever number `m` is taken off
them. The weight of a key is positive exactly if the query sees it. -/
theorem window_weights_sum_to_one (n W : ℕ) (hW : 0 < W) (i : ℕ) (hi : i < n) (s : ℕ → ℝ) (m : ℝ) :
    ∀ w ∈ ({causalWindow n W i, symmetricWindow n W i} : Set (ℕ × ℕ)),
      ∑ j ∈ range n, weight w s m j = 1 ∧ ∀ j, 0 < weight w s m j ↔ Sees w j := by
  intro w hw
  have hb : w.1 < w.2 ∧ w.2 ≤ n := by
    rcases hw with rfl | rfl
    · simp only [causalWindow]; omega
    · simp only [symmetricWindow]; omega
  have hp : 0 < ∑ k ∈ Ico w.1 w.2, Real.exp (s k - m) :=
    sum_pos (fun _ _ => Real.exp_pos _) (nonempty_Ico.mpr hb.1)
  constructor
  · have hf : (range n).filter (Sees w) = Ico w.1 w.2 := by
      ext j; simp only [mem_filter, mem_range, Sees, mem_Ico]; omega
    simp only [weight]
    rw [← sum_filter, hf, ← sum_mul, mul_one_div_cancel hp.ne']
  · intro j
    unfold weight
    split_ifs with h
    · simpa [h] using mul_pos (Real.exp_pos (s j - m)) (one_div_pos.mpr hp)
    · simp [h]

end ProvableContracts.Attention.SlidingWindowMasks
