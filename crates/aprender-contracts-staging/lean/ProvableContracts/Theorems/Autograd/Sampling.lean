import ProvableContracts.Defs.Softmax
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
/-! # Sampling Repairs: Repetition Penalty and Temperature Zero -/
namespace ProvableContracts.Autograd
open Finset Filter
/-! ## 1. Repetition penalty -/
noncomputable def pen (ρ x : ℝ) : ℝ := if 0 < x then x / ρ else x * ρ
noncomputable def repStep {V : ℕ} (ρ : ℝ) (st : (Fin V → ℝ) × Finset ℕ) (t : ℕ) :=
  if t < V ∧ t ∉ st.2 then
    (fun i => if i.val = t then pen ρ (st.1 i) else st.1 i, insert t st.2) else st
noncomputable def repPenalty {V : ℕ} (ρ : ℝ) (toks : List ℕ) (l : Fin V → ℝ) : Fin V → ℝ :=
  (toks.foldl (repStep ρ) (l, ∅)).1
noncomputable def repPenaltyWindow {V : ℕ} (ρ : ℝ) (w : ℕ) (toks : List ℕ) (l : Fin V → ℝ) :=
  if |ρ - 1| ≤ (1 : ℝ) / 10 ^ 6 ∨ toks = [] then l
  else repPenalty ρ (toks.drop (if 0 < w ∧ w < toks.length then toks.length - w else 0)) l
noncomputable def oldRepPenalty {V : ℕ} (ρ : ℝ) (toks : List ℕ) (l : Fin V → ℝ) : Fin V → ℝ :=
  toks.foldl (fun f t => if t < V then fun i => if i.val = t then pen ρ (f i) else f i else f) l
private lemma repPenalty_aux {V : ℕ} (ρ : ℝ) (i : Fin V) :
    ∀ (ts : List ℕ) (f : Fin V → ℝ) (s : Finset ℕ), (ts.foldl (repStep ρ) (f, s)).1 i =
      if i.val ∈ ts ∧ i.val ∉ s then pen ρ (f i) else f i
  | [], _, _ => by simp
  | t :: ts, f, s => by
    simp only [List.foldl_cons, repStep]
    by_cases h : t < V ∧ t ∉ s
    · rw [if_pos h, repPenalty_aux ρ i ts]
      by_cases hi : i.val = t
      · simp [hi, h.2]
      · simp [hi]
    · rw [if_neg h, repPenalty_aux ρ i ts]
      by_cases hi : i.val = t
      · have hts : t ∈ s := by by_contra hns; exact h ⟨hi ▸ i.isLt, hns⟩
        simp [hi, hts]
      · simp [hi]
/-- `nucleus_sampler.rs` (`apply_repetition_penalty`), `sampler_topk.rs` (`process`): every
in-range token in `toks` is penalized once; out-of-range (`≥ V`) and absent stay unchanged. -/
theorem repPenalty_eq {V : ℕ} (ρ : ℝ) (toks : List ℕ) (l : Fin V → ℝ) (i : Fin V) :
    repPenalty ρ toks l i = if i.val ∈ toks then pen ρ (l i) else l i := by
  simpa [repPenalty] using repPenalty_aux ρ i toks l ∅
/-- `nucleus_sampler.rs` (`apply_repetition_penalty`): equal-membership lists give equal logits.
`hmem`: same members; without it, tokens unique to one list differ. -/
theorem repPenalty_ext {V : ℕ} (ρ : ℝ) {toks₁ toks₂ : List ℕ} (l : Fin V → ℝ)
    (hmem : ∀ t, t ∈ toks₁ ↔ t ∈ toks₂) : repPenalty ρ toks₁ l = repPenalty ρ toks₂ l := by
  funext i; simp only [repPenalty_eq, hmem]
example : repPenalty 2 [0, 1, 0] (fun i : Fin 2 => (i.val : ℝ) + 1) =
    repPenalty 2 [1, 0] (fun i : Fin 2 => (i.val : ℝ) + 1) :=
  repPenalty_ext 2 _ fun _ => by simp only [List.mem_cons, List.not_mem_nil, or_false]; omega
/-- `nucleus_sampler.rs` (`apply_repetition_penalty`): for `1 ≤ ρ`, no logit rises regardless of
sign and absent tokens stay unchanged. `hρ : 1 ≤ ρ` (`0 < ρ < 1` boosts instead). -/
theorem repPenalty_le {V : ℕ} {ρ : ℝ} (hρ : 1 ≤ ρ) (toks : List ℕ) (l : Fin V → ℝ) (i : Fin V) :
    repPenalty ρ toks l i ≤ l i ∧ (i.val ∉ toks → repPenalty ρ toks l i = l i) := by
  rw [repPenalty_eq]; refine ⟨?_, fun h => if_neg h⟩; by_cases hi : i.val ∈ toks
  · rw [if_pos hi]; unfold pen; by_cases hx : 0 < l i
    · rw [if_pos hx]; exact div_le_self hx.le hρ
    · rw [if_neg hx]; linarith [mul_nonpos_of_nonpos_of_nonneg (not_lt.mp hx) (sub_nonneg.mpr hρ)]
  · rw [if_neg hi]
example : repPenalty 2 [0] (fun i : Fin 2 => if i = 0 then (-3 : ℝ) else 4) 0 ≤ -3 ∧
    repPenalty 2 [0] (fun i : Fin 2 => if i = 0 then (-3 : ℝ) else 4) 1 = 4 :=
  let h := repPenalty_le (by norm_num : (1 : ℝ) ≤ 2) [0] (fun i : Fin 2 => if i = 0 then -3 else 4)
  ⟨by simpa using (h 0).1, by simpa using (h 1).2 (by decide)⟩
/-- `aprender-serve` `sampler.rs` (`apply_repetition_penalty`) & `sampler_topk.rs` (`process`):
when enabled (`hen`: `|ρ-1| > 1e-6`), penalizes `List.drop` window (`w=0` keeps all; disabled or
`toks=[]` leaves `l` unchanged in `sampler.rs`; `sampler_topk.rs` has no `is_enabled` guard). -/
theorem repPenaltyWindow_eq {V : ℕ} (ρ : ℝ) (w : ℕ) (toks : List ℕ) (l : Fin V → ℝ)
    (hen : (1 : ℝ) / 10 ^ 6 < |ρ - 1|) (i : Fin V) :
    repPenaltyWindow ρ w toks l i =
      if i.val ∈ toks.drop (if 0 < w ∧ w < toks.length then toks.length - w else 0)
      then pen ρ (l i) else l i := by
  unfold repPenaltyWindow; by_cases h : |ρ - 1| ≤ (1 : ℝ) / 10 ^ 6 ∨ toks = []
  · rw [if_pos h]; exact h.elim (fun _ => by linarith) (fun hnil => by simp [hnil])
  · rw [if_neg h]; exact repPenalty_eq ρ _ l i
example : repPenaltyWindow 2 2 [0, 1, 1] (fun _ : Fin 2 => (4 : ℝ)) 0 = 4 ∧
    repPenaltyWindow 2 2 [0, 1, 1] (fun _ : Fin 2 => (4 : ℝ)) 1 = 2 := by
  rw [repPenaltyWindow_eq 2 2 [0, 1, 1] _ (by norm_num) 0,
    repPenaltyWindow_eq 2 2 [0, 1, 1] _ (by norm_num) 1]; simp [pen]; norm_num
/-- Old `apply_repetition_penalty` (`nucleus_sampler.rs`, `sampler.rs`, `sampler_topk.rs`) lacked
`seen`: logit `4`, penalty `2`, token 3× gives `1/2` (old) vs `2` (new), so they differ. -/
theorem oldRepPenalty_differs : oldRepPenalty 2 [0, 0, 0] (fun _ : Fin 1 => (4 : ℝ)) 0 = 1 / 2 ∧
    repPenalty 2 [0, 0, 0] (fun _ : Fin 1 => (4 : ℝ)) 0 = 2 ∧
    ∃ (V : ℕ) (ρ : ℝ) (toks : List ℕ) (l : Fin V → ℝ),
      oldRepPenalty ρ toks l ≠ repPenalty ρ toks l := by
  have h1 : pen 2 4 = 2 := by rw [pen, if_pos (by norm_num)]; norm_num
  have h2 : pen 2 2 = 1 := by rw [pen, if_pos (by norm_num)]; norm_num
  have h3 : pen 2 1 = 1 / 2 := by rw [pen, if_pos (by norm_num)]
  have ho : oldRepPenalty 2 [0, 0, 0] (fun _ : Fin 1 => (4 : ℝ)) 0 = 1 / 2 := by
    simp [oldRepPenalty, h1, h2, h3]
  have hn : repPenalty 2 [0, 0, 0] (fun _ : Fin 1 => (4 : ℝ)) 0 = 2 := by
    rw [repPenalty_eq]; simp [h1]
  exact ⟨ho, hn, 1, 2, [0, 0, 0], fun _ => 4, fun h => by linarith [congrFun h 0]⟩
/-! ## 2. Temperature 0 -/
noncomputable def argmaxStep (st : ℕ × Option (ℕ × ℝ)) (v : ℝ) : ℕ × Option (ℕ × ℝ) :=
  (st.1 + 1, match st.2 with
    | none => some (st.1, v) | some (bi, bv) => if bv < v then some (st.1, v) else some (bi, bv))
noncomputable def argmaxValid (xs : List ℝ) : Option (ℕ × ℝ) := (xs.foldl argmaxStep (0, none)).2
def fHitGo (len : ℕ) (hit : ℕ → Bool) : ℕ → ℕ → ℕ
  | _, 0 => len - 1 | i, rem + 1 => if hit i then i else fHitGo len hit (i + 1) rem
def fHit (len : ℕ) (hit : ℕ → Bool) : ℕ := fHitGo len hit 0 len
def oneHot (k i : ℕ) : ℝ := if i = k then 1 else 0
noncomputable def sampleCdf (len : ℕ) (p : ℕ → ℝ) (r : ℝ) : ℕ :=
  fHit len (fun i => decide (r < ∑ j ∈ range (i + 1), p j))
private lemma argmaxStep_fst : ∀ (ys : List ℝ) n b, (ys.foldl argmaxStep (n, b)).1 = n + ys.length
  | [], _, _ => by simp
  | _ :: ys, n, b => by
    simp only [List.foldl_cons, argmaxStep, List.length_cons, argmaxStep_fst ys]; omega
private lemma fHitGo_skip (len : ℕ) (hit : ℕ → Bool) (rem : ℕ) :
    ∀ d i, (∀ j, i ≤ j → j < i + d → hit j = false) →
      fHitGo len hit i (d + rem) = fHitGo len hit (i + d) rem
  | 0, _, _ => by simp
  | d + 1, i, h => by
    rw [Nat.succ_add, fHitGo, h i le_rfl (by omega)]; simp only [Bool.false_eq_true, ite_false]
    rw [fHitGo_skip len hit rem d (i + 1) fun j _ _ => h j (by omega) (by omega),
      show i + 1 + d = i + (d + 1) by omega]
/-- `nucleus_sampler.rs` (`argmax_valid`, `greedy_filter`) & `aprender-serve/src/generate/mod.rs`
(`sample_greedy`, same strict-`>` scan from 0 on nonempty NaN-free inputs; differs on `[]` `Err` &
IEEE NaN at 0): returns lowest max index. `hne`: nonempty (`[]` → `None`); no NaN in `ℝ`. -/
theorem argmaxValid_spec (xs : List ℝ) (hne : xs ≠ []) : ∃ k v, argmaxValid xs = some (k, v) ∧
    ∃ hk : k < xs.length, xs[k] = v ∧ (∀ j (hj : j < xs.length), xs[j] ≤ v) ∧
      (∀ j (hj : j < k), xs[j]'(lt_trans hj hk) < v) := by
  revert hne; refine List.reverseRecOn xs (fun h => absurd rfl h) fun ys y ih _ => ?_
  by_cases hys : ys = []
  · subst hys; exact ⟨0, y, rfl, Nat.zero_lt_one, rfl,
      fun j hj => by cases j with | zero => exact le_rfl | succ _ => simp at hj,
      fun _ h => by omega⟩
  · obtain ⟨k, v, hres, hk, hval, hge, hlt⟩ := ih hys
    have hf : argmaxValid (ys ++ [y]) = if v < y then some (ys.length, y) else some (k, v) := by
      have hst : ys.foldl argmaxStep (0, none) = (ys.length, some (k, v)) :=
        Prod.ext (by simpa using argmaxStep_fst ys 0 none) hres
      simp only [argmaxValid, List.foldl_append, List.foldl_cons, List.foldl_nil, hst, argmaxStep]
    have happ : ∀ w, (∀ j (hj : j < ys.length), ys[j] ≤ w) → y ≤ w →
        ∀ j (hj : j < (ys ++ [y]).length), (ys ++ [y])[j] ≤ w := fun w h1 h2 j hj =>
      (lt_or_eq_of_le (show j ≤ ys.length by simp at hj; omega)).elim
        (fun h' => by rw [List.getElem_append_left h']; exact h1 j h') fun h' => by subst h'; simpa
    by_cases hvy : v < y
    · exact ⟨ys.length, y, by rw [hf, if_pos hvy], by simp, by simp,
        happ y (fun j hj => (lt_of_le_of_lt (hge j hj) hvy).le) le_rfl,
        fun j hj => by rw [List.getElem_append_left hj]; exact lt_of_le_of_lt (hge j hj) hvy⟩
    · exact ⟨k, v, by rw [hf, if_neg hvy], by simp; omega,
        by rw [List.getElem_append_left hk]; exact hval, happ v hge (not_lt.mp hvy),
        fun j hj => by rw [List.getElem_append_left (lt_trans hj hk)]; exact hlt j hj⟩
example : ∃ k v, argmaxValid [1, 5, 5, 2] = some (k, v) ∧ k < 4 := by
  obtain ⟨k, v, h, hk, _⟩ := argmaxValid_spec [1, 5, 5, 2] (by simp); exact ⟨k, v, h, hk⟩
/-- `nucleus_sampler.rs` (`greedy_filter` + `sample_from_logits`): on one-hot `k` (`exp(-inf)=0`),
returns `k` for `r ∈ [0, 1)`. `hk, hr0, hr1`: `k < len`, `0 ≤ r < 1` (`r<0`→`0`, `r≥1`→`len-1`). -/
theorem sampleCdf_oneHot (len k : ℕ) (r : ℝ) (hk : k < len) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    sampleCdf len (oneHot k) r = k := by
  have hcs : ∀ i, ∑ j ∈ range (i + 1), oneHot k j = if k ≤ i then 1 else 0 := by simp [oneHot]
  have h := fHitGo_skip len (fun i => decide (r < ∑ j ∈ range (i + 1), oneHot k j))
    (len - k - 1 + 1) k 0 fun j _ hjk => by
      dsimp only; rw [hcs j, if_neg (by omega)]; exact decide_eq_false (not_lt.mpr hr0)
  rw [show k + (len - k - 1 + 1) = len by omega] at h
  simpa [sampleCdf, fHit, fHitGo, hcs, hr1] using h
example : sampleCdf 5 (oneHot 1) (1 / 2) = 1 :=
  sampleCdf_oneHot 5 1 (1 / 2) (by omega) (by norm_num) (by norm_num)
/-- `nucleus_sampler.rs` (`greedy_filter` + `sample_from_logits`, `T = 0.0`): temperature 0 gives
the token with the largest logit (lowest index at a tie). `hne`: nonempty (`[]` → `None`);
`hr0, hr1`: `0 ≤ r < 1` (`r < 0` → `0`, `r ≥ 1` → `len - 1`); reals have no NaN. -/
theorem tempZero_spec (xs : List ℝ) (hne : xs ≠ []) (r : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    ∃ (k : ℕ) (hk : k < xs.length), argmaxValid xs = some (k, xs[k]) ∧
      (∀ j (hj : j < xs.length), xs[j] ≤ xs[k]) ∧
      (∀ j (hj : j < k), xs[j]'(lt_trans hj hk) < xs[k]) ∧
      sampleCdf xs.length (oneHot k) r = k := by
  obtain ⟨k, v, hres, hk, rfl, hge, hlt⟩ := argmaxValid_spec xs hne
  exact ⟨k, hk, hres, hge, hlt, sampleCdf_oneHot xs.length k r hk hr0 hr1⟩
example : ∃ (k : ℕ) (hk : k < 4),
    argmaxValid [1, 5, 5, 2] = some (k, ([1, 5, 5, 2] : List ℝ)[k]'hk) ∧
    sampleCdf 4 (oneHot k) (1 / 2) = k := by
  obtain ⟨k, hk, ha, _, _, hs⟩ :=
    tempZero_spec [1, 5, 5, 2] (by simp) (1 / 2) (by norm_num) (by norm_num)
  exact ⟨k, hk, ha, hs⟩
/-- `nucleus_sampler.rs` (`NucleusSampler::filter`, `TopKSampler::filter`): for strict unique max
`m`, `softmax(l / T)_m → 1` as `T → 0⁺`. `hmax`: `l j < l m` for `j ≠ m` (a `k`-way tie → `1/k`). -/
theorem softmax_temp_tendsto_one {n : ℕ} (l : Fin n → ℝ) (m : Fin n)
    (hmax : ∀ j, j ≠ m → l j < l m) : Filter.Tendsto
      (fun T : ℝ => Softmax.softmax (fun i => l i / T) m) (nhdsWithin 0 (Set.Ioi 0)) (nhds 1) := by
  have hterm : ∀ j, Tendsto (fun T : ℝ => Real.exp ((l j - l m) / T))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds (if j = m then 1 else 0)) := fun j => by
    by_cases h : j = m
    · subst h; simp
    · simp only [h, ite_false]; refine Real.tendsto_exp_atBot.comp (tendsto_atBot.mpr fun b => ?_)
      rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff]
      have hM : 0 < max 1 (1 - b) := lt_of_lt_of_le zero_lt_one (le_max_left _ _)
      refine ⟨-(l j - l m) / max 1 (1 - b), div_pos (by linarith [hmax j h]) hM, fun T hd hT => ?_⟩
      rw [Set.mem_Ioi] at hT; rw [Real.dist_eq, sub_zero, abs_of_pos hT] at hd
      exact (div_le_iff₀ hT).mpr
        (by nlinarith [(lt_div_iff₀ hM).mp hd, le_max_right (1 : ℝ) (1 - b)])
  have hsum : Tendsto (fun T : ℝ => ∑ j, Real.exp ((l j - l m) / T))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 1) := by
    simpa using tendsto_finset_sum univ fun j _ => hterm j
  have h1 : Tendsto (fun _ : ℝ => (1 : ℝ))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 1) := tendsto_const_nhds
  have hdiv := h1.div hsum one_ne_zero
  rw [div_one] at hdiv
  refine hdiv.congr fun T => ?_
  change 1 / ∑ j, Real.exp ((l j - l m) / T) = Softmax.softmax (fun i => l i / T) m
  simp only [Softmax.softmax, sub_div, Real.exp_sub, ← sum_div, one_div_div]
example : Tendsto (fun T : ℝ => Softmax.softmax (fun i : Fin 2 =>
    (if i = 0 then (1 : ℝ) else 5) / T) 1) (nhdsWithin 0 (Set.Ioi 0)) (nhds 1) :=
  softmax_temp_tendsto_one (fun i : Fin 2 => if i = 0 then 1 else 5) 1 fun j hj => by
    match j with | ⟨0, _⟩ => norm_num | ⟨1, _⟩ => exact absurd rfl hj
/-- `nucleus_sampler.rs`: at 2-way tie `[1, 1]`, `softmax(l / T)_0 = 1/2`, so limit as `T → 0⁺`
is not `1` (tied maxima split mass equally). No hypotheses. -/
theorem tied_temperature_limit_not_one : ¬ Filter.Tendsto (fun T : ℝ => Softmax.softmax
    (fun _ : Fin 2 => (1 : ℝ) / T) 0) (nhdsWithin 0 (Set.Ioi 0)) (nhds 1) := by
  have hc : ∀ T : ℝ, Softmax.softmax (fun _ : Fin 2 => (1 : ℝ) / T) 0 = 1 / 2 := fun T => by
    simp only [Softmax.softmax, Fin.sum_univ_two]
    have := Real.exp_pos (1 / T); rw [div_eq_div_iff (by linarith) (by norm_num)]; ring
  intro h; have hev := (Metric.tendsto_nhds.mp (h.congr hc)) (1 / 4) (by norm_num)
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev; obtain ⟨δ, hδ, hb⟩ := hev
  have hlt := @hb (δ / 2) (by rw [Real.dist_eq, sub_zero, abs_of_pos (by linarith)]; linarith)
    (show (0 : ℝ) < δ / 2 by linarith)
  rw [Real.dist_eq] at hlt; norm_num at hlt
/-- Old `nucleus_sampler.rs` (`sample_from_logits`, `T=0`): all-false `r < cumsum` tests return
`len - 1` (IEEE `x/0.0` NaN is tested, not proved over `ℝ`). `h`: all false (else first true). -/
theorem firstHit_all_false (len : ℕ) (hit : ℕ → Bool) (h : ∀ i < len, hit i = false) :
    fHit len hit = len - 1 := by
  simpa [fHit, fHitGo] using fHitGo_skip len hit 0 len 0 fun j _ hj => h j (by omega)
example : fHit 5 (fun _ => false) = 4 := firstHit_all_false 5 _ fun _ _ => rfl
/-- Old vs repaired `T = 0.0` (`nucleus_sampler.rs`) on `[1, 5, 2, 0, 3]`: all-false tests (IEEE
NaN in old code, tested not proved) give `4`; repaired gives `1` for all `r ∈ [0, 1)`. -/
theorem oldTempZero_vs_new : fHit 5 (fun _ => false) = 4 ∧
    argmaxValid [1, 5, 2, 0, 3] = some (1, 5) ∧
    ∀ r : ℝ, 0 ≤ r → r < 1 → sampleCdf 5 (oneHot 1) r = 1 :=
  ⟨firstHit_all_false 5 _ fun _ _ => rfl,
    by have hc : (1 : ℝ) < 5 ∧ ¬((5 : ℝ) < 2) ∧ ¬((5 : ℝ) < 0) ∧ ¬((5 : ℝ) < 3) := by norm_num
       simp [argmaxValid, argmaxStep, hc],
    fun r h0 h1 => sampleCdf_oneHot 5 1 r (by omega) h0 h1⟩
end ProvableContracts.Autograd
