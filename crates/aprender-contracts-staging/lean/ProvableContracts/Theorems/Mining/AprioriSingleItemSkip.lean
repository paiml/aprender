/-!
# Apriori Single-Item Index Skip & Binary Search Equivalence (#9856 / #9885)
Contract: `contracts/apr-page-lib-mining-v1.yaml` (`MINING-EQ-001`, `crates/aprender-core/src/mining/mod.rs`).
Models pair generation, non-existence of association rules for `< 2` frequent items,
stateful prior-result clearing in `Apriori::fit`, and binary search (`items.binary_search`)
on `Array Nat` (unconditional hit/miss soundness + completeness/uniqueness on sorted arrays).
Pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.Mining.AprioriSingleItemSkip
def genPairs : List Nat → List (Nat × Nat)
  | [] => []
  | a :: rest => rest.map (fun b => (a, b)) ++ genPairs rest
structure AprioriState where
  frequentItemsets : List (List Nat)
  rules : List (List Nat × List Nat)
  deriving DecidableEq, Repr
def clearState (st : AprioriState) : AprioriState :=
  { st with frequentItemsets := [], rules := [] }
def fitFastPath (l1 : List Nat) (prior : AprioriState) : AprioriState :=
  let base := clearState prior
  { base with frequentItemsets := base.frequentItemsets ++ l1.map (fun x => [x]) }
def fitFullPipeline (l1 : List Nat) (prior : AprioriState)
    (expand : List (Nat × Nat) → List (List Nat))
    (mkRules : List (List Nat) → List (List Nat × List Nat)) : AprioriState :=
  let base := clearState prior
  let itemsets := base.frequentItemsets ++ l1.map (fun x => [x]) ++
    (match genPairs l1 with | [] => [] | ps => expand ps)
  { base with frequentItemsets := itemsets, rules := base.rules ++ mkRules itemsets }
/-- Binary search on `[lo, hi)` of `arr`, matching Rust `slice::binary_search`. -/
def bsearchGo (arr : Array Nat) (x lo hi : Nat) : Option Nat :=
  if lo < hi then
    match arr[lo + (hi - lo) / 2]? with
    | none => none
    | some v =>
      if v = x then some (lo + (hi - lo) / 2)
      else if v < x then bsearchGo arr x (lo + (hi - lo) / 2 + 1) hi
      else bsearchGo arr x lo (lo + (hi - lo) / 2)
  else none
termination_by hi - lo
def bsearch (arr : Array Nat) (x : Nat) : Option Nat := bsearchGo arr x 0 arr.size
theorem bsearch_correct (arr : Array Nat) (x : Nat) :
    (∀ idx, bsearch arr x = some idx → arr[idx]? = some x) ∧
    ((∀ j (hj : j < arr.size), arr[j] ≠ x) → bsearch arr x = none) ∧
    ((∀ i j (hi : i < arr.size) (hj : j < arr.size), i < j → arr[i] < arr[j]) →
      ∀ j (hj : j < arr.size), arr[j] = x → bsearch arr x = some j) := by
  have hsound : ∀ idx, bsearch arr x = some idx → arr[idx]? = some x := by
    intro idx
    have hgo : ∀ lo hi, bsearchGo arr x lo hi = some idx → arr[idx]? = some x := by
      intro lo hi; induction lo, hi using bsearchGo.induct arr x with
      | case1 lo hi hlt hnone => intro h; unfold bsearchGo at h; simp [hlt, hnone] at h
      | case2 lo hi hlt hv => intro h; unfold bsearchGo at h; simp [hlt, hv] at h; subst h; exact hv
      | case3 lo hi hlt v hv hvne hvlt ih => intro h; unfold bsearchGo at h; simp [hlt, hv, hvne, hvlt] at h; exact ih h
      | case4 lo hi hlt v hv hvne hvge ih => intro h; unfold bsearchGo at h; simp [hlt, hv, hvne, hvge] at h; exact ih h
      | case5 lo hi hge => intro h; unfold bsearchGo at h; simp [hge] at h
    exact hgo 0 arr.size
  refine ⟨hsound, ?_, ?_⟩
  · intro hmiss
    cases hb : bsearch arr x with
    | none => rfl
    | some idx =>
      have hget := hsound idx hb
      have hlt : idx < arr.size := by
        cases Nat.lt_or_ge idx arr.size with
        | inl h => exact h
        | inr hge => rw [Array.getElem?_eq_none hge] at hget; cases hget
      have hval : arr[idx] = x := by simpa [Array.getElem?_eq_getElem hlt] using hget
      exact absurd hval (hmiss idx hlt)
  · intro hsort j hj hval
    have hgo : ∀ lo hi, lo ≤ j → j < hi → hi ≤ arr.size → bsearchGo arr x lo hi = some j := by
      intro lo hi; induction lo, hi using bsearchGo.induct arr x with
      | case1 lo hi hlt hnone =>
        intro _ _ hhis; have hmid : lo + (hi - lo) / 2 < arr.size := by omega
        simp [Array.getElem?_eq_getElem hmid] at hnone
      | case2 lo hi hlt hv =>
        intro _ _ hhis; have hmid : lo + (hi - lo) / 2 < arr.size := by omega
        have hvm : arr[lo + (hi - lo) / 2] = x := by simpa [Array.getElem?_eq_getElem hmid] using hv
        have hmj : lo + (hi - lo) / 2 = j := by
          by_cases h1 : lo + (hi - lo) / 2 < j
          · have := hsort _ j hmid hj h1; omega
          · by_cases h2 : j < lo + (hi - lo) / 2
            · have := hsort j _ hj hmid h2; omega
            · omega
        unfold bsearchGo; simp [hlt, hv]; exact hmj
      | case3 lo hi hlt v hv hvne hvlt ih =>
        intro _ hjhi hhis; have hmid : lo + (hi - lo) / 2 < arr.size := by omega
        have hvm : arr[lo + (hi - lo) / 2] = v := by simpa [Array.getElem?_eq_getElem hmid] using hv
        have hltj : lo + (hi - lo) / 2 < j := by
          by_cases hle : j ≤ lo + (hi - lo) / 2
          · by_cases heq : j = lo + (hi - lo) / 2
            · subst heq; omega
            · have := hsort j _ hj hmid (by omega); omega
          · omega
        unfold bsearchGo; simp [hlt, hv, hvne, hvlt]; exact ih (by omega) hjhi hhis
      | case4 lo hi hlt v hv hvne hvge ih =>
        intro hlo _ hhis; have hmid : lo + (hi - lo) / 2 < arr.size := by omega
        have hvm : arr[lo + (hi - lo) / 2] = v := by simpa [Array.getElem?_eq_getElem hmid] using hv
        have hjlt : j < lo + (hi - lo) / 2 := by
          by_cases hle : lo + (hi - lo) / 2 ≤ j
          · by_cases heq : lo + (hi - lo) / 2 = j
            · subst heq; omega
            · have := hsort _ j hmid hj (by omega); omega
          · omega
        unfold bsearchGo; simp [hlt, hv, hvne, hvge]; exact ih hlo hjlt (by omega)
      | case5 lo hi hge => intro _ _ _; omega
    exact hgo 0 arr.size (Nat.zero_le j) hj (Nat.le_refl _)
/-- Combined soundness property for `MINING-EQ-001` (valid for empty `arr` and absent `x`). -/
theorem apriori_single_item_skip_sound (l1 : List Nat) (prior : AprioriState) (h : l1.length < 2)
    (expand : List (Nat × Nat) → List (List Nat))
    (mkRules : List (List Nat) → List (List Nat × List Nat))
    (hRules : ∀ s, (∀ x ∈ s, x.length < 2) → mkRules s = [])
    (arr : Array Nat) (x : Nat) :
    genPairs l1 = [] ∧
    (∀ A B, A ≠ [] → B ≠ [] → (∀ y ∈ A, y ∈ l1) → (∀ y ∈ B, y ∈ l1) → (∀ y ∈ A, y ∉ B) → False) ∧
    (fitFastPath l1 prior = fitFullPipeline l1 prior expand mkRules ∧ (fitFastPath l1 prior).rules = []) ∧
    (∀ idx, bsearch arr x = some idx → arr[idx]? = some x) ∧
    ((∀ j (hj : j < arr.size), arr[j] ≠ x) → bsearch arr x = none) ∧
    ((∀ i j (hi : i < arr.size) (hj : j < arr.size), i < j → arr[i] < arr[j]) →
      ∀ j (hj : j < arr.size), arr[j] = x → bsearch arr x = some j) := by
  have hpairs : genPairs l1 = [] := by
    cases l1 with | nil => rfl | cons _ rest => cases rest with | nil => rfl | cons _ _ => simp at h; omega
  have hnorules : ∀ A B, A ≠ [] → B ≠ [] → (∀ y ∈ A, y ∈ l1) → (∀ y ∈ B, y ∈ l1) → (∀ y ∈ A, y ∉ B) → False := by
    intro A B hA hB hsA hsB hd
    cases hAe : A with | nil => exact hA hAe | cons a _ =>
    cases hBe : B with | nil => exact hB hBe | cons b _ =>
      have ha : a ∈ l1 := hsA a (by simp [hAe]); have hb : b ∈ l1 := hsB b (by simp [hBe])
      have hne : a ≠ b := fun heq => hd a (by simp [hAe]) (by simp [hBe, heq])
      cases l1 with | nil => cases ha | cons _ rest =>
        cases rest with | nil => simp at ha hb; exact hne (ha.trans hb.symm) | cons _ _ => simp at h; omega
  have hfast : fitFastPath l1 prior = fitFullPipeline l1 prior expand mkRules ∧ (fitFastPath l1 prior).rules = [] := by
    unfold fitFastPath fitFullPipeline clearState; rw [hpairs]
    have hlen : ∀ y ∈ l1.map (fun z => [z]), y.length < 2 := by
      intro y hy; simp only [List.mem_map] at hy; rcases hy with ⟨_, _, rfl⟩; simp
    simp [hRules _ hlen]
  have ⟨hbs, hbm, hbc⟩ := bsearch_correct arr x
  exact ⟨hpairs, hnorules, hfast, hbs, hbm, hbc⟩
end ProvableContracts.Theorems.Mining.AprioriSingleItemSkip
