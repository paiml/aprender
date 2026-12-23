import ProvableContracts.Basic
import Mathlib.Data.List.Sort
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic

/-!
# Pruning and merging finished models: the weighted mean, magnitude pruning, whole layers

Code: `aprender-core/src/format/converter/merge.rs` (`calculate_merge_weights`, `merge_tensors`,
`verify_tensor_compatibility`), `apr-cli/src/commands/prune_include_01.rs` (`prune_magnitude`,
`check_layers_present`, `prune_depth`), `aprender-core/src/pruning/mask/mod.rs`
(`generate_unstructured_mask`). SLERP is in `PruneMergeSlerp`, the scored methods in
`PruneMergeScores`.

The merge arithmetic is stated over the real numbers (the code rounds to f32). Pruning is stated
over the rationals: every finite f32 is one, and `abs` and `<` are exact on them, so nothing is
rounded there.
-/

namespace ProvableContracts.Models

/-! ## (1) Weighted merge -/

/-- One number of `apr merge --strategy weighted`. Each entry of `ms` is one model: its value at
this place and its raw weight. As in the code: refuse a weight sum that is not positive, divide
every weight by the sum, add up `value * weight` from 0 on. `average` is the case of equal weights.
-/
noncomputable def mergeAt (ms : List (ℝ × ℝ)) : Option ℝ :=
  let sum := (ms.map Prod.snd).sum
  if sum ≤ 0 then none
  else some (ms.foldl (fun acc m => acc + m.1 * (m.2 / sum)) 0)

private lemma foldl_add (f : ℝ × ℝ → ℝ) (ms : List (ℝ × ℝ)) (a : ℝ) :
    ms.foldl (fun acc m => acc + f m) a = a + (ms.map f).sum := by
  induction ms generalizing a with
  | nil => simp
  | cons m ms ih => simp [ih, add_assoc]

private lemma sum_div (S : ℝ) (ms : List (ℝ × ℝ)) :
    (ms.map fun m => m.1 * (m.2 / S)).sum = (ms.map fun m => m.1 * m.2).sum / S := by
  induction ms with
  | nil => simp
  | cons m ms ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- The closed form of the loop: the weighted sum over the sum of the weights. -/
theorem mergeAt_eq (ms : List (ℝ × ℝ)) (h : 0 < (ms.map Prod.snd).sum) :
    mergeAt ms = some ((ms.map fun m => m.1 * m.2).sum / (ms.map Prod.snd).sum) := by
  simp only [mergeAt, if_neg (not_le.mpr h)]
  rw [foldl_add (fun m => m.1 * (m.2 / (ms.map Prod.snd).sum)), sum_div, zero_add]

/-- Weights that already add up to 1 are used as they are. -/
theorem merge_sum_one (ms : List (ℝ × ℝ)) (h : (ms.map Prod.snd).sum = 1) :
    mergeAt ms = some (ms.map fun m => m.1 * m.2).sum := by
  rw [mergeAt_eq ms (by rw [h]; exact one_pos), h, div_one]

/-- Models that agree at a place give that value back, whatever the weights (sum > 0). -/
theorem merge_equal_models (ms : List (ℝ × ℝ)) (c : ℝ) (h : 0 < (ms.map Prod.snd).sum)
    (hc : ∀ m ∈ ms, m.1 = c) : mergeAt ms = some c := by
  have hs : (ms.map fun m => m.1 * m.2).sum = c * (ms.map Prod.snd).sum := by
    clear h
    induction ms with
    | nil => simp
    | cons m ms ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih fun x hx => hc x (List.mem_cons_of_mem _ hx), hc m List.mem_cons_self]; ring
  rw [mergeAt_eq ms h, hs, mul_div_assoc, div_self h.ne', mul_one]

/-- The order of the models, each with its weight, does not matter. -/
theorem merge_order {ms ms' : List (ℝ × ℝ)} (h : ms.Perm ms') : mergeAt ms = mergeAt ms' := by
  have hw := (h.map Prod.snd).sum_eq
  rcases le_or_gt (ms.map Prod.snd).sum 0 with h0 | h0
  · simp only [mergeAt, if_pos h0, if_pos (hw ▸ h0)]
  · rw [mergeAt_eq ms h0, mergeAt_eq ms' (hw ▸ h0), hw, (h.map _).sum_eq]

/-- All the weight on one model gives that model, wherever it stands in the list. -/
theorem merge_weight_on_one (l r : List (ℝ × ℝ)) (x w : ℝ) (hw : 0 < w)
    (hl : ∀ m ∈ l, m.2 = 0) (hr : ∀ m ∈ r, m.2 = 0) : mergeAt (l ++ (x, w) :: r) = some x := by
  have zero : ∀ ms : List (ℝ × ℝ), (∀ m ∈ ms, m.2 = 0) →
      (ms.map Prod.snd).sum = 0 ∧ (ms.map fun m => m.1 * m.2).sum = 0 := by
    intro ms h
    induction ms with
    | nil => simp
    | cons m ms ih =>
      have := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
      simp [this, h m List.mem_cons_self]
  obtain ⟨l1, l2⟩ := zero l hl
  obtain ⟨r1, r2⟩ := zero r hr
  have hs : ((l ++ (x, w) :: r).map Prod.snd).sum = w := by
    rw [List.map_append, List.sum_append, l1, List.map_cons, List.sum_cons, r1]; simp
  rw [mergeAt_eq _ (by rw [hs]; exact hw), hs, List.map_append, List.sum_append, l2, List.map_cons,
    List.sum_cons, r2, zero_add, add_zero, mul_div_assoc, div_self hw.ne', mul_one]

/-- It is a mean: with weights that are not negative the result lies between the smallest and the
largest value. `apr merge` refuses a negative weight; the library call `apr_merge` does not, and
then this fails (next example). -/
theorem merge_between (ms : List (ℝ × ℝ)) (lo hi : ℝ) (h : 0 < (ms.map Prod.snd).sum)
    (hw : ∀ m ∈ ms, 0 ≤ m.2) (hv : ∀ m ∈ ms, lo ≤ m.1 ∧ m.1 ≤ hi) :
    ∃ v, mergeAt ms = some v ∧ lo ≤ v ∧ v ≤ hi := by
  have hb : lo * (ms.map Prod.snd).sum ≤ (ms.map fun m => m.1 * m.2).sum ∧
      (ms.map fun m => m.1 * m.2).sum ≤ hi * (ms.map Prod.snd).sum := by
    clear h
    induction ms with
    | nil => simp
    | cons m ms ih =>
      obtain ⟨i1, i2⟩ := ih (fun x hx => hw x (List.mem_cons_of_mem _ hx))
        fun x hx => hv x (List.mem_cons_of_mem _ hx)
      obtain ⟨b1, b2⟩ := hv m List.mem_cons_self
      have h1 := mul_le_mul_of_nonneg_right b1 (hw m List.mem_cons_self)
      have h2 := mul_le_mul_of_nonneg_right b2 (hw m List.mem_cons_self)
      simp only [List.map_cons, List.sum_cons]
      constructor <;> linarith
  exact ⟨_, mergeAt_eq ms h, (le_div_iff₀ h).mpr hb.1, (div_le_iff₀ h).mpr hb.2⟩

/-- 2 with weight 3 and 6 with weight 1 give 3; it stands between 2 and 6. -/
example : mergeAt [(2, 3), (6, 1)] = some 3 := by
  rw [mergeAt_eq [(2, 3), (6, 1)] (show (0 : ℝ) < 3 + (1 + 0) by norm_num)]
  exact congrArg some (show ((2 : ℝ) * 3 + (6 * 1 + 0)) / (3 + (1 + 0)) = 3 by norm_num)
example : mergeAt [(6, 1), (2, 3)] = mergeAt [(2, 3), (6, 1)] :=
  merge_order (List.Perm.swap (2, 3) (6, 1) [])
example : mergeAt [(7, 1 / 4), (7, 3 / 4)] = some 7 :=
  merge_equal_models _ _ (show (0 : ℝ) < 1 / 4 + (3 / 4 + 0) by norm_num) (by simp)
example : mergeAt [(5, 0), (9, 1), (4, 0)] = some 9 :=
  merge_weight_on_one [(5, 0)] [(4, 0)] 9 1 one_pos (by simp) (by simp)
/-- The library accepts the weights 2 and -1: from 0 and 1 it makes -1, which is no mean. -/
example : mergeAt [(0, 2), (1, -1)] = some (-1) := by
  rw [mergeAt_eq [(0, 2), (1, -1)] (show (0 : ℝ) < 2 + (-1 + 0) by norm_num)]
  exact congrArg some (show ((0 : ℝ) * 2 + (1 * -1 + 0)) / (2 + (-1 + 0)) = -1 by norm_num)

/-! ## (6) Every tensor of the reference is written exactly once -/

/-- The loop of all merge strategies but `passthrough`, and of `prune_depth`: a new `BTreeMap`, one
`insert(name, value)` for each entry. A second insert under the same name replaces the first. -/
def insertAll {κ γ : Type*} [DecidableEq κ] (l : List (κ × γ)) : κ → Option γ :=
  l.foldl (fun m e x => if x = e.1 then some e.2 else m x) fun _ => none

private lemma foldl_other {κ γ : Type*} [DecidableEq κ] (l : List (κ × γ)) (m : κ → Option γ)
    (x : κ) (h : x ∉ l.map Prod.fst) :
    l.foldl (fun m e x => if x = e.1 then some e.2 else m x) m x = m x := by
  induction l generalizing m with
  | nil => rfl
  | cons e l ih =>
    rw [List.map_cons, List.mem_cons, not_or] at h
    rw [List.foldl_cons, ih _ h.2, if_neg h.1]

/-- With distinct names nothing is replaced: every entry is found under its name with its own
value, and there is no other name. -/
theorem insertAll_once {κ γ : Type*} [DecidableEq κ] (l : List (κ × γ))
    (hn : (l.map Prod.fst).Nodup) :
    (∀ e ∈ l, insertAll l e.1 = some e.2) ∧ ∀ x, x ∉ l.map Prod.fst → insertAll l x = none := by
  refine ⟨?_, fun x hx => foldl_other l _ x hx⟩
  suffices h : ∀ m : κ → Option γ, ∀ e ∈ l,
      l.foldl (fun m e x => if x = e.1 then some e.2 else m x) m e.1 = some e.2 from h _
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons, List.nodup_cons] at hn
    intro m e he
    rcases List.mem_cons.mp he with rfl | he
    · rw [List.foldl_cons, foldl_other l _ _ hn.1, if_pos rfl]
    · rw [List.foldl_cons]; exact ih hn.2 _ e he

/-- `merge_tensors`: for each tensor of the first model one insert, under the same name, of what
`f` makes of it. -/
def mergedModel {κ β γ : Type*} [DecidableEq κ] (ref : List (κ × β)) (f : κ → β → γ) :
    κ → Option γ := insertAll (ref.map fun e => (e.1, f e.1 e.2))

/-- The merged file has every tensor of the first model once, and no other. -/
theorem merged_keeps_every_tensor {κ β γ : Type*} [DecidableEq κ] (ref : List (κ × β))
    (f : κ → β → γ) (hn : (ref.map Prod.fst).Nodup) :
    (∀ e ∈ ref, mergedModel ref f e.1 = some (f e.1 e.2)) ∧
      ∀ x, x ∉ ref.map Prod.fst → mergedModel ref f x = none := by
  have names : (ref.map fun e => (e.1, f e.1 e.2)).map Prod.fst = ref.map Prod.fst := by simp
  have h := insertAll_once (ref.map fun e => (e.1, f e.1 e.2)) (names ▸ hn)
  exact ⟨fun e he => h.1 (e.1, f e.1 e.2) (List.mem_map.mpr ⟨e, he, rfl⟩),
    fun x hx => h.2 x (names ▸ hx)⟩

/-- `verify_tensor_compatibility`: the same number of tensors, and each name of the first model is
there in the other with the same shape. -/
def mergeCompatible {κ σ : Type*} (ref other : List (κ × σ)) : Prop :=
  other.length = ref.length ∧ ∀ e ∈ ref, e ∈ other

/-- The check is one-sided, but it is enough: the other model has no name that the first lacks, so
the merge drops nothing of any input. -/
theorem compatible_same_names {κ σ : Type*} (ref other : List (κ × σ))
    (hr : (ref.map Prod.fst).Nodup) (h : mergeCompatible ref other) (x : κ) :
    x ∈ other.map Prod.fst ↔ x ∈ ref.map Prod.fst := by
  have hp : ref.Perm other :=
    (List.subperm_of_subset hr.of_map h.2).perm_of_length_le h.1.le
  exact ((hp.map Prod.fst).mem_iff).symm

example : mergeCompatible [("a", 2), ("b", 3)] [("b", 3), ("a", 2)] := by simp [mergeCompatible]
/-- Without the count (as in `entrenar::merge::validate_models`) an extra tensor passes the check
and is lost: `c` is in the other model and not in the merged one. -/
example : (∀ e ∈ [("a", 2)], e ∈ [("a", 2), ("c", 5)]) ∧
    mergedModel [("a", 2)] (fun _ v => v) "c" = none := by decide

/-! ## (3) Pruning by magnitude, `apr prune --method magnitude` -/

/-- `cutoff_idx` of `prune_magnitude`: the whole part of `n * s`, but never the last index. `s` is
the f32 the option was read into; the product is exact in f64 for tensors below 2^29 values. -/
def pruneCut (n : ℕ) (s : ℚ) : ℕ := min ⌊n * s⌋₊ (n - 1)

/-- The magnitudes in ascending order. (The code sorts unstably; equal numbers cannot be told
apart, so the sorted list is the same.) -/
def sortedAbs (xs : List ℚ) : List ℚ := (xs.map abs).insertionSort (· ≤ ·)

/-- The limit: the magnitude that stands at the cut. -/
def pruneLimit (xs : List ℚ) (k : ℕ) : ℚ := (sortedAbs xs).getD k 0

/-- `prune_magnitude` for one tensor: zero where `|v| < limit`, the value itself otherwise. -/
def pruneMagnitude (xs : List ℚ) (s : ℚ) : List ℚ :=
  xs.map fun v => if |v| < pruneLimit xs (pruneCut xs.length s) then 0 else v

private lemma sorted_split (xs : List ℚ) (k : ℕ) (hk : k < xs.length) :
    (sortedAbs xs).Perm (xs.map abs) ∧ (sortedAbs xs).length = xs.length ∧
    (∀ x ∈ (sortedAbs xs).take k, x ≤ pruneLimit xs k) ∧
    ∀ x ∈ (sortedAbs xs).drop k, pruneLimit xs k ≤ x := by
  have hp : (sortedAbs xs).Perm (xs.map abs) := List.perm_insertionSort _ _
  have hl : (sortedAbs xs).length = xs.length := by rw [hp.length_eq, List.length_map]
  have hs : (sortedAbs xs).Pairwise (· ≤ ·) := List.pairwise_insertionSort _ _
  have hk' : k < (sortedAbs xs).length := hl ▸ hk
  have hlim : pruneLimit xs k = (sortedAbs xs)[k] := by
    rw [pruneLimit, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk', Option.getD_some]
  have hd : (sortedAbs xs).drop k = pruneLimit xs k :: (sortedAbs xs).drop (k + 1) := by
    rw [hlim]; exact List.drop_eq_getElem_cons hk'
  rw [← List.take_append_drop k (sortedAbs xs), hd, List.pairwise_append] at hs
  refine ⟨hp, hl, fun x hx => hs.2.2 x hx _ List.mem_cons_self, fun x hx => ?_⟩
  rw [hd] at hx
  rcases List.mem_cons.mp hx with rfl | hx
  · exact le_rfl
  · exact (List.pairwise_cons.mp hs.2.1).1 x hx

private lemma count_sorted (xs : List ℚ) (k : ℕ) (hk : k < xs.length) :
    xs.countP (fun v => |v| < pruneLimit xs k) =
      ((sortedAbs xs).take k).countP (· < pruneLimit xs k) := by
  obtain ⟨hp, -, -, hd⟩ := sorted_split xs k hk
  have h1 : xs.countP (fun v => |v| < pruneLimit xs k) =
      (xs.map abs).countP (· < pruneLimit xs k) := by
    rw [List.countP_map]; rfl
  rw [h1, ← hp.countP_eq]
  conv_lhs => rw [← List.take_append_drop k (sortedAbs xs)]
  rw [List.countP_append, Nat.add_eq_left, List.countP_eq_zero]
  intro x hx; simpa using hd x hx

/-- Never more go than asked for, whatever the values are. -/
theorem prune_at_most (xs : List ℚ) (s : ℚ) :
    xs.countP (fun v => |v| < pruneLimit xs (pruneCut xs.length s)) ≤ pruneCut xs.length s := by
  rcases xs.length.eq_zero_or_pos with h0 | h0
  · rw [List.length_eq_zero_iff.mp h0]; simp
  · have hk : pruneCut xs.length s < xs.length := by unfold pruneCut; omega
    rw [count_sorted xs _ hk]
    exact List.countP_le_length.trans (List.length_take_le _ _)

/-- Exactly as many zeros as promised, if no two weights have the same magnitude (and at least one
zero was asked for). Without that condition it is false: see `prune_all_equal`. -/
theorem prune_zero_count (xs : List ℚ) (s : ℚ) (hd : (xs.map abs).Nodup)
    (hk : 1 ≤ pruneCut xs.length s) :
    (pruneMagnitude xs s).count 0 = pruneCut xs.length s := by
  set k := pruneCut xs.length s with hkdef
  have hk' : k < xs.length := by rw [hkdef]; unfold pruneCut at *; omega
  obtain ⟨hp, hl, ht, hdr⟩ := sorted_split xs k hk'
  have hn : (sortedAbs xs).Nodup := hp.nodup_iff.mpr hd
  have hmem : pruneLimit xs k ∈ (sortedAbs xs).drop k := by
    rw [List.drop_eq_getElem_cons (hl ▸ hk'), pruneLimit, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem (hl ▸ hk'), Option.getD_some]
    exact List.mem_cons_self
  rw [← List.take_append_drop k (sortedAbs xs), List.nodup_append] at hn
  have hlt : ∀ x ∈ (sortedAbs xs).take k, x < pruneLimit xs k := fun x hx =>
    lt_of_le_of_ne (ht x hx) (hn.2.2 x hx _ hmem)
  have hlen : ((sortedAbs xs).take k).length = k := by
    rw [List.length_take, hl]; omega
  have hcount : xs.countP (fun v => |v| < pruneLimit xs k) = k := by
    rw [count_sorted xs k hk', List.countP_eq_length.mpr (by simpa using hlt), hlen]
  have hpos : 0 < pruneLimit xs k := by
    obtain ⟨x, hx⟩ := List.exists_mem_of_length_pos
      (show 0 < ((sortedAbs xs).take k).length by rw [hlen]; exact hk)
    have hx' : x ∈ xs.map abs := hp.mem_iff.mp (List.mem_of_mem_take hx)
    obtain ⟨v, -, rfl⟩ := List.mem_map.mp hx'
    exact lt_of_le_of_lt (abs_nonneg v) (hlt _ hx)
  rw [← hcount, List.count, pruneMagnitude, List.countP_map]
  refine List.countP_congr fun v _ => ?_
  by_cases hv : |v| < pruneLimit xs k
  · simp [← hkdef, hv]
  · have hv0 : v ≠ 0 := fun h => hv (by simpa [h] using hpos)
    simp [← hkdef, hv, hv0]

/-- What stays is unchanged, and it is larger than everything that went. (`xs[j] ≠ 0`: a weight that
is 0 already looks the same whether it stays or goes.) -/
theorem prune_order (xs : List ℚ) (s : ℚ) (i j : ℕ) (hi : i < xs.length) (hj : j < xs.length)
    (gone : (pruneMagnitude xs s)[i]'(by simpa [pruneMagnitude] using hi) = 0)
    (hi0 : xs[i] ≠ 0)
    (stays : (pruneMagnitude xs s)[j]'(by simpa [pruneMagnitude] using hj) ≠ 0) :
    (pruneMagnitude xs s)[j]'(by simpa [pruneMagnitude] using hj) = xs[j] ∧ |xs[i]| < |xs[j]| := by
  simp only [pruneMagnitude, List.getElem_map] at *
  have h1 : |xs[i]| < pruneLimit xs (pruneCut xs.length s) := by
    by_contra h; rw [if_neg h] at gone; exact hi0 gone
  have h2 : ¬ |xs[j]| < pruneLimit xs (pruneCut xs.length s) := fun h => stays (if_pos h)
  exact ⟨if_neg h2, lt_of_lt_of_le h1 (not_lt.mp h2)⟩

/-- The defect: when all weights have the same magnitude, nothing is pruned at all, whatever share
was asked for. The command still ends with "Pruning Complete". -/
theorem prune_all_equal (xs : List ℚ) (s c : ℚ) (h : ∀ v ∈ xs, |v| = c) :
    pruneMagnitude xs s = xs := by
  have key : ∀ v ∈ xs, ¬ |v| < pruneLimit xs (pruneCut xs.length s) := by
    intro v hv
    have h0 : 0 < xs.length := List.length_pos_of_mem hv
    have hk : pruneCut xs.length s < xs.length := by unfold pruneCut; omega
    obtain ⟨hp, hl, -, -⟩ := sorted_split xs _ hk
    have hm : pruneLimit xs (pruneCut xs.length s) ∈ sortedAbs xs := by
      rw [pruneLimit, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (hl ▸ hk),
        Option.getD_some]
      exact List.getElem_mem _
    obtain ⟨w, hw, hwe⟩ := List.mem_map.mp (hp.mem_iff.mp hm)
    rw [← hwe, h w hw, h v hv]; exact lt_irrefl _
  unfold pruneMagnitude
  conv_rhs => rw [← List.map_id xs]
  exact List.map_congr_left fun v hv => if_neg (key v hv)

/-- Half of `1, -2, 3, -4`: the two smallest go. -/
example : pruneMagnitude [1, -2, 3, -4] (1 / 2) = [0, 0, 3, -4] := by decide +kernel
/-- Half of `5, 5, -5, 5`: two zeros were promised, none is written. -/
example : pruneMagnitude [5, 5, -5, 5] (1 / 2) = [5, 5, -5, 5] ∧ pruneCut 4 (1 / 2) = 2 := by
  decide +kernel
/-- One tie at the cut is enough: 2 of 4 were asked for, 1 goes. -/
example : pruneMagnitude [1, 2, 2, 3] (1 / 2) = [0, 2, 2, 3] := by decide +kernel
/-- `--sparsity 1` is accepted and leaves the largest weight standing. -/
example : pruneMagnitude [1, 2, 3, 4] 1 = [0, 0, 0, 4] := by decide +kernel
/-- `--sparsity 0.7` is read as the f32 11744051/2^24, just below 0.7: of 10 values 6 go, not 7. -/
example : pruneCut 10 (11744051 / 16777216) = 6 := by decide +kernel

/-! ### The same rule in the library: `generate_unstructured_mask` -/

/-- `generate_unstructured_mask` with `k = num_prune`: keep (1) only what is ABOVE the k-th smallest
score, prune (0) the rest; nothing for `k = 0`, everything for `k ≥ n`. -/
def unstructuredMask (scores : List ℚ) (k : ℕ) : List ℚ :=
  scores.map fun v =>
    if k = 0 then 1 else if scores.length ≤ k then 0
    else if v > (scores.insertionSort (· ≤ ·)).getD (k - 1) 0 then 1 else 0

/-- The library errs to the other side: equal scores all go, whatever `k ≥ 1` was asked for. -/
theorem mask_all_equal (scores : List ℚ) (c : ℚ) (k : ℕ) (hk : 1 ≤ k)
    (h : ∀ v ∈ scores, v = c) : ∀ m ∈ unstructuredMask scores k, m = 0 := by
  intro m hm
  obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hm
  rw [if_neg (by omega)]
  split_ifs with h1 h2
  · rfl
  · exfalso
    have hl : k - 1 < (scores.insertionSort (· ≤ ·)).length := by
      rw [List.length_insertionSort]; omega
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl, Option.getD_some] at h2
    have := h _ ((List.mem_insertionSort _).mp (List.getElem_mem hl))
    rw [this, h v hv] at h2; exact lt_irrefl _ h2
  · rfl

/-- One of four equal weights was to go; all four go. -/
example : unstructuredMask [1, 1, 1, 1] 1 = [0, 0, 0, 0] := by decide +kernel
example : unstructuredMask [4, 1, 3, 2] 2 = [1, 0, 1, 0] := by decide +kernel

end ProvableContracts.Models
