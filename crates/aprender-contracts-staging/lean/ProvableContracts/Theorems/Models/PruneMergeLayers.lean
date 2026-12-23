import ProvableContracts.Basic
import Mathlib.Data.List.Dedup
import Mathlib.Tactic

/-!
# Removing whole layers: `apr prune --method depth --remove-layers ...`

Code: `apr-cli/src/commands/prune_include_01.rs` (`check_layers_present`, `prune_depth`) and
`prune.rs` (`write_pruned_model`, the layer count in the metadata), as repaired. Everything here is
whole numbers and names, so it is exact. Reading a name such as `model.layers.3.mlp.weight` into its
three parts (`layer_index`) and reading `20-24` or `5,10` (`parse_layer_spec`) are tested in Rust,
not proved; a layer number written with a leading zero does not occur in model files.
-/

namespace ProvableContracts.Models

/-- A tensor name: either it belongs to no layer, or it is `pre ++ number ++ post`. -/
inductive TName where
  | other (s : String)
  | layer (pre : String) (num : ℕ) (post : String)
deriving DecidableEq

/-- `layer - below`: the old number minus how many removed layers stand below it. -/
def newNumber (gone : Finset ℕ) (l : ℕ) : ℕ := l - (gone.filter (· < l)).card

/-- The loop of `prune_depth`: skip a tensor of a removed layer, renumber the others. -/
def dropLayers {β : Type*} (gone : Finset ℕ) (model : List (TName × β)) : List (TName × β) :=
  model.filterMap fun e =>
    match e.1 with
    | .other _ => some e
    | .layer p l q => if l ∈ gone then none else some (.layer p (newNumber gone l) q, e.2)

/-- The set `present` of `check_layers_present`. -/
def layersOf {β : Type*} (model : List (TName × β)) : Finset ℕ :=
  (model.filterMap fun e =>
    match e.1 with
    | .other _ => none
    | .layer _ l _ => some l).toFinset

/-- `prune_depth`: refuse an empty list, a layer that is not there, and a list that leaves no layer;
otherwise run the loop. -/
def pruneDepth {β : Type*} (gone : Finset ℕ) (model : List (TName × β)) :
    Option (List (TName × β)) :=
  if gone = ∅ ∨ ¬ gone ⊆ layersOf model ∨ layersOf model ⊆ gone then none
  else some (dropLayers gone model)

/-- The layers below `l` that stay. -/
def keptBelow (gone : Finset ℕ) (l : ℕ) : Finset ℕ := (Finset.range l).filter (· ∉ gone)

/-- The new number of a layer is its place among the layers that stay. -/
theorem newNumber_eq_place (gone : Finset ℕ) (l : ℕ) :
    newNumber gone l = (keptBelow gone l).card := by
  have h1 : gone.filter (· < l) = (Finset.range l).filter (· ∈ gone) := by
    ext x; simp [and_comm]
  have h2 := Finset.card_filter_add_card_filter_not (s := Finset.range l) (· ∈ gone)
  rw [Finset.card_range] at h2
  rw [newNumber, h1, keptBelow]; omega

private lemma kept_lt (gone : Finset ℕ) {a b : ℕ} (h : a < b) (ha : a ∉ gone) :
    (keptBelow gone a).card < (keptBelow gone b).card := by
  apply Finset.card_lt_card
  refine Finset.ssubset_iff_subset_ne.mpr ⟨fun x hx => ?_, fun he => ?_⟩
  · simp only [keptBelow, Finset.mem_filter, Finset.mem_range] at hx ⊢
    exact ⟨hx.1.trans h, hx.2⟩
  · have : a ∈ keptBelow gone b := by simp [keptBelow, h, ha]
    rw [← he] at this; simp [keptBelow] at this

/-- The layers that stay keep their order (and so no two get the same number). -/
theorem newNumber_order (gone : Finset ℕ) {a b : ℕ} (h : a < b) (ha : a ∉ gone) :
    newNumber gone a < newNumber gone b := by
  rw [newNumber_eq_place, newNumber_eq_place]; exact kept_lt gone h ha

/-- No gap: if the layers were `0 .. N-1`, the layers that stay are numbered `0 .. M-1`, where `M`
is how many stay. `gone` may name layers beyond `N`: that is the case of the shorter of two stacks
(encoder and decoder) in one file. -/
theorem newNumber_no_gap (gone : Finset ℕ) (N : ℕ) :
    (keptBelow gone N).image (newNumber gone) = Finset.range (keptBelow gone N).card := by
  apply Finset.eq_of_subset_of_card_le
  · intro m hm
    obtain ⟨l, hl, rfl⟩ := Finset.mem_image.mp hm
    simp only [keptBelow, Finset.mem_filter, Finset.mem_range] at hl
    rw [Finset.mem_range, newNumber_eq_place]
    exact kept_lt gone hl.1 hl.2
  · rw [Finset.card_range, Finset.card_image_of_injOn]
    intro a ha b hb hab
    simp only [keptBelow, Finset.coe_filter, Set.mem_setOf_eq] at ha hb
    rcases lt_trichotomy a b with h | h | h
    · exact absurd hab (newNumber_order gone h ha.2).ne
    · exact h
    · exact absurd hab (newNumber_order gone h hb.2).ne'

private lemma mem_drop {β : Type*} (gone : Finset ℕ) (model : List (TName × β)) (x : TName × β) :
    x ∈ dropLayers gone model ↔
      (∃ s v, (TName.other s, v) ∈ model ∧ x = (TName.other s, v)) ∨
      ∃ p l q v, l ∉ gone ∧ (TName.layer p l q, v) ∈ model ∧
        x = (TName.layer p (newNumber gone l) q, v) := by
  simp only [dropLayers, List.mem_filterMap]
  constructor
  · rintro ⟨⟨n | ⟨p, l, q⟩, v⟩, he, hx⟩
    · exact Or.inl ⟨n, v, he, (Option.some.inj hx).symm⟩
    · by_cases hl : l ∈ gone
      · simp [hl] at hx
      · simp only [hl, if_false] at hx
        exact Or.inr ⟨p, l, q, v, hl, he, (Option.some.inj hx).symm⟩
  · rintro (⟨s, v, he, rfl⟩ | ⟨p, l, q, v, hl, he, rfl⟩)
    · exact ⟨_, he, rfl⟩
    · exact ⟨_, he, by simp [hl]⟩

/-- Exactly the named layers go. A tensor outside the layers stays as it is; a tensor of a layer is
in the new file, with the same value, precisely when its layer was not named. -/
theorem prune_depth_exact {β : Type*} (gone : Finset ℕ) (model out : List (TName × β))
    (h : pruneDepth gone model = some out) :
    (∀ s v, (TName.other s, v) ∈ out ↔ (TName.other s, v) ∈ model) ∧
    ∀ p m q v, (TName.layer p m q, v) ∈ out ↔
      ∃ l, l ∉ gone ∧ (TName.layer p l q, v) ∈ model ∧ m = newNumber gone l := by
  unfold pruneDepth at h
  split_ifs at h
  obtain rfl := Option.some.inj h
  refine ⟨fun s v => ?_, fun p m q v => ?_⟩
  · rw [mem_drop]; constructor
    · rintro (⟨s', v', he, hx⟩ | ⟨p, l, q, v', -, -, hx⟩)
      · rw [hx]; exact he
      · simp at hx
    · exact fun he => Or.inl ⟨s, v, he, rfl⟩
  · rw [mem_drop]; constructor
    · rintro (⟨s', v', -, hx⟩ | ⟨p', l, q', v', hl, he, hx⟩)
      · simp at hx
      · simp only [Prod.mk.injEq, TName.layer.injEq] at hx
        obtain ⟨⟨rfl, rfl, rfl⟩, rfl⟩ := hx
        exact ⟨l, hl, he, rfl⟩
    · rintro ⟨l, hl, he, rfl⟩
      exact Or.inr ⟨p, l, q, v, hl, he, rfl⟩

/-- Distinct names stay distinct, so the `BTreeMap` of the result replaces nothing: each tensor that
stays is written once (`insertAll_once` in `PruneMerge`). -/
theorem prune_depth_names_distinct {β : Type*} (gone : Finset ℕ) (model : List (TName × β))
    (hn : (model.map Prod.fst).Nodup) : ((dropLayers gone model).map Prod.fst).Nodup := by
  rw [List.Nodup, List.pairwise_map] at hn ⊢
  rw [dropLayers, List.pairwise_filterMap]
  refine hn.imp fun {a b} hab x hx y hy hxy => hab ?_
  obtain ⟨n | ⟨p, l, q⟩, v⟩ := a <;> obtain ⟨n' | ⟨p', l', q'⟩, v'⟩ := b
  · obtain rfl := Option.some.inj hx; obtain rfl := Option.some.inj hy; exact hxy
  · by_cases hl' : l' ∈ gone
    · simp [hl'] at hy
    · simp only [hl', if_false, Option.some.injEq] at hx hy
      subst hx; subst hy; simp at hxy
  · by_cases hl : l ∈ gone
    · simp [hl] at hx
    · simp only [hl, if_false, Option.some.injEq] at hx hy
      subst hx; subst hy; simp at hxy
  · by_cases hl : l ∈ gone
    · simp [hl] at hx
    by_cases hl' : l' ∈ gone
    · simp [hl'] at hy
    simp only [hl, hl', if_false, Option.some.injEq] at hx hy
    subst hx; subst hy
    simp only [TName.layer.injEq] at hxy ⊢
    refine ⟨hxy.1, ?_, hxy.2.2⟩
    rcases lt_trichotomy l l' with h | h | h
    · exact absurd hxy.2.1 (newNumber_order gone h hl).ne
    · exact h
    · exact absurd hxy.2.1 (newNumber_order gone h hl').ne'

/-- What the user gets. A model with the layers `0 .. N-1` comes back with the layers
`0 .. N-r-1`, `r` being how many were named; at least one went and at least one is left. So the
layer count that `write_pruned_model` puts into the metadata (largest number plus one) is right. -/
theorem prune_depth_layers {β : Type*} (gone : Finset ℕ) (model out : List (TName × β)) (N : ℕ)
    (hN : layersOf model = Finset.range N) (h : pruneDepth gone model = some out) :
    layersOf out = Finset.range (N - gone.card) ∧ 0 < gone.card ∧ gone.card < N := by
  have ho := h
  unfold pruneDepth at h
  split_ifs at h with hc
  obtain rfl := Option.some.inj h
  simp only [not_or, not_not] at hc
  obtain ⟨hne, hsub, hleft⟩ := hc
  rw [hN] at hsub hleft
  have hcard : (keptBelow gone N).card = N - gone.card := by
    have : keptBelow gone N = Finset.range N \ gone := by
      ext x; simp [keptBelow]
    rw [this, Finset.card_sdiff_of_subset hsub, Finset.card_range]
  have hlt : gone.card < N := by
    have := Finset.card_lt_card (Finset.ssubset_iff_subset_ne.mpr
      ⟨hsub, fun he => hleft (he ▸ Finset.Subset.refl _)⟩)
    rwa [Finset.card_range] at this
  refine ⟨?_, Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr hne), hlt⟩
  rw [← hcard, ← newNumber_no_gap]
  have mem : ∀ (M : List (TName × β)) l,
      l ∈ layersOf M ↔ ∃ p q v, (TName.layer p l q, v) ∈ M := by
    intro M l
    simp only [layersOf, List.mem_toFinset, List.mem_filterMap]
    constructor
    · rintro ⟨⟨n | ⟨p, m, q⟩, v⟩, he, hx⟩
      · simp at hx
      · obtain rfl := Option.some.inj hx; exact ⟨p, q, v, he⟩
    · rintro ⟨p, q, v, he⟩; exact ⟨_, he, rfl⟩
  ext m
  rw [mem, Finset.mem_image]
  constructor
  · rintro ⟨p, q, v, he⟩
    obtain ⟨l, hl, hm, rfl⟩ := ((prune_depth_exact gone model _ ho).2 p m q v).mp he
    have : l ∈ Finset.range N := hN ▸ (mem model l).mpr ⟨p, q, v, hm⟩
    exact ⟨l, by simpa [keptBelow, hl] using this, rfl⟩
  · rintro ⟨l, hl, rfl⟩
    simp only [keptBelow, Finset.mem_filter] at hl
    obtain ⟨p, q, v, hm⟩ := (mem model l).mp (hN ▸ hl.1)
    exact ⟨p, q, v, ((prune_depth_exact gone model _ ho).2 p _ q v).mpr ⟨l, hl.2, hm, rfl⟩⟩

/-- Three layers and a norm; the values say which tensor it was. -/
private def three : List (TName × ℕ) :=
  [(.layer "layers." 0 ".w", 10), (.layer "layers." 1 ".w", 11), (.layer "layers." 2 ".w", 12),
    (.other "norm", 99)]

/-- Without layer 1: old layer 2 is the new layer 1. -/
example : pruneDepth {1} three = some
    [(.layer "layers." 0 ".w", 10), (.layer "layers." 1 ".w", 12), (.other "norm", 99)] := by
  decide +kernel
/-- Refused: a layer that is not there, an empty list (`2-1`), and all layers. -/
example : pruneDepth {2, 7} three = none ∧ pruneDepth ∅ three = none ∧
    pruneDepth {0, 1, 2} three = none := by decide +kernel

/-! ### The old code -/

/-- `prune_depth` before the repair: no check, no new numbers. -/
def oldPruneDepth {β : Type*} (gone : Finset ℕ) (model : List (TName × β)) : List (TName × β) :=
  model.filter fun e =>
    match e.1 with
    | .other _ => true
    | .layer _ l _ => l ∉ gone

/-- Layers that are not there: the old code removed nothing and reported success. -/
theorem old_prune_depth_absent {β : Type*} (gone : Finset ℕ) (model : List (TName × β))
    (h : Disjoint gone (layersOf model)) : oldPruneDepth gone model = model := by
  rw [oldPruneDepth, List.filter_eq_self]
  rintro ⟨n | ⟨p, l, q⟩, v⟩ he
  · rfl
  · have : l ∈ layersOf model := by
      simp only [layersOf, List.mem_toFinset, List.mem_filterMap]
      exact ⟨_, he, rfl⟩
    simpa using Finset.disjoint_right.mp h this

/-- And it left a gap: without layer 1 the file has the layers 0 and 2, not 0 and 1. -/
example : layersOf (oldPruneDepth {1} three) = {0, 2} := by decide +kernel

end ProvableContracts.Models
