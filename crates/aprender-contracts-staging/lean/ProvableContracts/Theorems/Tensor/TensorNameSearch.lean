import Mathlib.Data.List.Basic
import Mathlib.Tactic.Cases

/-!
# The search for a tensor by its possible names

Contract: `tensor-names-v1`. Code: `resolve_global`, `resolve_layer`, `resolve_fused`, `has_global`,
`has_layer` and `has_fused` in `crates/aprender-serve/src/tensor_names.rs`, and
`normalize_architecture` in `crates/aprender-serve/src/tensor_names_fallback.rs`.

The tables of names are arguments, so the theorems hold for every table. A name is a list of
characters. `get name` is `none` where `get_tensor_auto` gives an error.
-/

namespace ProvableContracts.Tensor.TensorNameSearch

abbrev Name := List Char

variable {T : Type}

/-! ## The search -/

/-- One loop `for name in names`: the tensor, or the names tried so far. -/
def tryNames (get : Name → Option T) : List Name → List Name → T ⊕ List Name
  | [], tried => .inr tried
  | n :: ns, tried =>
    match get n with
    | some t => .inl t
    | none => tryNames get ns (tried ++ [n])

/-- `name.strip_prefix("model.")` -/
def stripModel (name : Name) : Option Name :=
  if "model.".toList.isPrefixOf name then some (name.drop 6) else none

/-- `resolve_global`: three loops. The error is the list of the names tried. -/
def resolve (get : Name → Option T) (own fallback : List Name) : T ⊕ List Name :=
  match tryNames get own [] with
  | .inl t => .inl t
  | .inr tried =>
    match tryNames get fallback tried with
    | .inl t => .inl t
    | .inr tried => tryNames get (own.filterMap stripModel) tried

/-- `resolve_layer`: as `resolve_global`; `fill` puts the layer number into a template. -/
def resolveLayer (fill : Name → Name) (get : Name → Option T) (own fallback : List Name) :
    T ⊕ List Name :=
  resolve get (own.map fill) (fallback.map fill)

/-- `resolve_fused`: two loops, `none` if there is no tensor. -/
def resolveFused (fill : Name → Name) (get : Name → Option T) (own fallback : List Name) :
    Option T :=
  match tryNames get (own.map fill) [] with
  | .inl t => some t
  | .inr _ => (tryNames get (fallback.map fill) []).getLeft?

/-- `has_global`, and `has_layer` with filled templates. -/
def isThere (has : Name → Bool) (own fallback : List Name) : Bool :=
  own.any has || fallback.any has || (own.filterMap stripModel).any has

/-- `t` is the tensor of the first name of `names` that the source has. -/
def IsFirst (get : Name → Option T) (names : List Name) (t : T) : Prop :=
  ∃ before n after, names = before ++ n :: after ∧ (∀ m ∈ before, get m = none) ∧ get n = some t

theorem tryNames_none (get : Name → Option T) (names tried : List Name)
    (h : ∀ n ∈ names, get n = none) : tryNames get names tried = .inr (tried ++ names) := by
  induction names generalizing tried with
  | nil => simp [tryNames]
  | cons n ns ih =>
    rw [tryNames, h n (by simp)]
    simpa using ih (tried ++ [n]) fun m hm => h m (by simp [hm])

theorem tryNames_first {get : Name → Option T} {names : List Name} {t : T}
    (h : IsFirst get names t) (tried : List Name) : tryNames get names tried = .inl t := by
  obtain ⟨before, n, after, rfl, hb, hn⟩ := h
  induction before generalizing tried with
  | nil => simp [tryNames, hn]
  | cons b bs ih =>
    rw [List.cons_append, tryNames, hb b (by simp)]
    exact ih (tried ++ [b]) fun m hm => hb m (by simp [hm])

/-- Either no name is there, or one is the first. -/
theorem none_or_first (get : Name → Option T) (names : List Name) :
    (∀ n ∈ names, get n = none) ∨ ∃ t, IsFirst get names t := by
  induction names with
  | nil => exact Or.inl (by simp)
  | cons n ns ih =>
    cases hn : get n with
    | some t => exact Or.inr ⟨t, [], n, ns, rfl, by simp, hn⟩
    | none =>
      rcases ih with h | ⟨t, before, m, after, rfl, hb, hm⟩
      · exact Or.inl (by simpa [hn] using h)
      · exact Or.inr ⟨t, n :: before, m, after, rfl, by simpa [hn] using hb, hm⟩

-- Status: proved
/-- **The names of the architecture come first.** If the source has one of them, the result is the
tensor of the first that it has, whatever it has under any other name. -/
theorem architecture_names_come_first (get : Name → Option T) (fill : Name → Name)
    (own fallback : List Name) (t : T) :
    (IsFirst get own t → resolve get own fallback = .inl t) ∧
    (IsFirst get (own.map fill) t → resolveLayer fill get own fallback = .inl t ∧
      resolveFused fill get own fallback = some t) := by
  refine ⟨fun h => ?_, fun h => ⟨?_, ?_⟩⟩
  · rw [resolve, tryNames_first h]
  · rw [resolveLayer, resolve, tryNames_first h]
  · rw [resolveFused, tryNames_first h]

/-- What `resolve` gives in each of the four cases. -/
theorem resolve_cases (get : Name → Option T) (own fallback : List Name) :
    (∀ t, IsFirst get own t → resolve get own fallback = .inl t) ∧
    ((∀ n ∈ own, get n = none) →
      (∀ t, IsFirst get fallback t → resolve get own fallback = .inl t) ∧
      ((∀ n ∈ fallback, get n = none) →
        (∀ t, IsFirst get (own.filterMap stripModel) t → resolve get own fallback = .inl t) ∧
        ((∀ n ∈ own.filterMap stripModel, get n = none) →
          resolve get own fallback = .inr (own ++ fallback ++ own.filterMap stripModel)))) := by
  refine ⟨fun t h => (architecture_names_come_first get id own fallback t).1 h, fun h1 => ⟨?_, ?_⟩⟩
  · intro t h
    rw [resolve, tryNames_none get own [] h1]
    simp only [tryNames_first h]
  · intro h2
    refine ⟨fun t h => ?_, fun h3 => ?_⟩
    · rw [resolve, tryNames_none get own [] h1]
      simp only [tryNames_none get fallback _ h2, tryNames_first h]
    · rw [resolve, tryNames_none get own [] h1]
      simp only [tryNames_none get fallback _ h2, tryNames_none get _ _ h3, List.nil_append]

-- Status: proved
/-- **The bare names come last.** With no name of the architecture there, the first fallback that is
there wins; with no fallback either, the first bare name; and if there is none at all, the error
lists every name in the order of the search. A bare name is a name of the architecture without the
prefix `model.`. If `has` is true for the tensors that can be read, `has_global` is true exactly if
`resolve_global` finds a tensor. `resolve_layer` and `has_layer` are the same for filled templates. -/
theorem bare_names_come_last (get : Name → Option T) (own fallback : List Name) :
    ((∀ n ∈ own, get n = none) →
      (∀ t, IsFirst get fallback t → resolve get own fallback = .inl t) ∧
      ((∀ n ∈ fallback, get n = none) →
        (∀ t, IsFirst get (own.filterMap stripModel) t → resolve get own fallback = .inl t) ∧
        ((∀ n ∈ own.filterMap stripModel, get n = none) →
          resolve get own fallback = .inr (own ++ fallback ++ own.filterMap stripModel)))) ∧
    (∀ b, b ∈ own.filterMap stripModel ↔ "model.".toList ++ b ∈ own) ∧
    (∀ has : Name → Bool, (∀ n, has n = (get n).isSome) →
      (isThere has own fallback = true ↔ ∃ t, resolve get own fallback = .inl t)) ∧
    ∀ fill, resolveLayer fill get own fallback = resolve get (own.map fill) (fallback.map fill) := by
  obtain ⟨c1, c2⟩ := resolve_cases get own fallback
  refine ⟨c2, fun b => ?_, fun has hh => ?_, fun _ => rfl⟩
  · simp only [List.mem_filterMap, stripModel]
    constructor
    · rintro ⟨a, ha, h⟩
      split_ifs at h with hp
      obtain ⟨r, rfl⟩ := List.isPrefixOf_iff_prefix.mp hp
      obtain rfl : r = b := by simpa using h
      exact ha
    · intro h
      exact ⟨_, h, by simp⟩
  · have any_iff : ∀ l : List Name, l.any has = true ↔ ¬ ∀ n ∈ l, get n = none := by
      intro l
      simp [List.any_eq_true, hh, Option.isSome_iff_ne_none]
    have first : ∀ l : List Name, (¬ ∀ n ∈ l, get n = none) → ∃ t, IsFirst get l t :=
      fun l h => (none_or_first get l).resolve_left h
    simp only [isThere, Bool.or_eq_true, any_iff]
    constructor
    · intro h
      by_cases h1 : ∀ n ∈ own, get n = none
      · by_cases h2 : ∀ n ∈ fallback, get n = none
        · obtain ⟨t, ht⟩ := first _ (h.resolve_left fun h => h.elim (· h1) (· h2))
          exact ⟨t, ((c2 h1).2 h2).1 t ht⟩
        · obtain ⟨t, ht⟩ := first _ h2
          exact ⟨t, (c2 h1).1 t ht⟩
      · obtain ⟨t, ht⟩ := first _ h1
        exact ⟨t, c1 t ht⟩
    · rintro ⟨t, ht⟩
      by_contra h
      simp only [not_or, not_not] at h
      rw [((c2 h.1.1).2 h.1.2).2 h.2] at ht
      cases ht

/-! ## The architecture -/

/-- `normalize_architecture`: the arms of the `match` in order, then `_ => "llama"`. -/
def normalize (map : List (String × String)) (raw : String) : String :=
  match map with
  | [] => "llama"
  | (key, arch) :: rest => if raw = key then arch else normalize rest raw

theorem normalize_of_not_key {map : List (String × String)} {raw : String}
    (h : raw ∉ map.map Prod.fst) : normalize map raw = "llama" := by
  induction map with
  | nil => rfl
  | cons e rest ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at h
    rw [normalize, if_neg h.1, ih h.2]

-- Status: proved
/-- **An unknown architecture is `llama`**, and a key gives its own entry. No two arms have the same
key, which the test compares with the source. -/
theorem unknown_architecture_is_llama (map : List (String × String))
    (distinct : (map.map Prod.fst).Nodup) (raw : String) :
    (∀ arch, (raw, arch) ∈ map → normalize map raw = arch) ∧
    (raw ∉ map.map Prod.fst → normalize map raw = "llama") := by
  refine ⟨?_, normalize_of_not_key⟩
  induction map with
  | nil => simp
  | cons e rest ih =>
    intro arch h
    simp only [List.map_cons, List.nodup_cons] at distinct
    rcases List.mem_cons.mp h with rfl | h
    · rw [normalize, if_pos rfl]
    · have : raw ≠ e.1 := fun he => distinct.1 (he ▸ List.mem_map_of_mem (f := Prod.fst) h)
      rw [normalize, if_neg this, ih distinct.2 arch h]

-- Status: proved
/-- **The spelling must match.** Only the exact key gives its entry: a string that is no key gives
`llama`, also if it is a key after a change `fold` of upper and lower case. So for the entry
`Qwen2ForCausalLM`, whose architecture is not `llama`, the lower-case spelling gives another
result, unless it is a key itself. -/
theorem spelling_must_match_exactly (map : List (String × String))
    (distinct : (map.map Prod.fst).Nodup) :
    (∀ (fold : String → String) (raw key arch : String), (key, arch) ∈ map → fold raw = fold key →
      raw ∉ map.map Prod.fst → normalize map key = arch ∧ normalize map raw = "llama") ∧
    (("Qwen2ForCausalLM", "qwen2") ∈ map → "qwen2forcausallm" ∉ map.map Prod.fst →
      normalize map "Qwen2ForCausalLM" ≠ normalize map "qwen2forcausallm") := by
  refine ⟨fun _ raw key arch hk _ hr =>
    ⟨(unknown_architecture_is_llama map distinct key).1 arch hk, normalize_of_not_key hr⟩, ?_⟩
  intro hk hr
  rw [(unknown_architecture_is_llama map distinct _).1 _ hk, normalize_of_not_key hr]
  decide

end ProvableContracts.Tensor.TensorNameSearch
