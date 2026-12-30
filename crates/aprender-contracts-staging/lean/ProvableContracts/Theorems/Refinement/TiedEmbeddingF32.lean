/-!
# The borrowed tie resolution of `lm_head.weight` gives the map and the flag of the cloning one

Models `tied_embedding_source`, `lm_head_is_zero`, `f32_view` and `resolve_f32_tied_embeddings` in
`aprender::format::converter::write`, against the old `resolve_f32_tied_embeddings_with_raw` (which
cloned the map) and the old `match` on its `Cow` in `apr_convert`.

A `BTreeMap` is the list of its entries in key order; `find` over the keys takes the first match in
that order. `lt` is any order, `bor` is any function (`as_slice` on data and shape), and the
"99.9 % zeros" tests `zeroF` and `zeroRaw` are any functions: the change moved their text without
editing it, so this file proves where they are applied, not what they compute.

Not covered: that `collect` of a map's iterator keeps the entries (standard library), the messages
on stderr, and the code of `write_apr_file` after the maps are built.
-/

namespace ProvableContracts.Refinement.TiedEmbeddingF32

/-- A tensor name. -/
abbrev Key := List Char

/-- `BTreeMap::get` over the entries in key order. -/
def get {V : Type _} : List (Key × V) → Key → Option V
  | [], _ => none
  | (k', v) :: rest, k => if k' = k then some v else get rest k

/-- `BTreeMap::insert`: replace the value of `k`, or add `k` at its place in the order `lt`. -/
def insert {V : Type _} (lt : Key → Key → Bool) (k : Key) (v : V) :
    List (Key × V) → List (Key × V)
  | [] => [(k, v)]
  | (k', v') :: rest =>
    if k' = k then (k, v) :: rest
    else if lt k k' then (k, v) :: (k', v') :: rest
    else (k', v') :: insert lt k v rest

/-- `str::contains`. -/
def hasSubstr (needle : Key) : Key → Bool
  | [] => needle.isPrefixOf []
  | c :: rest => needle.isPrefixOf (c :: rest) || hasSubstr needle rest

def lmHead : Key := "lm_head.weight".toList

/-- `is_embed_tensor_name`. -/
def isEmbed (k : Key) : Bool :=
  hasSubstr "embed_tokens.weight".toList k || k == "token_embd.weight".toList
    || k == "wte.weight".toList

/-- A tensor: data and shape. A raw tensor: bytes, shape and `is_bf16`. -/
abbrev Entry (α : Type _) := List α × List Nat
abbrev RawEntry (β : Type _) := List β × List Nat × Bool

variable {α β : Type _} {W : Type _}

/-! ### Old code -/

/-- `needs_synthesis` of the old function. -/
def oldNeeds (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) (raw : List (Key × RawEntry β)) : Bool :=
  let rawLm := get raw lmHead
  let hasLm := rawLm.isSome || (get tensors lmHead).isSome
  let isZero := match rawLm with
    | some r => zeroRaw r.1
    | none => hasLm && ((get tensors lmHead).map (fun e => zeroF e.1)).getD false
  !hasLm || isZero

/-- `Cow`: `inl` is `Borrowed`, `inr` is `Owned`. -/
abbrev Cow (T : Type _) := T ⊕ T

def Cow.val {T : Type _} : Cow T → T
  | .inl t => t
  | .inr t => t

/-- The old function: clone, insert the embedding, then look for `lm_head.weight` in the result. -/
def oldResolve (lt : Key → Key → Bool) (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) (raw : List (Key × RawEntry β)) :
    Cow (List (Key × Entry α)) × Bool :=
  if !(oldNeeds zeroF zeroRaw tensors raw) then (.inl tensors, false)
  else
    let result := match (tensors.map Prod.fst).find? isEmbed with
      | some name => match get tensors name with
        | some e => insert lt lmHead (e.1, e.2) tensors
        | none => tensors
      | none => tensors
    (.inr result, (get result lmHead).isSome)

/-- The old `match` in `apr_convert`: take the map only if it is `Owned` and tied. -/
def oldConvert (lt : Key → Key → Bool) (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) : List (Key × Entry α) :=
  match oldResolve lt zeroF zeroRaw tensors [] with
  | (.inr synthesized, true) => synthesized
  | _ => tensors

/-! ### New code -/

/-- `lm_head_is_zero`. -/
def lmHeadIsZero (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) (raw : List (Key × RawEntry β)) : Bool :=
  match get raw lmHead with
  | some r => zeroRaw r.1
  | none => (get tensors lmHead).any (fun e => zeroF e.1)

/-- `tied_embedding_source`: the name of the embedding to use, and the flag. No map is built. -/
def tiedSource (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) (raw : List (Key × RawEntry β)) : Option Key × Bool :=
  let hasLm := (get raw lmHead).isSome || (get tensors lmHead).isSome
  if hasLm && !(lmHeadIsZero zeroF zeroRaw tensors raw) then (none, false)
  else
    let name := (tensors.map Prod.fst).find? isEmbed
    (name, name.isSome || (get tensors lmHead).isSome)

/-- Borrow every payload. -/
def borrowAll (bor : Entry α → W) (tensors : List (Key × Entry α)) : List (Key × W) :=
  tensors.map (fun e => (e.1, bor e.2))

/-- `f32_view`: borrow every payload, then look the embedding up in the view. -/
def f32View (lt : Key → Key → Bool) (bor : Entry α → W) (tensors : List (Key × Entry α))
    (name : Option Key) : List (Key × W) :=
  let view := borrowAll bor tensors
  match name.bind (get view) with
  | some e => insert lt lmHead e view
  | none => view

/-- `resolve_f32_tied_embeddings`: takes the map by value and has no raw map. -/
def resolveOwned (lt : Key → Key → Bool) (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) : List (Key × Entry α) × Bool :=
  let (name, tied) := tiedSource zeroF zeroRaw tensors []
  match name.bind (get tensors) with
  | some e => (insert lt lmHead e tensors, tied)
  | none => (tensors, tied)

/-! ### Proofs -/

theorem get_insert_self {V : Type _} (lt : Key → Key → Bool) (k : Key) (v : V)
    (m : List (Key × V)) : get (insert lt k v m) k = some v := by
  induction m with
  | nil => simp [insert, get]
  | cons e rest ih =>
    by_cases h : e.1 = k
    · simp [insert, h, get]
    · by_cases hl : lt k e.1 <;> simp [insert, h, hl, get, ih]

theorem get_borrow (bor : Entry α → W) (m : List (Key × Entry α)) (k : Key) :
    get (borrowAll bor m) k = (get m k).map bor := by
  induction m with
  | nil => rfl
  | cons e rest ih =>
    rw [borrowAll] at ih ⊢
    by_cases h : e.1 = k <;> simp [get, h, ih]

theorem borrow_insert (lt : Key → Key → Bool) (bor : Entry α → W) (k : Key) (v : Entry α)
    (m : List (Key × Entry α)) :
    borrowAll bor (insert lt k v m) = insert lt k (bor v) (borrowAll bor m) := by
  induction m with
  | nil => rfl
  | cons e rest ih =>
    rw [borrowAll, borrowAll] at ih
    by_cases h : e.1 = k
    · simp [borrowAll, insert, h]
    · by_cases hl : lt k e.1 <;> simp [borrowAll, insert, h, hl, ih]

/-- A key that `find` returns is in the map. -/
theorem get_of_find {V : Type _} (p : Key → Bool) (m : List (Key × V)) (k : Key)
    (h : (m.map Prod.fst).find? p = some k) : ∃ v, get m k = some v := by
  have hk : k ∈ m.map Prod.fst := List.mem_of_find?_eq_some h
  clear h
  induction m with
  | nil => simp at hk
  | cons e rest ih =>
    by_cases he : e.1 = k
    · exact ⟨e.2, by simp [get, he]⟩
    · have : k ∈ rest.map Prod.fst := by
        rcases List.mem_cons.mp hk with h | h
        · exact absurd h.symm he
        · exact h
      obtain ⟨v, hv⟩ := ih this
      exact ⟨v, by simp [get, he, hv]⟩

-- Status: proved
/-- Old and new code decide to synthesize for the same inputs. -/
theorem needs_eq (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) (raw : List (Key × RawEntry β)) :
    oldNeeds zeroF zeroRaw tensors raw =
      !(((get raw lmHead).isSome || (get tensors lmHead).isSome)
        && !(lmHeadIsZero zeroF zeroRaw tensors raw)) := by
  cases hr : get raw lmHead <;> cases ht : get tensors lmHead <;>
    simp [oldNeeds, lmHeadIsZero, hr, ht]

-- Status: proved
/-- The two values that the raw map is aligned with, in terms of the old decision: the old result is
`Cow::Owned` exactly when `needs_synthesis` is true, and the new name is the first embedding then and
`None` otherwise. `TiedRawF16` takes them in this form. -/
theorem flags_of_needs (lt : Key → Key → Bool) (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) (raw : List (Key × RawEntry β)) :
    (oldResolve lt zeroF zeroRaw tensors raw).1.isRight = oldNeeds zeroF zeroRaw tensors raw ∧
    (tiedSource zeroF zeroRaw tensors raw).1 =
      if !(oldNeeds zeroF zeroRaw tensors raw) then none
      else (tensors.map Prod.fst).find? isEmbed := by
  constructor
  · unfold oldResolve
    cases oldNeeds zeroF zeroRaw tensors raw <;> rfl
  · rw [needs_eq]
    unfold tiedSource
    dsimp only
    rw [Bool.not_not]
    split <;> rfl

-- Status: proved
/-- The view that `write_apr_file` writes holds the entries of the old map, in the same order,
borrowed, and the `tied_embeddings` flag is the same, for every f32 map and every raw map. -/
theorem view_eq_old (lt : Key → Key → Bool) (bor : Entry α → W) (zeroF : List α → Bool)
    (zeroRaw : List β → Bool) (tensors : List (Key × Entry α)) (raw : List (Key × RawEntry β)) :
    (f32View lt bor tensors (tiedSource zeroF zeroRaw tensors raw).1,
      (tiedSource zeroF zeroRaw tensors raw).2) =
    (borrowAll bor (oldResolve lt zeroF zeroRaw tensors raw).1.val,
      (oldResolve lt zeroF zeroRaw tensors raw).2) := by
  unfold oldResolve tiedSource
  dsimp only
  rw [needs_eq]
  cases hc : (((get raw lmHead).isSome || (get tensors lmHead).isSome)
        && !(lmHeadIsZero zeroF zeroRaw tensors raw)) with
  | true => simp [f32View, Cow.val]
  | false =>
    cases hf : (tensors.map Prod.fst).find? isEmbed with
    | none => simp [f32View, Cow.val]
    | some name =>
      obtain ⟨e, he⟩ := get_of_find _ _ _ hf
      simp [f32View, Cow.val, he, get_borrow, get_insert_self, borrow_insert]

-- Status: proved
/-- The by-value `resolve_f32_tied_embeddings` returns the old map and the old flag. -/
theorem owned_eq_old (lt : Key → Key → Bool) (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) :
    resolveOwned lt zeroF zeroRaw tensors =
      ((oldResolve lt zeroF zeroRaw tensors []).1.val,
        (oldResolve lt zeroF zeroRaw tensors []).2) := by
  unfold oldResolve resolveOwned tiedSource
  dsimp only
  rw [needs_eq]
  cases hc : (((get ([] : List (Key × RawEntry β)) lmHead).isSome || (get tensors lmHead).isSome)
        && !(lmHeadIsZero zeroF zeroRaw tensors [])) with
  | true => simp [Cow.val]
  | false =>
    cases hf : (tensors.map Prod.fst).find? isEmbed with
    | none => simp [Cow.val]
    | some name =>
      obtain ⟨e, he⟩ := get_of_find _ _ _ hf
      simp [Cow.val, he, get_insert_self]

-- Status: proved
/-- `apr_convert` goes on with the same map. The old code dropped an `Owned` map that was not tied;
such a map had no embedding to insert and was equal to the input. -/
theorem convert_eq_old (lt : Key → Key → Bool) (zeroF : List α → Bool) (zeroRaw : List β → Bool)
    (tensors : List (Key × Entry α)) :
    (resolveOwned lt zeroF zeroRaw tensors).1 = oldConvert lt zeroF zeroRaw tensors := by
  rw [owned_eq_old]
  unfold oldConvert oldResolve
  cases hn : oldNeeds zeroF zeroRaw tensors [] with
  | false => simp [Cow.val]
  | true =>
    cases hf : (tensors.map Prod.fst).find? isEmbed with
    | none => cases hg : get tensors lmHead <;> simp [Cow.val, hg]
    | some name =>
      obtain ⟨e, he⟩ := get_of_find _ _ _ hf
      simp [Cow.val, he, get_insert_self]

#check @needs_eq
#check @flags_of_needs
#check @view_eq_old
#check @owned_eq_old
-- Status: proved
/-- REF-22: the borrowed view, the by-value map, and the map that `apr_convert` goes on with. -/
theorem view_owned_and_convert (lt : Key → Key → Bool) (bor : Entry α → W) (zeroF : List α → Bool)
    (zeroRaw : List β → Bool) (tensors : List (Key × Entry α)) (raw : List (Key × RawEntry β)) :
    (f32View lt bor tensors (tiedSource zeroF zeroRaw tensors raw).1, (tiedSource zeroF zeroRaw tensors raw).2) =
      (borrowAll bor (oldResolve lt zeroF zeroRaw tensors raw).1.val, (oldResolve lt zeroF zeroRaw tensors raw).2) ∧
    resolveOwned lt zeroF zeroRaw tensors =
      ((oldResolve lt zeroF zeroRaw tensors []).1.val, (oldResolve lt zeroF zeroRaw tensors []).2) ∧
    (resolveOwned lt zeroF zeroRaw tensors).1 = oldConvert lt zeroF zeroRaw tensors :=
  ⟨view_eq_old lt bor zeroF zeroRaw tensors raw, owned_eq_old lt zeroF zeroRaw tensors,
   convert_eq_old lt zeroF zeroRaw tensors⟩

#check @convert_eq_old

end ProvableContracts.Refinement.TiedEmbeddingF32
