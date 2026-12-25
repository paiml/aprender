/-!
# The borrowed raw F16/BF16 view is the map that `tie_raw_lm_head` cloned

Models `raw_f16_view(f16_raw, embed_name.is_some())` in `aprender::format::converter::write` as
`write_apr_file` calls it, against the old `tie_raw_lm_head(tensors_with_lm_head, f16_raw,
synthesized)`, whose flag was "the f32 map is `Cow::Owned`".

The two flags are different: with a missing or all-zero `lm_head` and no embedding, the old one is
true and the new one is false (`flags_differ`). The old function also searched its f32 map for an
embedding, and that search makes the results equal in every case.

`needs` is `needs_synthesis`, any Boolean here. `TiedEmbeddingF32.flags_of_needs` proves that the old
`Cow::Owned` flag is `needs` and that the new name is `embedName needs`.

A `BTreeMap` is the list of its entries in key order. `lt` is any order,
and `bor` is any function (`as_slice` on bytes and shape).

Not covered: that `collect` of a map's iterator keeps the entries (standard library), and the
payload check and the writer that read the view.
-/

namespace ProvableContracts.Refinement.TiedRawF16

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

/-- `BTreeMap::remove`: a map has at most one entry for a key. -/
def remove {V : Type _} (k : Key) (m : List (Key × V)) : List (Key × V) :=
  m.filter (fun e => !(e.1 == k))

variable {V R W : Type _}

/-! ### Old code -/

/-- The old f32 map: a clone with the embedding as `lm_head.weight` when `needs` is true. -/
def oldTensors (lt : Key → Key → Bool) (needs : Bool) (tensors : List (Key × V)) :
    List (Key × V) :=
  if !needs then tensors
  else match (tensors.map Prod.fst).find? isEmbed with
    | some name => match get tensors name with
      | some e => insert lt lmHead e tensors
      | none => tensors
    | none => tensors

/-- `tie_raw_lm_head`. -/
def tieRawLmHead (lt : Key → Key → Bool) (withLmHead : List (Key × V)) (raw : List (Key × R))
    (synthesized : Bool) : List (Key × R) :=
  if !synthesized || !((withLmHead.map Prod.fst).any isEmbed) then raw
  else match raw.find? (fun e => isEmbed e.1) with
    | some embed => insert lt lmHead embed.2 raw
    | none => remove lmHead raw

/-! ### New code -/

/-- The name in the result of `tied_embedding_source`. -/
def embedName (needs : Bool) (tensors : List (Key × V)) : Option Key :=
  if !needs then none else (tensors.map Prod.fst).find? isEmbed

/-- Borrow every payload. -/
def borrowAll (bor : R → W) (raw : List (Key × R)) : List (Key × W) :=
  raw.map (fun e => (e.1, bor e.2))

/-- `raw_f16_view`: borrow every payload, then search and change the view. -/
def rawF16View (lt : Key → Key → Bool) (bor : R → W) (raw : List (Key × R)) (tied : Bool) :
    List (Key × W) :=
  let view := borrowAll bor raw
  if !tied then view
  else match (view.find? (fun e => isEmbed e.1)).map Prod.snd with
    | some embed => insert lt lmHead embed view
    | none => remove lmHead view

/-! ### Proofs -/

/-- `lm_head.weight` is not an embedding name, so inserting it does not add an embedding. -/
theorem lmHead_not_embed : isEmbed lmHead = false := by decide

theorem any_insert (lt : Key → Key → Bool) (v : V) (m : List (Key × V)) :
    ((insert lt lmHead v m).map Prod.fst).any isEmbed = (m.map Prod.fst).any isEmbed := by
  induction m with
  | nil => simp [insert, lmHead_not_embed]
  | cons e rest ih =>
    by_cases h : e.1 = lmHead
    · simp [insert, h, lmHead_not_embed]
    · by_cases hl : lt lmHead e.1
      · simp [insert, h, hl, lmHead_not_embed]
      · simp only [insert, h, hl, if_false, List.map_cons, List.any_cons, ih, Bool.false_eq_true]

theorem any_eq_find (p : Key → Bool) (l : List Key) : l.any p = (l.find? p).isSome := by
  induction l with
  | nil => rfl
  | cons a rest ih => cases h : p a <;> simp [h, ih]

theorem borrow_insert (lt : Key → Key → Bool) (bor : R → W) (k : Key) (v : R)
    (m : List (Key × R)) :
    borrowAll bor (insert lt k v m) = insert lt k (bor v) (borrowAll bor m) := by
  induction m with
  | nil => rfl
  | cons e rest ih =>
    rw [borrowAll, borrowAll] at ih
    by_cases h : e.1 = k
    · simp [borrowAll, insert, h]
    · by_cases hl : lt k e.1 <;> simp [borrowAll, insert, h, hl, ih]

theorem borrow_remove (bor : R → W) (k : Key) (m : List (Key × R)) :
    borrowAll bor (remove k m) = remove k (borrowAll bor m) := by
  simp [borrowAll, remove, List.filter_map, Function.comp_def]

theorem find_borrow (bor : R → W) (m : List (Key × R)) :
    ((borrowAll bor m).find? (fun e => isEmbed e.1)).map Prod.snd =
      (m.find? (fun e => isEmbed e.1)).map (fun e => bor e.2) := by
  simp [borrowAll, List.find?_map, Function.comp_def]

-- Status: proved
/-- The new flag is the old flag together with the old search of the f32 map. -/
theorem flag_eq (lt : Key → Key → Bool) (needs : Bool) (tensors : List (Key × V)) :
    (embedName needs tensors).isSome =
      (needs && ((oldTensors lt needs tensors).map Prod.fst).any isEmbed) := by
  cases needs with
  | false => rfl
  | true =>
    have h : ((oldTensors lt true tensors).map Prod.fst).any isEmbed =
        (tensors.map Prod.fst).any isEmbed := by
      unfold oldTensors
      simp only [Bool.not_true, Bool.false_eq_true, if_false]
      split
      · split
        · exact any_insert lt _ _
        · rfl
      · rfl
    rw [h, any_eq_find]
    simp [embedName]

-- Status: proved
/-- The old flag is `needs`. The new flag differs from it exactly when `lm_head.weight` must be
synthesized and no tensor has an embedding name: the old flag is true then and the new one false. -/
theorem flags_differ (needs : Bool) (tensors : List (Key × V)) :
    (embedName needs tensors).isSome ≠ needs ↔
      needs = true ∧ (tensors.map Prod.fst).any isEmbed = false := by
  rw [any_eq_find]
  cases needs <;> simp [embedName]

-- Status: proved
/-- The view that `write_apr_file` reads holds the entries of the old raw map, in the same order,
borrowed, for every f32 map, every raw map and either decision. -/
theorem view_eq_old (lt : Key → Key → Bool) (bor : R → W) (needs : Bool)
    (tensors : List (Key × V)) (raw : List (Key × R)) :
    rawF16View lt bor raw (embedName needs tensors).isSome =
      borrowAll bor (tieRawLmHead lt (oldTensors lt needs tensors) raw needs) := by
  rw [flag_eq lt]
  unfold rawF16View tieRawLmHead
  dsimp only
  rw [find_borrow, ← Bool.not_and]
  cases needs && ((oldTensors lt needs tensors).map Prod.fst).any isEmbed with
  | false => simp
  | true => cases raw.find? (fun e => isEmbed e.1) <;> simp [borrow_insert, borrow_remove]

#check @flag_eq
#check @flags_differ
#check @view_eq_old

end ProvableContracts.Refinement.TiedRawF16
