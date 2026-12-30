/-!
# The borrowed GGUF tie resolution gives the map and the flag of the cloning one

Models `resolve_tied_embeddings` in `aprender::format::converter::write`. The old function cloned
the map, inserted a copy of the embedding, and looked for `lm_head.weight` in the result to set the flag. The
new one inserts a reference into a view and returns the flag of its branch.

The old function wrote the three name tests in its closure and the new one calls
`is_embed_tensor_name`. Both are `contains("embed_tokens.weight")`, `== "token_embd.weight"`,
`== "wte.weight"`, in that order: `embed_rule_eq` holds by definition and is no result of this file.

A `BTreeMap` is the list of its entries in key order. `lt` is any order, and `bor` is any function
(`&GgufRawTensor` from the tensor).

Not covered: that `collect` of a map's iterator keeps the entries (standard library), the message on
stderr, and `write_apr_file_raw`, which reads the view.
-/

namespace ProvableContracts.Refinement.TiedEmbeddingGguf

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

def outputWeight : Key := "output.weight".toList

variable {V W : Type _}

/-! ### Old code -/

/-- The closure that the old function gave to `find`. -/
def oldEmbedRule (k : Key) : Bool :=
  hasSubstr "embed_tokens.weight".toList k || k == "token_embd.weight".toList
    || k == "wte.weight".toList

/-- The old function: one pass over the keys for an output tensor, then clone and insert. -/
def oldResolve (lt : Key → Key → Bool) (tensors : List (Key × V)) : List (Key × V) × Bool :=
  if (tensors.map Prod.fst).any (fun k => k == lmHead || k == outputWeight) then (tensors, false)
  else
    let result := match (tensors.map Prod.fst).find? oldEmbedRule with
      | some name => match get tensors name with
        | some e => insert lt lmHead e tensors
        | none => tensors
      | none => tensors
    (result, (get result lmHead).isSome)

/-! ### New code -/

/-- `gguf_raw_view`. -/
def ggufRawView (bor : V → W) (tensors : List (Key × V)) : List (Key × W) :=
  tensors.map (fun e => (e.1, bor e.2))

/-- The new function: two lookups in the view, then `find` over the entries of the map. -/
def resolve (lt : Key → Key → Bool) (bor : V → W) (tensors : List (Key × V)) :
    List (Key × W) × Bool :=
  let view := ggufRawView bor tensors
  if (get view lmHead).isSome || (get view outputWeight).isSome then (view, false)
  else match tensors.find? (fun e => isEmbed e.1) with
    | none => (view, false)
    | some e => (insert lt lmHead (bor e.2) view, true)

/-! ### Proofs -/

/-- The two name rules are the same tests in the same order. True by definition, so it is not a
result: it only lets the proof below use one name for both. -/
theorem embed_rule_eq : oldEmbedRule = isEmbed := rfl

theorem get_insert_self (lt : Key → Key → Bool) (k : Key) (v : V) (m : List (Key × V)) :
    get (insert lt k v m) k = some v := by
  induction m with
  | nil => simp [insert, get]
  | cons e rest ih =>
    by_cases h : e.1 = k
    · simp [insert, h, get]
    · by_cases hl : lt k e.1 <;> simp [insert, h, hl, get, ih]

theorem get_view (bor : V → W) (m : List (Key × V)) (k : Key) :
    get (ggufRawView bor m) k = (get m k).map bor := by
  induction m with
  | nil => rfl
  | cons e rest ih =>
    rw [ggufRawView] at ih ⊢
    by_cases h : e.1 = k <;> simp [get, h, ih]

theorem view_insert (lt : Key → Key → Bool) (bor : V → W) (k : Key) (v : V)
    (m : List (Key × V)) :
    ggufRawView bor (insert lt k v m) = insert lt k (bor v) (ggufRawView bor m) := by
  induction m with
  | nil => rfl
  | cons e rest ih =>
    rw [ggufRawView, ggufRawView] at ih
    by_cases h : e.1 = k
    · simp [ggufRawView, insert, h]
    · by_cases hl : lt k e.1 <;> simp [ggufRawView, insert, h, hl, ih]

/-- One pass for either name finds what the two lookups find. -/
theorem any_eq_lookups (a b : Key) (m : List (Key × V)) :
    (m.map Prod.fst).any (fun k => k == a || k == b) = ((get m a).isSome || (get m b).isSome) := by
  induction m with
  | nil => rfl
  | cons e rest ih =>
    rw [List.map_cons, List.any_cons, ih]
    by_cases ha : e.1 = a <;> by_cases hb : e.1 = b <;> simp [get, ha, hb]

/-- The first matching key, looked up, has the value of the first matching entry. -/
theorem find_key_get (p : Key → Bool) (m : List (Key × V)) :
    ((m.map Prod.fst).find? p).bind (get m) = (m.find? (fun e => p e.1)).map Prod.snd := by
  induction m with
  | nil => rfl
  | cons e rest ih =>
    cases hp : p e.1 with
    | true => simp [hp, get]
    | false =>
      simp only [List.map_cons, List.find?_cons, hp]
      rw [← ih]
      cases hf : (rest.map Prod.fst).find? p with
      | none => rfl
      | some k =>
        have hk : p k = true := List.find?_some hf
        have hne : e.1 ≠ k := fun h => by rw [h, hk] at hp; cases hp
        simp [get, hne]

-- Status: proved
/-- The new view holds the entries of the old map, in the same order, borrowed, and the flag is the
same. With no output tensor and no embedding both return the tensors as they are and `false`. -/
theorem resolve_eq_old (lt : Key → Key → Bool) (bor : V → W) (tensors : List (Key × V)) :
    resolve lt bor tensors =
      (ggufRawView bor (oldResolve lt tensors).1, (oldResolve lt tensors).2) := by
  unfold resolve oldResolve
  rw [any_eq_lookups, embed_rule_eq]
  have hkey := find_key_get isEmbed tensors
  cases hl : get tensors lmHead with
  | some v => simp [get_view, hl]
  | none =>
    cases ho : get tensors outputWeight with
    | some v => simp [get_view, hl, ho]
    | none =>
      cases hf : (tensors.map Prod.fst).find? isEmbed with
      | none =>
        have hn : tensors.find? (fun e => isEmbed e.1) = none := by
          rw [hf] at hkey
          exact Option.map_eq_none_iff.mp hkey.symm
        simp [get_view, hl, ho, hn]
      | some name =>
        rw [hf, Option.bind_some] at hkey
        cases he : tensors.find? (fun e => isEmbed e.1) with
        | none =>
          have hmem : name ∈ tensors.map Prod.fst := List.mem_of_find?_eq_some hf
          obtain ⟨e, hem, hen⟩ := List.mem_map.mp hmem
          have hp : isEmbed name = true := List.find?_some hf
          exact absurd (by rw [hen]; exact hp) (List.find?_eq_none.mp he e hem)
        | some e =>
          rw [he, Option.map_some] at hkey
          simp [get_view, hl, ho, hkey, get_insert_self, view_insert]

-- Status: proved
/-- REF-24: the map and the flag, and that the flag is false when no tensor is an embedding. -/
theorem resolve_and_no_embedding (lt : Key → Key → Bool) (bor : V → W) (tensors : List (Key × V)) :
    resolve lt bor tensors = (ggufRawView bor (oldResolve lt tensors).1, (oldResolve lt tensors).2) ∧
    ((∀ e ∈ tensors, isEmbed e.1 = false) → (resolve lt bor tensors).2 = false) := by
  refine ⟨resolve_eq_old lt bor tensors, fun h => ?_⟩
  have hn : tensors.find? (fun e => isEmbed e.1) = none :=
    List.find?_eq_none.mpr fun e he => by simp [h e he]
  simp only [resolve, hn]
  split <;> rfl

#check @resolve_eq_old

end ProvableContracts.Refinement.TiedEmbeddingGguf
