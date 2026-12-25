/-!
# `longest_prefix_match` reads 32 characters and gives the answer of the full scan

Models `realizar::tokenizer::longest_prefix_match` (`crates/aprender-serve/src/tokenizer.rs`),
used by `BPETokenizer::encode` and by `greedy_longest_match` in `gguf/token.rs`, against the block
both of them held before: collect the byte offset of every character, then try the prefixes of 1
to 32 characters and keep the last one the vocabulary knows.

A text is its list of characters and `size c` is `c.len_utf8()`. Byte offsets are the running sums
that `char_indices` gives, and `&text[..end]` is cut by bytes. `lookup` is any function of the
prefix, so the result holds for any vocabulary.

`new_eq_old` is the equality. `reads_32_chars` says why the scan may stop: the answer is the one
for the first 32 characters alone. NOT covered: what the callers do with the answer, which did not
change, and running time.
-/

namespace ProvableContracts.Refinement.LongestPrefix

variable {χ ι : Type _}

/-- The byte length of a text. -/
def byteLen (size : χ → Nat) (text : List χ) : Nat := (text.map size).sum

/-- `text.char_indices().map(|(i, _)| i)`, with the first character at byte `start`. -/
def charStarts (size : χ → Nat) (start : Nat) : List χ → List Nat
  | [] => []
  | c :: rest => start :: charStarts size (start + size c) rest

/-- `&text[..end]`: the characters that end at or before byte `end`. Rust panics when `end` is inside
a character; `bytePrefix_offset` shows that this does not happen here. -/
def bytePrefix (size : χ → Nat) : List χ → Nat → List χ
  | [], _ => []
  | c :: rest, stop => if size c ≤ stop then c :: bytePrefix size rest (stop - size c) else []

/-- The old block. All offsets are collected, then `for count in 1..=(offsets.len() - 1).min(32)`
looks up the prefix that ends at `offsets[count]`. `best_len` and `best_id` are two variables. -/
def oldMatch (size : χ → Nat) (lookup : List χ → Option ι) (text : List χ) : Nat × Option ι :=
  let offsets := charStarts size 0 text ++ [byteLen size text]
  (List.range' 1 (min (offsets.length - 1) 32)).foldl (fun best count =>
    let stop := offsets.getD count 0
    match lookup (bytePrefix size text stop) with
    | some id => (stop, some id)
    | none => best) (0, none)

/-- `longest_prefix_match`: walk the offsets lazily, `skip(1)`, `take(32)`. -/
def newMatch (size : χ → Nat) (lookup : List χ → Option ι) (text : List χ) : Option (Nat × ι) :=
  (((charStarts size 0 text ++ [byteLen size text]).drop 1).take 32).foldl (fun best stop =>
    match lookup (bytePrefix size text stop) with
    | some id => some (stop, id)
    | none => best) none

-- Status: proved
/-- One start per character. -/
theorem charStarts_length (size : χ → Nat) (text : List χ) (start : Nat) :
    (charStarts size start text).length = text.length := by
  induction text generalizing start with
  | nil => rfl
  | cons c rest ih => simp [charStarts, ih]

-- Status: proved
/-- Offset `k` is the byte length of the first `k` characters. -/
theorem offsets_eq (size : χ → Nat) (text : List χ) (start : Nat) :
    charStarts size start text ++ [start + byteLen size text] =
      (List.range (text.length + 1)).map fun k => start + byteLen size (text.take k) := by
  induction text generalizing start with
  | nil => simp [charStarts, byteLen]
  | cons c rest ih =>
    have h := ih (start + size c)
    rw [List.length_cons, List.range_succ_eq_map, List.map_cons, List.map_map]
    simp only [charStarts, List.cons_append]
    have hs : start + byteLen size (c :: rest) = start + size c + byteLen size rest := by
      simp [byteLen, Nat.add_assoc]
    rw [hs, h]
    simp [byteLen, Function.comp_def, Nat.add_assoc]

-- Status: proved
/-- Cutting at the byte offset of character `k` gives the first `k` characters. Every character
takes at least one byte, so no other cut has that length. -/
theorem bytePrefix_offset (size : χ → Nat) (hsize : ∀ c, 0 < size c) (text : List χ) (k : Nat) :
    bytePrefix size text (byteLen size (text.take k)) = text.take k := by
  induction text generalizing k with
  | nil => simp [bytePrefix]
  | cons c rest ih =>
    cases k with
    | zero =>
      have := hsize c
      simp only [List.take_zero, byteLen, List.map_nil, List.sum_nil, bytePrefix]
      rw [if_neg (by omega)]
    | succ k =>
      have hb : byteLen size ((c :: rest).take (k + 1)) = size c + byteLen size (rest.take k) := by
        simp [byteLen]
      rw [hb, bytePrefix, if_pos (by omega), Nat.add_sub_cancel_left, ih, List.take_succ_cons]

-- Status: proved
/-- The offsets that the new code visits: those of the prefixes of `1 .. min len 32` characters. -/
theorem visited_eq (size : χ → Nat) (text : List χ) :
    ((charStarts size 0 text ++ [byteLen size text]).drop 1).take 32 =
      (List.range' 1 (min text.length 32)).map fun k => byteLen size (text.take k) := by
  have h := offsets_eq size text 0
  simp only [Nat.zero_add] at h
  rw [h]
  apply List.ext_getElem
  · simp [Nat.min_comm]
  · intro i h₁ h₂
    simp [Nat.add_comm]

-- Status: proved
/-- The new function returns what the two old variables held: `best_id`, with `best_len`. -/
theorem new_eq_old (size : χ → Nat) (lookup : List χ → Option ι) (text : List χ) :
    newMatch size lookup text =
      (oldMatch size lookup text).2.map fun id => ((oldMatch size lookup text).1, id) := by
  have hoff := offsets_eq size text 0
  simp only [Nat.zero_add] at hoff
  have hlen : (charStarts size 0 text ++ [byteLen size text]).length - 1 = text.length := by
    simp [charStarts_length]
  have hget : ∀ k ∈ List.range' 1 (min text.length 32),
      (charStarts size 0 text ++ [byteLen size text]).getD k 0 = byteLen size (text.take k) := by
    intro k hk
    have : k < text.length + 1 := by
      have := List.mem_range'_1.1 hk
      omega
    rw [hoff]
    simp [this]
  have key : ∀ (l : List Nat) (n : Nat) (o : Option ι),
      (∀ k ∈ l, (charStarts size 0 text ++ [byteLen size text]).getD k 0 =
        byteLen size (text.take k)) →
      l.foldl (fun best k =>
        match lookup (bytePrefix size text (byteLen size (text.take k))) with
        | some id => some (byteLen size (text.take k), id)
        | none => best) (o.map fun id => (n, id)) =
      let old := l.foldl (fun best k =>
        match lookup (bytePrefix size text
          ((charStarts size 0 text ++ [byteLen size text]).getD k 0)) with
        | some id => ((charStarts size 0 text ++ [byteLen size text]).getD k 0, some id)
        | none => best) (n, o)
      old.2.map fun id => (old.1, id) := by
    intro l
    induction l with
    | nil => intro n o _; rfl
    | cons k rest ih =>
      intro n o h
      have hrest := fun n o => ih n o fun k hk => h k (List.mem_cons_of_mem _ hk)
      simp only [List.foldl_cons, h k (List.mem_cons_self ..)]
      cases lookup (bytePrefix size text (byteLen size (text.take k))) with
      | none => exact hrest n o
      | some id => exact hrest _ (some id)
  rw [newMatch, visited_eq, List.foldl_map, oldMatch]
  simp only [hlen]
  exact key _ 0 none hget

-- Status: proved
/-- The answer is the one for the first 32 characters alone: later text is not needed. -/
theorem reads_32_chars (size : χ → Nat) (hsize : ∀ c, 0 < size c) (lookup : List χ → Option ι)
    (text : List χ) : newMatch size lookup text = newMatch size lookup (text.take 32) := by
  have hmin : min (text.take 32).length 32 = min text.length 32 := by
    rw [List.length_take]; omega
  have key : ∀ (l : List Nat) (best : Option (Nat × ι)), (∀ k ∈ l, k ≤ 32) →
      l.foldl (fun best k =>
        match lookup (bytePrefix size text (byteLen size (text.take k))) with
        | some id => some (byteLen size (text.take k), id)
        | none => best) best =
      l.foldl (fun best k =>
        match lookup (bytePrefix size (text.take 32) (byteLen size ((text.take 32).take k))) with
        | some id => some (byteLen size ((text.take 32).take k), id)
        | none => best) best := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons k rest ih =>
      intro best h
      have hk : k ≤ 32 := h k (List.mem_cons_self ..)
      have ht : (text.take 32).take k = text.take k := by
        rw [List.take_take, Nat.min_eq_left hk]
      simp only [List.foldl_cons, bytePrefix_offset size hsize, ht]
      have := fun b => ih b fun k hk => h k (List.mem_cons_of_mem _ hk)
      simp only [bytePrefix_offset size hsize] at this
      exact this _
  rw [newMatch, newMatch, visited_eq, visited_eq, List.foldl_map, List.foldl_map, hmin]
  apply key
  intro k hk
  have := List.mem_range'_1.1 hk
  omega

#check @new_eq_old
#check @reads_32_chars

end ProvableContracts.Refinement.LongestPrefix
