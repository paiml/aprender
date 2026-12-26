/-!
# `Model::last_logits` is the last row of `Model::forward`

Models `realizar::layers::Model::last_logits` (`crates/aprender-serve/src/layers/model_model.rs`)
against the lines of `generate` it replaced: project every position, then slice out the last row.

`project` stands for what `Linear::forward` does to one input row. `LinearForward.lean` shows the
loop: it cuts the data into rows and appends one independent result per row. Any `project` with
`vocab` results is allowed, so nothing is assumed about the arithmetic.

The two versions are NOT equal in every case. Debug builds check in `lm_head` that all values are
finite. The old code checked every position, the new code checks the last one only.
`debug_differs` gives the exact condition. In release builds (`check = false`) they are equal.

NOT covered: the shape checks of `Linear::forward`, which see the same last dimension in both
versions, and the sampling that follows, which did not change.
-/

namespace ProvableContracts.Refinement.LastLogits

variable {α ε : Type _}

/-- What stops a step: an `Err` of `forward_hidden`, or the debug assertion in `lm_head`. -/
inductive Stop (ε : Type _) where
  | err (e : ε)
  | notFinite
deriving DecidableEq

/-- `&l[a..a + n]`. -/
def slice (l : List α) (a n : Nat) : List α := (l.drop a).take n

/-- `Linear::forward`: one result row for each `hd` values, then the debug-only finite check. -/
def lmHead (check : Bool) (finite : α → Bool) (hd : Nat) (project : List α → List α)
    (data : List α) : Except (Stop ε) (List α) :=
  let output := (List.range (data.length / hd)).foldl
    (fun out r => out ++ project (slice data (r * hd) hd)) []
  if check && !output.all finite then .error .notFinite else .ok output

/-- The old lines of `generate`: `forward` over all positions, then
`logits.data()[(seq_len - 1) * vocab_size..][..vocab_size]`. -/
def oldLast (check : Bool) (finite : α → Bool) (hd vocab seq : Nat) (project : List α → List α)
    (hidden : Except (Stop ε) (List α)) : Except (Stop ε) (List α) := do
  let h ← hidden
  let logits ← lmHead check finite hd project h
  return slice logits ((seq - 1) * vocab) vocab

/-- The new `last_logits`: `lm_head` over `hidden.data()[hidden.size() - hidden_dim..]`. -/
def newLast (check : Bool) (finite : α → Bool) (hd : Nat) (project : List α → List α)
    (hidden : Except (Stop ε) (List α)) : Except (Stop ε) (List α) := do
  let h ← hidden
  lmHead check finite hd project (h.drop (h.length - hd))

/-- All positions before the last one, projected. -/
def earlierRows (hd seq : Nat) (project : List α → List α) (h : List α) : List α :=
  (List.range (seq - 1)).foldl (fun out r => out ++ project (slice h (r * hd) hd)) []

/-- The last position, projected. -/
def lastRow (hd seq : Nat) (project : List α → List α) (h : List α) : List α :=
  project (slice h ((seq - 1) * hd) hd)

-- Status: proved
/-- `n` appended rows of `vocab` values hold `n * vocab` values. -/
theorem rows_length (hd vocab n : Nat) (project : List α → List α)
    (hp : ∀ row, (project row).length = vocab) (h : List α) :
    ((List.range n).foldl (fun out r => out ++ project (slice h (r * hd) hd)) []).length =
      n * vocab := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, List.length_append,
      ih, hp, Nat.succ_mul]

-- Status: proved
/-- The old code after the hidden state is known: every row is checked, the last is returned. -/
theorem old_eq (check : Bool) (finite : α → Bool) (hd vocab seq : Nat)
    (project : List α → List α) (hp : ∀ row, (project row).length = vocab) (h : List α)
    (hhd : 0 < hd) (hseq : 0 < seq) (hlen : h.length = seq * hd) :
    (oldLast check finite hd vocab seq project (.ok h) : Except (Stop ε) (List α)) =
      if check && !(earlierRows hd seq project h ++ lastRow hd seq project h).all finite then
        .error .notFinite else .ok (lastRow hd seq project h) := by
  obtain ⟨n, rfl⟩ : ∃ n, seq = n + 1 := ⟨seq - 1, by omega⟩
  have hdiv : h.length / hd = n + 1 := by rw [hlen]; exact Nat.mul_div_cancel _ hhd
  have hcut : slice (earlierRows hd (n + 1) project h ++ lastRow hd (n + 1) project h)
      (n * vocab) vocab = lastRow hd (n + 1) project h := by
    have h₁ : (earlierRows hd (n + 1) project h).length = n * vocab :=
      rows_length hd vocab n project hp h
    have h₂ : (lastRow hd (n + 1) project h).length = vocab := hp _
    rw [slice, ← h₁, List.drop_left]
    exact List.take_of_length_le (by omega)
  have hrows : (List.range (n + 1)).foldl
      (fun out r => out ++ project (slice h (r * hd) hd)) [] =
      earlierRows hd (n + 1) project h ++ lastRow hd (n + 1) project h := by
    rw [List.range_succ, List.foldl_append]; rfl
  simp only [oldLast, lmHead, bind, Except.bind, pure, Except.pure, hdiv, hrows,
    Nat.add_sub_cancel]
  generalize (check && !(earlierRows hd (n + 1) project h ++ lastRow hd (n + 1) project h).all
    finite) = stop
  cases stop <;> simp [hcut]

-- Status: proved
/-- The new code after the hidden state is known: one row is projected, checked and returned. -/
theorem new_eq (check : Bool) (finite : α → Bool) (hd seq : Nat) (project : List α → List α)
    (h : List α) (hhd : 0 < hd) (hseq : 0 < seq) (hlen : h.length = seq * hd) :
    (newLast check finite hd project (.ok h) : Except (Stop ε) (List α)) =
      if check && !(lastRow hd seq project h).all finite then
        .error .notFinite else .ok (lastRow hd seq project h) := by
  obtain ⟨n, rfl⟩ : ∃ n, seq = n + 1 := ⟨seq - 1, by omega⟩
  have hstart : h.length - hd = n * hd := by rw [hlen, Nat.succ_mul]; omega
  have hlast : (h.drop (n * hd)).length = hd := by
    rw [List.length_drop, hlen, Nat.succ_mul]; omega
  have hone : (h.drop (n * hd)).length / hd = 1 := by rw [hlast]; exact Nat.div_self hhd
  have hs : slice (h.drop (n * hd)) (0 * hd) hd = slice h (n * hd) hd := by simp [slice]
  simp only [newLast, lmHead, bind, Except.bind, hstart, hone, List.range_one, List.foldl_cons,
    List.foldl_nil, List.nil_append, hs, lastRow, Nat.add_sub_cancel]

-- Status: proved
/-- Release builds: the same result in every case, including an `Err` of `forward_hidden`. -/
theorem release_new_eq_old (finite : α → Bool) (hd vocab seq : Nat) (project : List α → List α)
    (hp : ∀ row, (project row).length = vocab) (hidden : Except (Stop ε) (List α))
    (hhd : 0 < hd) (hseq : 0 < seq) (hlen : ∀ h, hidden = .ok h → h.length = seq * hd) :
    newLast false finite hd project hidden = oldLast false finite hd vocab seq project hidden := by
  cases hidden with
  | error e => rfl
  | ok h => rw [new_eq false finite hd seq project h hhd hseq (hlen h rfl),
      old_eq false finite hd vocab seq project hp h hhd hseq (hlen h rfl)]; simp

-- Status: proved
/-- Any build: when the old code returned logits, the new code returns the same ones. -/
theorem new_eq_old_of_ok (check : Bool) (finite : α → Bool) (hd vocab seq : Nat)
    (project : List α → List α) (hp : ∀ row, (project row).length = vocab)
    (hidden : Except (Stop ε) (List α)) (hhd : 0 < hd) (hseq : 0 < seq)
    (hlen : ∀ h, hidden = .ok h → h.length = seq * hd) (logits : List α)
    (hok : oldLast check finite hd vocab seq project hidden = .ok logits) :
    newLast check finite hd project hidden = .ok logits := by
  cases hidden with
  | error e => simp [oldLast, bind, Except.bind] at hok
  | ok h =>
    rw [old_eq check finite hd vocab seq project hp h hhd hseq (hlen h rfl)] at hok
    rw [new_eq check finite hd seq project h hhd hseq (hlen h rfl)]
    rw [List.all_append] at hok
    revert hok
    cases check <;> cases (lastRow hd seq project h).all finite <;>
      cases (earlierRows hd seq project h).all finite <;> simp

-- Status: proved
/-- Debug builds: the two differ exactly when the last row is finite and an earlier one is not.
Then the old code panicked and the new code returns the last row. -/
theorem debug_differs (finite : α → Bool) (hd vocab seq : Nat) (project : List α → List α)
    (hp : ∀ row, (project row).length = vocab) (h : List α)
    (hhd : 0 < hd) (hseq : 0 < seq) (hlen : h.length = seq * hd) :
    ((newLast true finite hd project (.ok h) : Except (Stop ε) (List α)) ≠
        oldLast true finite hd vocab seq project (.ok h)) ↔
      ((lastRow hd seq project h).all finite = true ∧
        (earlierRows hd seq project h).all finite = false) := by
  rw [new_eq true finite hd seq project h hhd hseq hlen,
    old_eq true finite hd vocab seq project hp h hhd hseq hlen, List.all_append]
  cases (lastRow hd seq project h).all finite <;>
    cases (earlierRows hd seq project h).all finite <;> simp

#check @release_new_eq_old
#check @new_eq_old_of_ok
-- Status: proved
/-- REF-10: a row that the old code returned is returned by the new code in every build, and a release build
returns the same in every case. -/
theorem ok_and_release (finite : α → Bool) (hd vocab seq : Nat) (project : List α → List α)
    (hp : ∀ row, (project row).length = vocab) (hidden : Except (Stop ε) (List α))
    (hhd : 0 < hd) (hseq : 0 < seq) (hlen : ∀ h, hidden = .ok h → h.length = seq * hd) :
    (∀ (check : Bool) (logits : List α), oldLast check finite hd vocab seq project hidden = .ok logits →
      newLast check finite hd project hidden = .ok logits) ∧
    newLast false finite hd project hidden = oldLast false finite hd vocab seq project hidden :=
  ⟨fun check logits h => new_eq_old_of_ok check finite hd vocab seq project hp hidden hhd hseq hlen logits h,
   release_new_eq_old finite hd vocab seq project hp hidden hhd hseq hlen⟩

#check @debug_differs

end ProvableContracts.Refinement.LastLogits
