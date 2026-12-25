import Mathlib.Data.List.Basic
import Mathlib.Data.List.Nodup
import Mathlib.Data.List.Range
import Mathlib.Data.Nat.Basic

/-!
# BPE Merge Priority Queue Equivalence

Formal verification of the indexed priority-queue BPE merge algorithm in
`crates/aprender-train/src/tokenizer/merge_index.rs` (`MergeIndex::encode`)
against the sequential one-pass-per-rule reference in
`crates/aprender-train/src/tokenizer/bpe.rs` (`BPETokenizer::apply_merges`
and `encode_by_passes`).

## What is proved

1. **Well-founded termination (`queueLoop`, `queue_terminates`)**:
   Every iteration of `queueStep` strictly decreases
   `queueMeasure st = 2 * liveCount st + st.queue.length`, so the loop
   terminates in at most `3 * tokens.length` iterations for every rule list
   and every input token sequence.
2. **Exact equivalence (`queue_merges_eq_passes`, `queue_token_ids_eq_passes`,
   `queue_byte_ids_eq_passes`)**:
   For every rule list where no rule merges `(a, b)` back to `a`
   (`NoSelfLeft`, which holds automatically for concatenation of non-empty
   byte tokens) and every input sequence, the priority-queue merge algorithm
   produces the exact same token sequence and vocabulary ID sequence as
   applying the rules in list order, each as one left-to-right pass.
3. **Unknown tokens preserved as `unk` (`queue_unknown_maps_to_unk`,
   `queue_token_ids_length`)**:
   Every token absent from `vocab` maps to `unk` at its exact position and
   is never dropped.
4. **Falsification of planted faults**:
   Concrete theorems prove the specification FALSE under all four required
   faults (a rule skipped, a later rule applied first, popped entry not
   removed breaking termination, unknown token dropped), plus right-to-left
   tie-breaking and necessity of `NoSelfLeft`.

## Hypothesis note

`NoSelfLeft rules` requires `r.merged ≠ r.left` for every rule `r ∈ rules`.
In `bpe.rs`, every token is a non-empty hex-byte string and
`merged = format!("{a}{b}")`, so `merged.len() > a.len()` and `merged ≠ a`
always holds. Without `NoSelfLeft`, duplicate heap entries in Rust's
multiset `BinaryHeap` can re-trigger the same rule at the same position
(`fault_self_left_sharpness`).
-/

namespace ProvableContracts.BpeMergeQueue

/-! ### 1. Merge rules and one-pass-per-rule reference semantics -/

/-- A single BPE merge rule replacing adjacent `(left, right)` with `merged`. -/
structure MergeRule (α : Type*) where
  left : α
  right : α
  merged : α
  deriving DecidableEq, Repr

/-- Every rule changes its left symbol (`merged ≠ left`). -/
def NoSelfLeft {α : Type*} (rules : List (MergeRule α)) : Prop :=
  ∀ r ∈ rules, r.merged ≠ r.left

/-- Apply a single merge rule in one greedy left-to-right pass. -/
def applyRulePass {α : Type*} [DecidableEq α] (rule : MergeRule α) :
    List α → List α
  | [] => []
  | [x] => [x]
  | x :: y :: rest =>
      if x = rule.left ∧ y = rule.right then
        rule.merged :: applyRulePass rule rest
      else
        x :: applyRulePass rule (y :: rest)

/-- Reference BPE merges: apply every rule in list order, one pass per rule. -/
def applyRules {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (tokens : List α) : List α :=
  rules.foldl (fun acc r => applyRulePass r acc) tokens

/-- Map merged tokens to vocabulary IDs, substituting `unk` for unknowns. -/
def mapVocab {α β : Type*} (vocab : α → Option β) (unk : β)
    (tokens : List α) : List β :=
  tokens.map fun t => (vocab t).getD unk

/-- Reference token IDs: one left-to-right pass per rule, then `vocab` lookup
    with `unk` fallback. -/
def refTokenIds {α β : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (vocab : α → Option β) (unk : β) (tokens : List α) : List β :=
  mapVocab vocab unk (applyRules rules tokens)

private lemma applyRulePass_cons_ne_left {α : Type*} [DecidableEq α]
    (rule : MergeRule α) {x : α} (hx : x ≠ rule.left) (xs : List α) :
    applyRulePass rule (x :: xs) = x :: applyRulePass rule xs := by
  cases xs with
  | nil => rfl
  | cons y rest => simp [applyRulePass, hx]

private lemma applyRules_cons {α : Type*} [DecidableEq α]
    (r : MergeRule α) (rs : List (MergeRule α)) (toks : List α) :
    applyRules (r :: rs) toks = applyRules rs (applyRulePass r toks) := rfl

private lemma applyRules_drop_eq {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (toks : List α) (a b : ℕ)
    (hab : a ≤ b) (hb : b ≤ rules.length)
    (hno : ∀ k, a ≤ k → k < b → ∀ rule, rules[k]? = some rule →
      applyRulePass rule toks = toks) :
    applyRules (rules.drop a) toks = applyRules (rules.drop b) toks := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hab
  clear hab
  induction d generalizing a with
  | zero => simp
  | succ d ih =>
      have ha : a < rules.length := by omega
      have hget : rules[a]? = some rules[a] := List.getElem?_eq_getElem ha
      have hdrop : rules.drop a = rules[a] :: rules.drop (a + 1) :=
        List.drop_eq_getElem_cons ha
      rw [hdrop, applyRules_cons, hno a (Nat.le_refl a) (by omega) rules[a] hget]
      have hnext : a + (d + 1) = (a + 1) + d := by omega
      rw [hnext]
      exact ih (a + 1) (by omega) (fun k h1 h2 => hno k (by omega) (by omega))

/-! ### 2. Priority-queue order and `popMin` -/

/-- Lexicographic order on `(rank, pos)`: lowest rank first, then leftmost. -/
def lexLe (x y : ℕ × ℕ) : Prop :=
  x.1 < y.1 ∨ (x.1 = y.1 ∧ x.2 ≤ y.2)

instance : DecidableRel lexLe := fun x y =>
  inferInstanceAs (Decidable (x.1 < y.1 ∨ (x.1 = y.1 ∧ x.2 ≤ y.2)))

private lemma lexLe_refl (x : ℕ × ℕ) : lexLe x x :=
  Or.inr ⟨rfl, Nat.le_refl x.2⟩

private lemma lexLe_trans {x y z : ℕ × ℕ} (h1 : lexLe x y) (h2 : lexLe y z) :
    lexLe x z := by
  rcases h1 with h1 | ⟨e1, h1⟩ <;> rcases h2 with h2 | ⟨e2, h2⟩
  · exact Or.inl (Nat.lt_trans h1 h2)
  · exact Or.inl (e2 ▸ h1)
  · exact Or.inl (e1 ▸ h2)
  · exact Or.inr ⟨e1.trans e2, Nat.le_trans h1 h2⟩

private lemma lexLe_total (x y : ℕ × ℕ) : lexLe x y ∨ lexLe y x := by
  rcases Nat.lt_trichotomy x.1 y.1 with h | h | h
  · exact Or.inl (Or.inl h)
  · rcases Nat.le_total x.2 y.2 with h2 | h2
    · exact Or.inl (Or.inr ⟨h, h2⟩)
    · exact Or.inr (Or.inr ⟨h.symm, h2⟩)
  · exact Or.inr (Or.inl h)

/-- Helper for extracting the minimum entry under an order relation `le`. -/
def popByAux (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool) (cur : ℕ × ℕ) :
    List (ℕ × ℕ) → (ℕ × ℕ) × List (ℕ × ℕ)
  | [] => (cur, [])
  | x :: xs =>
      if le cur x then
        let res := popByAux le cur xs
        (res.1, x :: res.2)
      else
        let res := popByAux le x xs
        (res.1, cur :: res.2)

/-- Extract the minimum entry under comparator `le` and the remaining list. -/
def popBy (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool) :
    List (ℕ × ℕ) → Option ((ℕ × ℕ) × List (ℕ × ℕ))
  | [] => none
  | x :: xs => some (popByAux le x xs)

/-- Standard min-queue pop: lowest rank first, then leftmost position. -/
def popMin : List (ℕ × ℕ) → Option ((ℕ × ℕ) × List (ℕ × ℕ)) :=
  popBy fun x y => decide (lexLe x y)

private lemma popByAux_snd_length (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (cur : ℕ × ℕ) (xs : List (ℕ × ℕ)) :
    (popByAux le cur xs).2.length = xs.length := by
  induction xs generalizing cur with
  | nil => rfl
  | cons x xs ih =>
      unfold popByAux
      split_ifs <;> simp [ih]

private lemma popBy_length {le : (ℕ × ℕ) → (ℕ × ℕ) → Bool} {q rem : List (ℕ × ℕ)}
    {m : ℕ × ℕ} (h : popBy le q = some (m, rem)) :
    rem.length + 1 = q.length := by
  cases q with
  | nil => simp [popBy] at h
  | cons x xs =>
      simp [popBy] at h
      have hl := popByAux_snd_length le x xs
      rw [h] at hl
      simp [hl]

private lemma popBy_eq_none_iff {le : (ℕ × ℕ) → (ℕ × ℕ) → Bool}
    (q : List (ℕ × ℕ)) : popBy le q = none ↔ q = [] := by
  cases q <;> simp [popBy]

private lemma popByAux_mem (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (cur : ℕ × ℕ) (xs : List (ℕ × ℕ)) (e : ℕ × ℕ) :
    (e = cur ∨ e ∈ xs) ↔ e = (popByAux le cur xs).1 ∨ e ∈ (popByAux le cur xs).2 := by
  induction xs generalizing cur with
  | nil => simp [popByAux]
  | cons x xs ih =>
      unfold popByAux
      cases hle : le cur x with
      | true =>
          simp only [↓reduceIte, List.mem_cons]
          have h := ih cur
          constructor
          · rintro (rfl | rfl | he)
            · rcases h.mp (Or.inl rfl) with h1 | h2
              · exact Or.inl h1
              · exact Or.inr (Or.inr h2)
            · exact Or.inr (Or.inl rfl)
            · rcases h.mp (Or.inr he) with h1 | h2
              · exact Or.inl h1
              · exact Or.inr (Or.inr h2)
          · rintro (h1 | rfl | h2)
            · rcases h.mpr (Or.inl h1) with rfl | he
              · exact Or.inl rfl
              · exact Or.inr (Or.inr he)
            · exact Or.inr (Or.inl rfl)
            · rcases h.mpr (Or.inr h2) with rfl | he
              · exact Or.inl rfl
              · exact Or.inr (Or.inr he)
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, List.mem_cons]
          have h := ih x
          constructor
          · rintro (rfl | rfl | he)
            · exact Or.inr (Or.inl rfl)
            · rcases h.mp (Or.inl rfl) with h1 | h2
              · exact Or.inl h1
              · exact Or.inr (Or.inr h2)
            · rcases h.mp (Or.inr he) with h1 | h2
              · exact Or.inl h1
              · exact Or.inr (Or.inr h2)
          · rintro (h1 | rfl | h2)
            · rcases h.mpr (Or.inl h1) with rfl | he
              · exact Or.inr (Or.inl rfl)
              · exact Or.inr (Or.inr he)
            · exact Or.inl rfl
            · rcases h.mpr (Or.inr h2) with rfl | he
              · exact Or.inr (Or.inl rfl)
              · exact Or.inr (Or.inr he)

private lemma popBy_mem {le : (ℕ × ℕ) → (ℕ × ℕ) → Bool} {q rem : List (ℕ × ℕ)}
    {m : ℕ × ℕ} (h : popBy le q = some (m, rem)) (e : ℕ × ℕ) :
    e ∈ q ↔ e = m ∨ e ∈ rem := by
  cases q with
  | nil => simp [popBy] at h
  | cons x xs =>
      simp only [popBy, Option.some.injEq] at h
      have hm := popByAux_mem le x xs e
      rw [h] at hm
      simpa [List.mem_cons] using hm

private lemma popMinAux_le (cur : ℕ × ℕ) (xs : List (ℕ × ℕ)) :
    lexLe (popByAux (fun x y => decide (lexLe x y)) cur xs).1 cur ∧
    ∀ e ∈ xs, lexLe (popByAux (fun x y => decide (lexLe x y)) cur xs).1 e := by
  induction xs generalizing cur with
  | nil =>
      exact ⟨lexLe_refl cur, by simp⟩
  | cons x xs ih =>
      unfold popByAux
      by_cases hcx : lexLe cur x
      · simp only [hcx, decide_true, ↓reduceIte]
        rcases ih cur with ⟨h1, h2⟩
        refine ⟨h1, ?_⟩
        intro e he
        rcases List.mem_cons.mp he with rfl | he
        · exact lexLe_trans h1 hcx
        · exact h2 e he
      · simp only [hcx, decide_false, Bool.false_eq_true, ↓reduceIte]
        have hxc : lexLe x cur := (lexLe_total cur x).resolve_left hcx
        rcases ih x with ⟨h1, h2⟩
        refine ⟨lexLe_trans h1 hxc, ?_⟩
        intro e he
        rcases List.mem_cons.mp he with rfl | he
        · exact h1
        · exact h2 e he

private lemma popMin_min {q rem : List (ℕ × ℕ)} {m : ℕ × ℕ}
    (h : popMin q = some (m, rem)) : ∀ e ∈ q, lexLe m e := by
  cases q with
  | nil => simp [popMin, popBy] at h
  | cons x xs =>
      simp only [popMin, popBy, Option.some.injEq] at h
      have hle := popMinAux_le x xs
      rw [h] at hle
      intro e he
      rcases List.mem_cons.mp he with rfl | he
      · exact hle.1
      · exact hle.2 e he

/-! ### 3. Rule index lookup (`first_rule` and `rule_after`) -/

/-- Proposition that rule `r` exists in `rules` and matches `(a, b)`. -/
def ruleMatches {α : Type*} (rules : List (MergeRule α)) (r : ℕ) (a b : α) : Prop :=
  ∃ rule, rules[r]? = some rule ∧ rule.left = a ∧ rule.right = b

/-- Smallest rank `r ≥ lo` matching `(a, b)`, if any. -/
def firstRuleFrom {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (a b : α) (lo : ℕ) : Option ℕ :=
  (List.range' lo (rules.length - lo)).find? fun r =>
    match rules[r]? with
    | some rule => decide (rule.left = a ∧ rule.right = b)
    | none => false

/-- First rule in `rules` matching `(a, b)` (models `MergeIndex::first_rule`). -/
def firstRule {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (a b : α) : Option ℕ :=
  firstRuleFrom rules a b 0

/-- First rule strictly after `rank` matching `(a, b)` (models `rule_after`). -/
def ruleAfter {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (a b : α) (rank : ℕ) : Option ℕ :=
  firstRuleFrom rules a b (rank + 1)

private lemma matchBool_eq_true_iff {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (r : ℕ) (a b : α) :
    (match rules[r]? with
      | some rule => decide (rule.left = a ∧ rule.right = b)
      | none => false) = true ↔ ruleMatches rules r a b := by
  unfold ruleMatches
  cases h : rules[r]? with
  | none => simp
  | some rule => simp

private lemma find?_range'_eq_some_iff (p : ℕ → Bool) (lo len rk : ℕ) :
    (List.range' lo len).find? p = some rk ↔
      lo ≤ rk ∧ rk < lo + len ∧ p rk = true ∧
      ∀ r, lo ≤ r → r < rk → p r = false := by
  induction len generalizing lo with
  | zero =>
      simp only [List.range'_zero, List.find?_nil, reduceCtorEq, false_iff]
      omega
  | succ len ih =>
      rw [List.range'_succ, List.find?_cons]
      cases hp : p lo with
      | true =>
          simp only [Option.some.injEq]
          constructor
          · rintro rfl
            refine ⟨Nat.le_refl lo, by omega, hp, ?_⟩
            intro r h1 h2; omega
          · rintro ⟨h1, _, _, hmin⟩
            by_contra hne
            have hlt : lo < rk := by omega
            have hfalse := hmin lo (Nat.le_refl lo) hlt
            rw [hp] at hfalse
            cases hfalse
      | false =>
          rw [ih (lo + 1)]
          constructor
          · rintro ⟨h1, h2, h3, h4⟩
            refine ⟨by omega, by omega, h3, ?_⟩
            intro r hr1 hr2
            by_cases heq : r = lo
            · subst heq; exact hp
            · exact h4 r (by omega) hr2
          · rintro ⟨h1, h2, h3, h4⟩
            have hne : lo ≠ rk := by
              intro heq; subst heq; rw [hp] at h3; cases h3
            refine ⟨by omega, by omega, h3, ?_⟩
            intro r hr1 hr2
            exact h4 r (by omega) hr2

private lemma firstRuleFrom_eq_some_iff {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (a b : α) (lo rk : ℕ) :
    firstRuleFrom rules a b lo = some rk ↔
      lo ≤ rk ∧ rk < rules.length ∧ ruleMatches rules rk a b ∧
      ∀ r, lo ≤ r → r < rk → ¬ ruleMatches rules r a b := by
  unfold firstRuleFrom
  rw [find?_range'_eq_some_iff]
  constructor
  · rintro ⟨h1, h2, h3, h4⟩
    refine ⟨h1, by omega, (matchBool_eq_true_iff rules rk a b).mp h3, ?_⟩
    intro r hr1 hr2 hm
    have ht := (matchBool_eq_true_iff rules r a b).mpr hm
    rw [h4 r hr1 hr2] at ht
    cases ht
  · rintro ⟨h1, h2, h3, h4⟩
    refine ⟨h1, by omega, (matchBool_eq_true_iff rules rk a b).mpr h3, ?_⟩
    intro r hr1 hr2
    cases hb : (match rules[r]? with
      | some rule => decide (rule.left = a ∧ rule.right = b)
      | none => false) with
    | false => rfl
    | true => exact False.elim (h4 r hr1 hr2 ((matchBool_eq_true_iff rules r a b).mp hb))

private lemma mem_range'_iff (r lo n : ℕ) :
    r ∈ List.range' lo n ↔ lo ≤ r ∧ r < lo + n := by
  rw [List.mem_range']
  constructor
  · rintro ⟨i, hi, rfl⟩; omega
  · rintro ⟨h1, h2⟩; exact ⟨r - lo, by omega, by omega⟩

private lemma firstRuleFrom_eq_none_iff {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (a b : α) (lo : ℕ) :
    firstRuleFrom rules a b lo = none ↔
      ∀ r, lo ≤ r → r < rules.length → ¬ ruleMatches rules r a b := by
  unfold firstRuleFrom
  rw [List.find?_eq_none]
  constructor
  · intro h r hr1 hr2 hm
    have hmem : r ∈ List.range' lo (rules.length - lo) := by
      rw [mem_range'_iff]; omega
    have hf := h r hmem
    have ht := (matchBool_eq_true_iff rules r a b).mpr hm
    rw [ht] at hf
    exact hf rfl
  · intro h r hr
    rw [mem_range'_iff] at hr
    intro ht
    exact h r hr.1 (by omega) ((matchBool_eq_true_iff rules r a b).mp ht)

private lemma firstRuleFrom_exists_le {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (a b : α) {lo k : ℕ}
    (hlo : lo ≤ k) (hk : k < rules.length) (hm : ruleMatches rules k a b) :
    ∃ rk, firstRuleFrom rules a b lo = some rk ∧ lo ≤ rk ∧ rk ≤ k := by
  cases hf : firstRuleFrom rules a b lo with
  | none =>
      exfalso
      exact (firstRuleFrom_eq_none_iff rules a b lo).mp hf k hlo hk hm
  | some rk =>
      have hspec := (firstRuleFrom_eq_some_iff rules a b lo rk).mp hf
      refine ⟨rk, rfl, hspec.1, ?_⟩
      by_contra hgt
      exact hspec.2.2.2 k hlo (by omega) hm

private lemma firstRuleFrom_mono {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (a b : α) {lo₁ lo₂ rk : ℕ}
    (hle : lo₁ ≤ lo₂) (h1 : firstRuleFrom rules a b lo₁ = some rk) (h2 : lo₂ ≤ rk) :
    firstRuleFrom rules a b lo₂ = some rk := by
  have hspec := (firstRuleFrom_eq_some_iff rules a b lo₁ rk).mp h1
  rw [firstRuleFrom_eq_some_iff]
  refine ⟨h2, hspec.2.1, hspec.2.2.1, ?_⟩
  intro r hr1 hr2
  exact hspec.2.2.2 r (Nat.le_trans hle hr1) hr2

private lemma firstRuleFrom_step_of_not_match {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (a b : α) (lo : ℕ)
    (hno : ¬ ruleMatches rules lo a b) :
    firstRuleFrom rules a b lo = firstRuleFrom rules a b (lo + 1) := by
  cases hf : firstRuleFrom rules a b (lo + 1) with
  | none =>
      rw [firstRuleFrom_eq_none_iff]
      have hnone := (firstRuleFrom_eq_none_iff rules a b (lo + 1)).mp hf
      intro r hr1 hr2
      by_cases heq : r = lo
      · subst heq; exact hno
      · exact hnone r (by omega) hr2
  | some rk =>
      rw [firstRuleFrom_eq_some_iff]
      have hsome := (firstRuleFrom_eq_some_iff rules a b (lo + 1) rk).mp hf
      refine ⟨by omega, hsome.2.1, hsome.2.2.1, ?_⟩
      intro r hr1 hr2
      by_cases heq : r = lo
      · subst heq; exact hno
      · exact hsome.2.2.2 r (by omega) hr2

/-! ### 4. Doubly-linked symbol state, step function, and well-founded loop -/

/-- State of the doubly-linked symbol buffer and priority queue in
    `MergeIndex::encode`. -/
structure QueueState (α : Type*) where
  len : ℕ
  symbols : ℕ → Option α
  nextPos : ℕ → ℕ
  prevPos : ℕ → Option ℕ
  queue : List (ℕ × ℕ)

/-- Live symbols in left-to-right order. -/
def liveSymbols {α : Type*} (st : QueueState α) : List α :=
  (List.range st.len).filterMap st.symbols

/-- Number of live (unmerged) positions in `st`. -/
def liveCount {α : Type*} (st : QueueState α) : ℕ :=
  (liveSymbols st).length

/-- Well-founded termination measure: `2 * liveCount st + st.queue.length`. -/
def queueMeasure {α : Type*} (st : QueueState α) : ℕ :=
  2 * liveCount st + st.queue.length

/-- Initial queue state for `tokens` (models the setup in `MergeIndex::encode`). -/
def initState {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (tokens : List α) : QueueState α :=
  { len := tokens.length
    symbols := fun i => tokens[i]?
    nextPos := fun i => i + 1
    prevPos := fun i => if i = 0 then none else some (i - 1)
    queue :=
      (List.range (tokens.length - 1)).filterMap fun i =>
        match tokens[i]?, tokens[i + 1]? with
        | some a, some b => (firstRule rules a b).map fun r => (r, i)
        | _, _ => none }

/-- Push `(later, atPos)` onto `q` when `ruleAfter` finds a later rule. -/
def pushLater {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (rank atPos : ℕ) (a b : α) (q : List (ℕ × ℕ)) : List (ℕ × ℕ) :=
  match ruleAfter rules a b rank with
  | some later => (later, atPos) :: q
  | none => q

/-- Optionally push the new right-adjacent pair `(merged, syms after)` after `rank`. -/
def pushRightPair {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (rank left after len : ℕ) (merged : α) (syms : ℕ → Option α)
    (q : List (ℕ × ℕ)) : List (ℕ × ℕ) :=
  if after < len then
    match syms after with
    | some afterSym => pushLater rules rank left merged afterSym q
    | none => q
  else q

/-- Optionally push the new left-adjacent pair `(syms before, merged)` after `rank`. -/
def pushLeftPair {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (rank : ℕ) (prevLeft : Option ℕ) (merged : α) (syms : ℕ → Option α)
    (q : List (ℕ × ℕ)) : List (ℕ × ℕ) :=
  match prevLeft with
  | some before =>
      match syms before with
      | some beforeSym => pushLater rules rank before beforeSym merged q
      | none => q
  | none => q

/-- One iteration of the merge-queue loop in `MergeIndex::encode`, parameterized
    by the queue-pop comparator `le`. -/
def queueStepBy {α : Type*} [DecidableEq α]
    (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (rules : List (MergeRule α)) (st : QueueState α) : QueueState α :=
  match popBy le st.queue with
  | none => st
  | some ((rank, left), qRest) =>
      match rules[rank]? with
      | none => { st with queue := qRest }
      | some rule =>
          let right := st.nextPos left
          if right < st.len ∧ st.symbols left = some rule.left ∧
             st.symbols right = some rule.right then
            let after := st.nextPos right
            let syms' : ℕ → Option α := fun i =>
              if i = right then none
              else if i = left then some rule.merged
              else st.symbols i
            let next' : ℕ → ℕ := fun i =>
              if i = left then after else st.nextPos i
            let prev' : ℕ → Option ℕ := fun i =>
              if after < st.len ∧ i = after then some left else st.prevPos i
            let q1 := pushRightPair rules rank left after st.len rule.merged syms' qRest
            let q2 := pushLeftPair rules rank (st.prevPos left) rule.merged syms' q1
            { len := st.len
              symbols := syms'
              nextPos := next'
              prevPos := prev'
              queue := q2 }
          else
            { st with queue := qRest }

/-- One iteration of `MergeIndex::encode` with standard `(rank, pos)` min-heap. -/
def queueStep {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (st : QueueState α) : QueueState α :=
  queueStepBy (fun x y => decide (lexLe x y)) rules st

private lemma pushLater_length_le {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank atPos : ℕ) (a b : α) (q : List (ℕ × ℕ)) :
    (pushLater rules rank atPos a b q).length ≤ q.length + 1 := by
  unfold pushLater
  cases ruleAfter rules a b rank <;> simp

private lemma pushRightPair_length_le {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank left after len : ℕ) (merged : α)
    (syms : ℕ → Option α) (q : List (ℕ × ℕ)) :
    (pushRightPair rules rank left after len merged syms q).length ≤ q.length + 1 := by
  unfold pushRightPair
  by_cases hlt : after < len
  · rw [if_pos hlt]
    cases syms after with
    | none => exact Nat.le_succ _
    | some s => exact pushLater_length_le rules rank left merged s q
  · rw [if_neg hlt]
    exact Nat.le_succ _

private lemma pushLeftPair_length_le {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank : ℕ) (prevLeft : Option ℕ) (merged : α)
    (syms : ℕ → Option α) (q : List (ℕ × ℕ)) :
    (pushLeftPair rules rank prevLeft merged syms q).length ≤ q.length + 1 := by
  unfold pushLeftPair
  cases prevLeft with
  | none => exact Nat.le_succ _
  | some before =>
      dsimp only
      cases syms before with
      | none => exact Nat.le_succ _
      | some s => exact pushLater_length_le rules rank before s merged q

private lemma filterMap_length_eq_of_isSome {α : Type*}
    (l : List ℕ) (f g : ℕ → Option α)
    (h : ∀ x ∈ l, (g x).isSome = (f x).isSome) :
    (l.filterMap g).length = (l.filterMap f).length := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
      have hx := h x (List.mem_cons_self)
      have hxs := ih (fun y hy => h y (List.mem_cons_of_mem x hy))
      cases hg : g x <;> cases hf : f x <;> simp_all

private lemma filterMap_length_drop_one {α : Type*}
    (l : List ℕ) (hnodup : l.Nodup) (f g : ℕ → Option α) (r : ℕ)
    (hr : r ∈ l) (hfr : (f r).isSome = true) (hgr : g r = none)
    (hother : ∀ x ∈ l, x ≠ r → (g x).isSome = (f x).isSome) :
    (l.filterMap g).length + 1 = (l.filterMap f).length := by
  induction l with
  | nil => cases hr
  | cons x xs ih =>
      rw [List.nodup_cons] at hnodup
      rcases List.mem_cons.mp hr with rfl | hmem
      · have hxs := filterMap_length_eq_of_isSome xs f g (fun y hy =>
          hother y (List.mem_cons_of_mem r hy) (fun heq => hnodup.1 (heq ▸ hy)))
        cases hf : f r with
        | none => simp [hf] at hfr
        | some v => simp [hgr, hf, hxs]
      · have hne : x ≠ r := fun heq => hnodup.1 (heq ▸ hmem)
        have hrec := ih hnodup.2 hmem (fun y hy => hother y (List.mem_cons_of_mem x hy))
        have hx := hother x List.mem_cons_self hne
        cases hg : g x <;> cases hf : f x <;> simp_all

/-- Every non-halting step of `queueStepBy` strictly decreases `queueMeasure`. -/
theorem queueMeasure_stepBy_lt {α : Type*} [DecidableEq α]
    (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (rules : List (MergeRule α)) (st : QueueState α) (hq : st.queue ≠ []) :
    queueMeasure (queueStepBy le rules st) < queueMeasure st := by
  unfold queueStepBy
  cases hpop : popBy le st.queue with
  | none =>
      exact False.elim (hq ((popBy_eq_none_iff st.queue).mp hpop))
  | some p =>
      rcases p with ⟨⟨rank, left⟩, qRest⟩
      dsimp only
      have hqlen : qRest.length + 1 = st.queue.length := popBy_length hpop
      cases hrule : rules[rank]? with
      | none =>
          change 2 * liveCount st + qRest.length < 2 * liveCount st + st.queue.length
          omega
      | some rule =>
          dsimp only
          by_cases hcond :
              st.nextPos left < st.len ∧ st.symbols left = some rule.left ∧
              st.symbols (st.nextPos left) = some rule.right
          · rw [if_pos hcond]
            rcases hcond with ⟨hrlt, hsymL, hsymR⟩
            set right := st.nextPos left
            set after := st.nextPos right
            set syms' : ℕ → Option α := fun i =>
              if i = right then none
              else if i = left then some rule.merged
              else st.symbols i
            have hlive :
                ((List.range st.len).filterMap syms').length + 1 = liveCount st := by
              unfold liveCount liveSymbols
              apply filterMap_length_drop_one (List.range st.len) List.nodup_range
                st.symbols syms' right (List.mem_range.mpr hrlt)
              · simp [hsymR]
              · simp [syms']
              · intro x _ hne
                by_cases hxl : x = left
                · subst hxl; simp [syms', hne, hsymL]
                · simp [syms', hne, hxl]
            set q1 := pushRightPair rules rank left after st.len rule.merged syms' qRest
            set q2 := pushLeftPair rules rank (st.prevPos left) rule.merged syms' q1
            have hq1 : q1.length ≤ qRest.length + 1 :=
              pushRightPair_length_le rules rank left after st.len rule.merged syms' qRest
            have hq2 : q2.length ≤ q1.length + 1 :=
              pushLeftPair_length_le rules rank (st.prevPos left) rule.merged syms' q1
            change 2 * ((List.range st.len).filterMap syms').length + q2.length <
              2 * liveCount st + st.queue.length
            omega
          · rw [if_neg hcond]
            change 2 * liveCount st + qRest.length < 2 * liveCount st + st.queue.length
            omega

/-- Run the queue loop with comparator `le` until `queue = []`. -/
def queueLoopBy {α : Type*} [DecidableEq α]
    (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (rules : List (MergeRule α)) (st : QueueState α) : QueueState α :=
  if st.queue = [] then st
  else queueLoopBy le rules (queueStepBy le rules st)
termination_by queueMeasure st
decreasing_by
  exact queueMeasure_stepBy_lt le rules st ‹_›

/-- Run the standard `MergeIndex::encode` loop to completion. -/
def queueLoop {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (st : QueueState α) : QueueState α :=
  queueLoopBy (fun x y => decide (lexLe x y)) rules st

/-- Merged token sequence produced by `MergeIndex::encode`. -/
def queueMerge {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (tokens : List α) : List α :=
  liveSymbols (queueLoop rules (initState rules tokens))

/-- Final token IDs produced by `MergeIndex::encode`. -/
def queueTokenIds {α β : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (vocab : α → Option β) (unk : β) (tokens : List α) : List β :=
  mapVocab vocab unk (queueMerge rules tokens)

private lemma queueLoopBy_queue_nil {α : Type*} [DecidableEq α]
    (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (rules : List (MergeRule α)) (st : QueueState α) :
    (queueLoopBy le rules st).queue = [] := by
  induction hm : queueMeasure st using Nat.strong_induction_on generalizing st with
  | h m ih =>
      rw [queueLoopBy]
      by_cases hq : st.queue = []
      · rw [if_pos hq]; exact hq
      · rw [if_neg hq]
        have hlt := queueMeasure_stepBy_lt le rules st hq
        rw [hm] at hlt
        exact ih _ hlt _ rfl

private lemma queueLoopBy_exists_iter {α : Type*} [DecidableEq α]
    (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (rules : List (MergeRule α)) (st : QueueState α) :
    ∃ k ≤ queueMeasure st,
      (queueStepBy le rules)^[k] st = queueLoopBy le rules st := by
  induction hm : queueMeasure st using Nat.strong_induction_on generalizing st with
  | h m ih =>
      rw [queueLoopBy]
      by_cases hq : st.queue = []
      · rw [if_pos hq]; exact ⟨0, Nat.zero_le _, rfl⟩
      · rw [if_neg hq]
        have hlt := queueMeasure_stepBy_lt le rules st hq
        rw [hm] at hlt
        rcases ih _ hlt (queueStepBy le rules st) rfl with ⟨k, hk, heq⟩
        refine ⟨k + 1, by omega, ?_⟩
        rw [Function.iterate_succ_apply, heq]

private lemma queueStepBy_nil {α : Type*} [DecidableEq α]
    (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (rules : List (MergeRule α)) (st : QueueState α) (hq : st.queue = []) :
    queueStepBy le rules st = st := by
  simp [queueStepBy, hq, popBy]

private lemma queueStepBy_iter_nil {α : Type*} [DecidableEq α]
    (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (rules : List (MergeRule α)) (st : QueueState α) (hq : st.queue = []) (k : ℕ) :
    (queueStepBy le rules)^[k] st = st := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply, queueStepBy_nil le rules st hq, ih]

private lemma queueLoopBy_eq_iter {α : Type*} [DecidableEq α]
    (le : (ℕ × ℕ) → (ℕ × ℕ) → Bool)
    (rules : List (MergeRule α)) (st : QueueState α) (k : ℕ)
    (hk : ((queueStepBy le rules)^[k] st).queue = []) :
    queueLoopBy le rules st = (queueStepBy le rules)^[k] st := by
  induction k generalizing st with
  | zero =>
      dsimp only [Function.iterate_zero, id_eq] at hk ⊢
      rw [queueLoopBy, if_pos hk]
  | succ k ih =>
      rw [queueLoopBy]
      by_cases hq : st.queue = []
      · rw [if_pos hq, queueStepBy_iter_nil le rules st hq (k + 1)]
      · rw [if_neg hq, Function.iterate_succ_apply]
        exact ih (queueStepBy le rules st)
          (by simpa [Function.iterate_succ_apply] using hk)

/-! ### 5. Slices, doubly-linked invariant, and cursor invariants -/

/-- Live symbols at indices in `[lo, hi)`. -/
def sliceSyms {α : Type*} (st : QueueState α) (lo hi : ℕ) : List α :=
  (List.range' lo (hi - lo)).filterMap st.symbols

/-- Live symbols at indices `< p`. -/
def prefixSyms {α : Type*} (st : QueueState α) (p : ℕ) : List α :=
  sliceSyms st 0 p

/-- Live symbols at indices `≥ p` (up to `st.len`). -/
def suffixSyms {α : Type*} (st : QueueState α) (p : ℕ) : List α :=
  sliceSyms st p st.len

private lemma sliceSyms_zero_len {α : Type*} (st : QueueState α) :
    sliceSyms st 0 st.len = liveSymbols st := by
  simp [sliceSyms, liveSymbols, List.range_eq_range']

private lemma sliceSyms_empty {α : Type*} (st : QueueState α) {lo hi : ℕ}
    (h : hi ≤ lo) : sliceSyms st lo hi = [] := by
  have hsub : hi - lo = 0 := Nat.sub_eq_zero_of_le h
  simp [sliceSyms, hsub]

private lemma sliceSyms_split {α : Type*} (st : QueueState α)
    {lo mid hi : ℕ} (h1 : lo ≤ mid) (h2 : mid ≤ hi) :
    sliceSyms st lo hi = sliceSyms st lo mid ++ sliceSyms st mid hi := by
  unfold sliceSyms
  rw [← List.filterMap_append]
  congr 1
  have hrange :
      List.range' lo ((mid - lo) + (hi - mid)) =
        List.range' lo (mid - lo) ++ List.range' (lo + 1 * (mid - lo)) (hi - mid) :=
    List.range'_append.symm
  have h1' : lo + 1 * (mid - lo) = mid := by omega
  have h2' : (mid - lo) + (hi - mid) = hi - lo := by omega
  rw [h1', h2'] at hrange
  exact hrange

private lemma sliceSyms_cons {α : Type*} (st : QueueState α) {lo hi : ℕ}
    (h : lo < hi) :
    sliceSyms st lo hi =
      match st.symbols lo with
      | none => sliceSyms st (lo + 1) hi
      | some a => a :: sliceSyms st (lo + 1) hi := by
  unfold sliceSyms
  have heq : hi - lo = (hi - (lo + 1)) + 1 := by omega
  rw [heq, List.range'_succ]
  cases hs : st.symbols lo <;> simp [hs]

private lemma sliceSyms_all_none {α : Type*} (st : QueueState α) {lo hi : ℕ}
    (h : ∀ k, lo ≤ k → k < hi → st.symbols k = none) :
    sliceSyms st lo hi = [] := by
  unfold sliceSyms
  rw [List.filterMap_eq_nil_iff]
  intro k hk
  rw [mem_range'_iff] at hk
  exact h k hk.1 (by omega)

private lemma sliceSyms_congr {α : Type*} {st₁ st₂ : QueueState α} {lo hi : ℕ}
    (h : ∀ k, lo ≤ k → k < hi → st₁.symbols k = st₂.symbols k) :
    sliceSyms st₁ lo hi = sliceSyms st₂ lo hi := by
  unfold sliceSyms
  apply List.filterMap_congr
  intro k hk
  rw [mem_range'_iff] at hk
  exact h k hk.1 (by omega)

/-- Doubly-linked list invariant matching `symbols`, `nextPos`, `prevPos`. -/
structure LinkedInv {α : Type*} (st : QueueState α) : Prop where
  oob_none : ∀ i, st.len ≤ i → st.symbols i = none
  next_le : ∀ i, i < st.len → st.nextPos i ≤ st.len
  next_gt : ∀ i, i < st.len → st.symbols i ≠ none → i < st.nextPos i
  next_gap : ∀ i, i < st.len → st.symbols i ≠ none →
    ∀ k, i < k → k < st.nextPos i → st.symbols k = none
  next_live : ∀ i, i < st.len → st.symbols i ≠ none →
    st.nextPos i < st.len → st.symbols (st.nextPos i) ≠ none
  prev_none : ∀ i, i < st.len → st.symbols i ≠ none →
    st.prevPos i = none → ∀ k, k < i → st.symbols k = none
  prev_some : ∀ i j, i < st.len → st.symbols i ≠ none →
    st.prevPos i = some j →
    j < i ∧ st.symbols j ≠ none ∧ ∀ k, j < k → k < i → st.symbols k = none

private lemma linkedInv_prev_of_next {α : Type*} {st : QueueState α}
    (hinv : LinkedInv st) {i j : ℕ} (hi : i < st.len) (hsi : st.symbols i ≠ none)
    (hj : j < st.len) (hnext : st.nextPos i = j) :
    st.prevPos j = some i := by
  have hsj : st.symbols j ≠ none := hnext ▸ hinv.next_live i hi hsi (hnext ▸ hj)
  have hij : i < j := hnext ▸ hinv.next_gt i hi hsi
  cases hp : st.prevPos j with
  | none =>
      exact False.elim (hsi (hinv.prev_none j hj hsj hp i hij))
  | some p =>
      rcases hinv.prev_some j p hj hsj hp with ⟨hpj, hsp, hgap⟩
      have hpeq : p = i := by
        rcases Nat.lt_trichotomy p i with hlt | heq | hgt
        · exact False.elim (hsi (hgap i hlt hij))
        · exact heq
        · exact False.elim (hsp (hinv.next_gap i hi hsi p hgt (hnext ▸ hpj)))
      rw [hpeq]

private lemma linkedInv_next_of_prev {α : Type*} {st : QueueState α}
    (hinv : LinkedInv st) {i j : ℕ} (hj : j < st.len) (hsj : st.symbols j ≠ none)
    (hp : st.prevPos j = some i) :
    st.nextPos i = j := by
  rcases hinv.prev_some j i hj hsj hp with ⟨hij, hsi, hgap⟩
  have hi : i < st.len := Nat.lt_trans hij hj
  have hgt := hinv.next_gt i hi hsi
  rcases Nat.lt_trichotomy (st.nextPos i) j with hlt | heq | hgt2
  · have hsl : st.symbols (st.nextPos i) ≠ none :=
      hinv.next_live i hi hsi (Nat.lt_trans hlt hj)
    exact False.elim (hsl (hgap (st.nextPos i) hgt hlt))
  · exact heq
  · exact False.elim (hsj (hinv.next_gap i hi hsi j hij hgt2))

private lemma applyRulePass_sliceSyms_append {α : Type*} [DecidableEq α]
    (st : QueueState α) (hinv : LinkedInv st) (rule : MergeRule α)
    (lo hi : ℕ) (hle : lo ≤ hi) (hhi : hi ≤ st.len)
    (hno : ∀ i, lo ≤ i → i < hi → ∀ a b,
      st.symbols i = some a → st.nextPos i < st.len →
      st.symbols (st.nextPos i) = some b →
      ¬ (a = rule.left ∧ b = rule.right)) :
    applyRulePass rule (sliceSyms st lo st.len) =
      sliceSyms st lo hi ++ applyRulePass rule (sliceSyms st hi st.len) := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hle
  clear hle
  induction d generalizing lo with
  | zero =>
      simp [sliceSyms_empty st (Nat.le_refl lo)]
  | succ d ih =>
      have hlt : lo < lo + (d + 1) := by omega
      have hlen : lo < st.len := by omega
      have hnext : lo + (d + 1) = (lo + 1) + d := by omega
      rw [sliceSyms_cons st hlen, sliceSyms_cons st hlt]
      cases hsym : st.symbols lo with
      | none =>
          rw [hnext]
          exact ih (lo + 1) (by omega) (fun i h1 h2 => hno i (by omega) (by omega))
      | some a =>
          have hlive : st.symbols lo ≠ none := by simp [hsym]
          set j := st.nextPos lo
          have hgt : lo < j := hinv.next_gt lo hlen hlive
          have hgap : ∀ k, lo < k → k < j → st.symbols k = none :=
            hinv.next_gap lo hlen hlive
          by_cases hj : j < st.len
          · have hsj_ne : st.symbols j ≠ none := hinv.next_live lo hlen hlive hj
            cases hsj : st.symbols j with
            | none => exact False.elim (hsj_ne hsj)
            | some b =>
                have hgap_nil : sliceSyms st (lo + 1) j = [] :=
                  sliceSyms_all_none st (fun k h1 h2 => hgap k (by omega) h2)
                have htail :
                    sliceSyms st (lo + 1) st.len = b :: sliceSyms st (j + 1) st.len := by
                  rw [sliceSyms_split st (by omega : lo + 1 ≤ j) (by omega : j ≤ st.len),
                      hgap_nil, List.nil_append, sliceSyms_cons st hj, hsj]
                have hnm : ¬ (a = rule.left ∧ b = rule.right) :=
                  hno lo (Nat.le_refl lo) hlt a b hsym hj hsj
                rw [htail, applyRulePass, if_neg hnm, ← htail, List.cons_append]
                congr 1
                rw [hnext]
                exact ih (lo + 1) (by omega) (fun i h1 h2 => hno i (by omega) (by omega))
          · have htail_nil : sliceSyms st (lo + 1) st.len = [] :=
              sliceSyms_all_none st (fun k h1 h2 => hgap k (by omega) (by omega))
            have hmid_nil : sliceSyms st (lo + 1) (lo + (d + 1)) = [] :=
              sliceSyms_all_none st (fun k h1 h2 => hgap k (by omega) (by omega))
            have hrem_nil : sliceSyms st (lo + (d + 1)) st.len = [] :=
              sliceSyms_all_none st (fun k h1 h2 => hgap k (by omega) (by omega))
            rw [htail_nil, hmid_nil, hrem_nil]
            simp [applyRulePass]

/-- Minimum active rule rank for a live pair starting at position `i`, given
    cursor `(r, p)`: positions `< p` already passed rule `r`. -/
def minActiveRank (r p i : ℕ) : ℕ :=
  if i < p then r + 1 else r

/-- Full cursor invariant linking the queue state `st` to sequential cursor `(r, p)`. -/
structure QueueInv {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (st : QueueState α) (r p : ℕ) : Prop where
  linked : LinkedInv st
  r_le : r ≤ rules.length
  p_le : p ≤ st.len
  q_bounds : ∀ e ∈ st.queue, e.1 < rules.length ∧ e.2 < st.len ∧ lexLe (r, p) e
  q_complete : ∀ i a b rk, i < st.len → st.symbols i = some a →
    st.nextPos i < st.len → st.symbols (st.nextPos i) = some b →
    firstRuleFrom rules a b (minActiveRank r p i) = some rk →
    (rk, i) ∈ st.queue

/-- Reference output remaining from state `st` at cursor `(r, p)`. -/
def finishFrom {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (r p : ℕ) (st : QueueState α) : List α :=
  match rules[r]? with
  | none => liveSymbols st
  | some rule =>
      applyRules (rules.drop (r + 1))
        (prefixSyms st p ++ applyRulePass rule (suffixSyms st p))

/-! ### 6. Cursor advancement, step preservation, and main equivalence proof -/

private lemma no_match_between {α : Type*} [DecidableEq α]
    {rules : List (MergeRule α)} {st : QueueState α} {r p r' p' : ℕ}
    (hinv : QueueInv rules st r p)
    (hle : ∀ e ∈ st.queue, lexLe (r', p') e)
    {k i : ℕ} {a b : α}
    (hk : k < rules.length) (hi : i < st.len)
    (hsa : st.symbols i = some a) (hnext : st.nextPos i < st.len)
    (hsb : st.symbols (st.nextPos i) = some b)
    (hge : lexLe (r, p) (k, i))
    (hlt : ¬ lexLe (r', p') (k, i)) :
    ¬ ruleMatches rules k a b := by
  intro hm
  have hmin_le : minActiveRank r p i ≤ k := by
    unfold minActiveRank
    rcases hge with h1 | ⟨h1, h2⟩
    · split_ifs <;> omega
    · split_ifs <;> omega
  rcases firstRuleFrom_exists_le rules a b hmin_le hk hm with ⟨rk, hfr, _, hrk_le⟩
  have hmem : (rk, i) ∈ st.queue := hinv.q_complete i a b rk hi hsa hnext hsb hfr
  have hqle : lexLe (r', p') (rk, i) := hle (rk, i) hmem
  have hrk_ki : lexLe (rk, i) (k, i) := by
    rcases Nat.eq_or_lt_of_le hrk_le with rfl | hlt2
    · exact lexLe_refl _
    · exact Or.inl hlt2
  exact hlt (lexLe_trans hqle hrk_ki)

private lemma advanceCursor {α : Type*} [DecidableEq α]
    {rules : List (MergeRule α)} {st : QueueState α} {r p r' p' : ℕ}
    (hinv : QueueInv rules st r p)
    (hr' : r' ≤ rules.length) (hp' : p' ≤ st.len)
    (hcur : lexLe (r, p) (r', p'))
    (hle : ∀ e ∈ st.queue, lexLe (r', p') e) :
    QueueInv rules st r' p' ∧
    finishFrom rules r p st = finishFrom rules r' p' st := by
  have hinv' : QueueInv rules st r' p' := by
    refine ⟨hinv.linked, hr', hp', ?_, ?_⟩
    · intro e he
      have hb := hinv.q_bounds e he
      exact ⟨hb.1, hb.2.1, hle e he⟩
    · intro i a b rk2 hi hsa hnext hsb hfr2
      have hspec2 := (firstRuleFrom_eq_some_iff rules a b _ rk2).mp hfr2
      have hm_le : minActiveRank r p i ≤ minActiveRank r' p' i := by
        unfold minActiveRank
        rcases hcur with h1 | ⟨h1, h2⟩ <;> split_ifs <;> omega
      rcases firstRuleFrom_exists_le rules a b
        (Nat.le_trans hm_le hspec2.1) hspec2.2.1 hspec2.2.2.1 with ⟨rk1, hfr1, _, hrk1_le⟩
      have hmem1 : (rk1, i) ∈ st.queue := hinv.q_complete i a b rk1 hi hsa hnext hsb hfr1
      have hqle : lexLe (r', p') (rk1, i) := hle (rk1, i) hmem1
      have hm2_le : minActiveRank r' p' i ≤ rk1 := by
        unfold minActiveRank
        rcases hqle with h1 | ⟨h1, h2⟩ <;> split_ifs <;> omega
      have hfr1' : firstRuleFrom rules a b (minActiveRank r' p' i) = some rk1 :=
        firstRuleFrom_mono rules a b hm_le hfr1 hm2_le
      rw [hfr2] at hfr1'
      cases hfr1'
      exact hmem1
  refine ⟨hinv', ?_⟩
  rcases hcur with hlt | ⟨rfl, hpp'⟩
  · have hr_lt : r < rules.length := Nat.lt_of_lt_of_le hlt hr'
    have hgr : rules[r]? = some rules[r] := List.getElem?_eq_getElem hr_lt
    unfold finishFrom
    rw [hgr]
    dsimp only
    have hpass_r : applyRulePass rules[r] (suffixSyms st p) = suffixSyms st p := by
      have h := applyRulePass_sliceSyms_append st hinv.linked rules[r] p st.len
        hinv.p_le (Nat.le_refl st.len) (by
          intro i h1 h2 a b hsa hnext hsb hmatch
          exact no_match_between hinv hle hr_lt h2 hsa hnext hsb
            (Or.inr ⟨rfl, h1⟩) (by unfold lexLe; omega)
            ⟨rules[r], hgr, hmatch.1.symm, hmatch.2.symm⟩)
      simpa [suffixSyms, sliceSyms_empty st (Nat.le_refl st.len), applyRulePass] using h
    rw [hpass_r]
    have hjoin : prefixSyms st p ++ suffixSyms st p = liveSymbols st := by
      rw [prefixSyms, suffixSyms, ← sliceSyms_split st (Nat.zero_le p) hinv.p_le,
          sliceSyms_zero_len]
    rw [hjoin]
    have hdrop :
        applyRules (rules.drop (r + 1)) (liveSymbols st) =
          applyRules (rules.drop r') (liveSymbols st) := by
      apply applyRules_drop_eq rules (liveSymbols st) (r + 1) r' (by omega) hr'
      intro k hk1 hk2 rule hgk
      have hk_lt : k < rules.length := by omega
      have h := applyRulePass_sliceSyms_append st hinv.linked rule 0 st.len
        (Nat.zero_le _) (Nat.le_refl _) (by
          intro i _ hi a b hsa hnext hsb hmatch
          exact no_match_between hinv hle hk_lt hi hsa hnext hsb
            (Or.inl (by omega)) (by unfold lexLe; omega)
            ⟨rule, hgk, hmatch.1.symm, hmatch.2.symm⟩)
      simpa [sliceSyms_zero_len, sliceSyms_empty st (Nat.le_refl st.len), applyRulePass] using h
    rw [hdrop]
    cases hgr' : rules[r']? with
    | none =>
        dsimp only
        have hr'_eq : r' = rules.length := by
          by_contra hne
          have hlt' : r' < rules.length := by omega
          rw [List.getElem?_eq_getElem hlt'] at hgr'
          cases hgr'
        rw [hr'_eq, List.drop_length]
        rfl
    | some rule' =>
        dsimp only
        have hr'_lt : r' < rules.length := by
          by_contra hge
          rw [List.getElem?_eq_none (by omega)] at hgr'
          cases hgr'
        have hget' : rules[r'] = rule' := by
          rw [List.getElem?_eq_getElem hr'_lt] at hgr'
          exact Option.some.inj hgr'
        rw [List.drop_eq_getElem_cons hr'_lt, hget', applyRules_cons]
        have hpass_r' :
            applyRulePass rule' (liveSymbols st) =
              prefixSyms st p' ++ applyRulePass rule' (suffixSyms st p') := by
          rw [← sliceSyms_zero_len]
          exact applyRulePass_sliceSyms_append st hinv.linked rule' 0 p'
            (Nat.zero_le _) hp' (by
              intro i _ hi a b hsa hnext hsb hmatch
              exact no_match_between hinv hle hr'_lt (Nat.lt_of_lt_of_le hi hp') hsa hnext hsb
                (Or.inl hlt) (by unfold lexLe; omega)
                ⟨rule', hgr', hmatch.1.symm, hmatch.2.symm⟩)
        rw [hpass_r']
  · unfold finishFrom
    cases hgr : rules[r]? with
    | none => rfl
    | some rule =>
        dsimp only
        have hr_lt : r < rules.length := by
          by_contra hge
          rw [List.getElem?_eq_none (by omega)] at hgr
          cases hgr
        have hpass := applyRulePass_sliceSyms_append st hinv.linked rule p p'
          hpp' hp' (by
            intro i h1 h2 a b hsa hnext hsb hmatch
            exact no_match_between hinv hle hr_lt (Nat.lt_of_lt_of_le h2 hp') hsa hnext hsb
              (Or.inr ⟨rfl, h1⟩) (by unfold lexLe; omega)
              ⟨rule, hgr, hmatch.1.symm, hmatch.2.symm⟩)
        have hpref : prefixSyms st p ++ sliceSyms st p p' = prefixSyms st p' := by
          rw [prefixSyms, prefixSyms, ← sliceSyms_split st (Nat.zero_le p) hpp']
        simp only [suffixSyms] at hpass ⊢
        rw [hpass, ← List.append_assoc, hpref]

private lemma linkedInv_merge {α : Type*} {st : QueueState α}
    (hinv : LinkedInv st) {left : ℕ} {a b c : α}
    (hright_lt : st.nextPos left < st.len)
    (hsa : st.symbols left = some a)
    (hsb : st.symbols (st.nextPos left) = some b)
    (q' : List (ℕ × ℕ)) :
    LinkedInv
      { len := st.len
        symbols := fun i =>
          if i = st.nextPos left then none
          else if i = left then some c
          else st.symbols i
        nextPos := fun i =>
          if i = left then st.nextPos (st.nextPos left) else st.nextPos i
        prevPos := fun i =>
          if st.nextPos (st.nextPos left) < st.len ∧
             i = st.nextPos (st.nextPos left) then some left
          else st.prevPos i
        queue := q' } := by
  set right := st.nextPos left
  set after := st.nextPos right
  have hleft_lt : left < st.len := by
    by_contra hge
    have hnone := hinv.oob_none left (by omega)
    rw [hsa] at hnone; cases hnone
  have hliveL : st.symbols left ≠ none := by simp [hsa]
  have hliveR : st.symbols right ≠ none := by simp [hsb]
  have hlr : left < right := hinv.next_gt left hleft_lt hliveL
  have hra : right < after := hinv.next_gt right hright_lt hliveR
  have hale : after ≤ st.len := hinv.next_le right hright_lt
  have hgapLR : ∀ k, left < k → k < right → st.symbols k = none :=
    hinv.next_gap left hleft_lt hliveL
  have hgapRA : ∀ k, right < k → k < after → st.symbols k = none :=
    hinv.next_gap right hright_lt hliveR
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> dsimp only
  · intro i hi
    have hneR : i ≠ right := by omega
    have hneL : i ≠ left := by omega
    simp only [hneR, hneL, ↓reduceIte]
    exact hinv.oob_none i hi
  · intro i hi
    split_ifs
    · exact hale
    · exact hinv.next_le i hi
  · intro i hi hlive
    split_ifs with hil
    · subst hil; omega
    · have hneR : i ≠ right := by
        intro heq; subst heq; simp at hlive
      have hlive0 : st.symbols i ≠ none := by
        simpa [hneR, hil] using hlive
      exact hinv.next_gt i hi hlive0
  · intro i hi hlive k hk1 hk2
    have hneR : i ≠ right := by
      intro heq; subst heq; simp at hlive
    by_cases hil : i = left
    · subst i
      simp only [↓reduceIte] at hk2
      by_cases hkr : k = right
      · simp [hkr]
      · have hkl : k ≠ left := by omega
        simp only [hkr, hkl, ↓reduceIte]
        rcases Nat.lt_trichotomy k right with hlt | heq | hgt
        · exact hgapLR k hk1 hlt
        · exact False.elim (hkr heq)
        · exact hgapRA k hgt hk2
    · simp only [hil, ↓reduceIte] at hk2
      have hlive0 : st.symbols i ≠ none := by simpa [hneR, hil] using hlive
      have hnone0 : st.symbols k = none := hinv.next_gap i hi hlive0 k hk1 hk2
      have hkL : k ≠ left := by intro heq; subst heq; rw [hsa] at hnone0; cases hnone0
      have hkR : k ≠ right := by intro heq; subst heq; rw [hsb] at hnone0; cases hnone0
      simp [hkR, hkL, hnone0]
  · intro i hi hlive hnext_lt
    have hneR : i ≠ right := by
      intro heq; subst heq; simp at hlive
    by_cases hil : i = left
    · subst i
      simp only [↓reduceIte] at hnext_lt ⊢
      have haR : after ≠ right := by omega
      have haL : after ≠ left := by omega
      simp only [haR, haL, ↓reduceIte]
      exact hinv.next_live right hright_lt hliveR hnext_lt
    · simp only [hil, ↓reduceIte] at hnext_lt ⊢
      have hlive0 : st.symbols i ≠ none := by simpa [hneR, hil] using hlive
      have hne_nr : st.nextPos i ≠ right := by
        intro heq
        have hprevR : st.prevPos right = some i :=
          linkedInv_prev_of_next hinv hi hlive0 hright_lt heq
        have hprevR2 : st.prevPos right = some left :=
          linkedInv_prev_of_next hinv hleft_lt hliveL hright_lt rfl
        rw [hprevR2] at hprevR
        exact hil (Option.some.inj hprevR).symm
      by_cases hnl : st.nextPos i = left
      · simp [hnl, Nat.ne_of_lt hlr]
      · simp only [hne_nr, hnl, ↓reduceIte]
        exact hinv.next_live i hi hlive0 hnext_lt
  · intro i hi hlive hpnone k hk
    have hneR : i ≠ right := by
      intro heq; subst heq; simp at hlive
    have hneA : ¬ (after < st.len ∧ i = after) := by
      intro h; simp [h] at hpnone
    simp only [hneA, ↓reduceIte] at hpnone
    have hlive0 : st.symbols i ≠ none := by
      by_cases hil : i = left
      · subst i; exact hliveL
      · simpa [hneR, hil] using hlive
    have hnone0 : st.symbols k = none := hinv.prev_none i hi hlive0 hpnone k hk
    have hkL : k ≠ left := by intro heq; subst heq; rw [hsa] at hnone0; cases hnone0
    have hkR : k ≠ right := by intro heq; subst heq; rw [hsb] at hnone0; cases hnone0
    simp [hkR, hkL, hnone0]
  · intro i j hi hlive hpsome
    have hneR : i ≠ right := by
      intro heq; subst heq; simp at hlive
    by_cases hia : after < st.len ∧ i = after
    · rw [if_pos hia] at hpsome
      rcases hia with ⟨_, rfl⟩
      rcases Option.some.inj hpsome with rfl
      refine ⟨by omega, ?_, ?_⟩
      · have hne : left ≠ right := by omega
        simp [hne]
      · intro k hk1 hk2
        by_cases hkr : k = right
        · simp [hkr]
        · have hkl : k ≠ left := by omega
          simp only [hkr, hkl, ↓reduceIte]
          rcases Nat.lt_trichotomy k right with hlt | heq | hgt
          · exact hgapLR k hk1 hlt
          · exact False.elim (hkr heq)
          · exact hgapRA k hgt hk2
    · rw [if_neg hia] at hpsome
      have hlive0 : st.symbols i ≠ none := by
        by_cases hil : i = left
        · subst i; exact hliveL
        · simpa [hneR, hil] using hlive
      rcases hinv.prev_some i j hi hlive0 hpsome with ⟨hji, hsj0, hgap0⟩
      have hjR : j ≠ right := by
        intro heq; subst heq
        have hni : after = i :=
          linkedInv_next_of_prev hinv hi hlive0 hpsome
        exact hia ⟨hni ▸ hi, hni.symm⟩
      refine ⟨hji, ?_, ?_⟩
      · by_cases hjl : j = left
        · simp [hjl, Nat.ne_of_lt hlr]
        · simp [hjR, hjl, hsj0]
      · intro k hk1 hk2
        have hnone0 : st.symbols k = none := hgap0 k hk1 hk2
        have hkL : k ≠ left := by intro heq; subst heq; rw [hsa] at hnone0; cases hnone0
        have hkR : k ≠ right := by intro heq; subst heq; rw [hsb] at hnone0; cases hnone0
        simp [hkR, hkL, hnone0]

private lemma mem_pushLater_of_eq {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank atPos : ℕ) (a b : α) (q : List (ℕ × ℕ))
    {later : ℕ} (h : ruleAfter rules a b rank = some later) :
    (later, atPos) ∈ pushLater rules rank atPos a b q := by
  simp [pushLater, h]

private lemma mem_pushLater_of_mem {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank atPos : ℕ) (a b : α) (q : List (ℕ × ℕ))
    {e : ℕ × ℕ} (he : e ∈ q) :
    e ∈ pushLater rules rank atPos a b q := by
  unfold pushLater
  cases ruleAfter rules a b rank with
  | none => exact he
  | some later => exact List.mem_cons_of_mem _ he

private lemma pushLater_bounds {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank atPos len p : ℕ) (a b : α)
    (q : List (ℕ × ℕ)) (hat : atPos < len)
    (hq : ∀ e ∈ q, e.1 < rules.length ∧ e.2 < len ∧ lexLe (rank, p) e) :
    ∀ e ∈ pushLater rules rank atPos a b q,
      e.1 < rules.length ∧ e.2 < len ∧ lexLe (rank, p) e := by
  unfold pushLater
  cases hra : ruleAfter rules a b rank with
  | none => exact hq
  | some later =>
      have hspec := (firstRuleFrom_eq_some_iff rules a b (rank + 1) later).mp hra
      intro e he
      rcases List.mem_cons.mp he with rfl | he
      · exact ⟨hspec.2.1, hat, Or.inl (by omega)⟩
      · exact hq e he

private lemma step_preserves_inv {α : Type*} [DecidableEq α]
    {rules : List (MergeRule α)} (hnsl : NoSelfLeft rules)
    {st : QueueState α} {r p : ℕ} (hinv : QueueInv rules st r p)
    (hq : st.queue ≠ []) :
    ∃ r' p', QueueInv rules (queueStep rules st) r' p' ∧
      finishFrom rules r p st = finishFrom rules r' p' (queueStep rules st) := by
  unfold queueStep queueStepBy
  cases hpop : popBy (fun x y => decide (lexLe x y)) st.queue with
  | none =>
      exact False.elim (hq ((popBy_eq_none_iff st.queue).mp hpop))
  | some pair =>
      rcases pair with ⟨⟨rank, left⟩, qRest⟩
      dsimp only
      have hmem_pop : (rank, left) ∈ st.queue := (popBy_mem hpop _).mpr (Or.inl rfl)
      have hb_pop := hinv.q_bounds (rank, left) hmem_pop
      have hmin : ∀ e ∈ st.queue, lexLe (rank, left) e := popMin_min hpop
      have hadv := advanceCursor hinv (Nat.le_of_lt hb_pop.1) (Nat.le_of_lt hb_pop.2.1)
        hb_pop.2.2 hmin
      rcases hadv with ⟨hinvA, hfinA⟩
      have hget : rules[rank]? = some rules[rank] := List.getElem?_eq_getElem hb_pop.1
      rw [hget]
      set rule := rules[rank]
      have hne_left : rule.merged ≠ rule.left := hnsl rule (List.getElem_mem hb_pop.1)
      have hqRest_bounds :
          ∀ e ∈ qRest, e.1 < rules.length ∧ e.2 < st.len ∧ lexLe (rank, left) e := by
        intro e he
        exact hinvA.q_bounds e ((popBy_mem hpop e).mpr (Or.inr he))
      dsimp only
      by_cases hcond :
          st.nextPos left < st.len ∧ st.symbols left = some rule.left ∧
          st.symbols (st.nextPos left) = some rule.right
      · rw [if_pos hcond]
        rcases hcond with ⟨hright_lt, hsymL, hsymR⟩
        set right := st.nextPos left
        set after := st.nextPos right
        set syms' : ℕ → Option α := fun i =>
          if i = right then none
          else if i = left then some rule.merged
          else st.symbols i
        set next' : ℕ → ℕ := fun i =>
          if i = left then after else st.nextPos i
        set prev' : ℕ → Option ℕ := fun i =>
          if after < st.len ∧ i = after then some left else st.prevPos i
        set q1 := pushRightPair rules rank left after st.len rule.merged syms' qRest
        set q2 := pushLeftPair rules rank (st.prevPos left) rule.merged syms' q1
        set st' : QueueState α :=
          { len := st.len, symbols := syms', nextPos := next',
            prevPos := prev', queue := q2 }
        have hlr : left < right := hinvA.linked.next_gt left hb_pop.2.1 (by simp [hsymL])
        have hra : right < after := hinvA.linked.next_gt right hright_lt (by simp [hsymR])
        have hgapLR : ∀ k, left < k → k < right → st.symbols k = none :=
          hinvA.linked.next_gap left hb_pop.2.1 (by simp [hsymL])
        have hlinked' : LinkedInv st' :=
          linkedInv_merge hinvA.linked hright_lt hsymL hsymR q2
        have hq1_bounds :
            ∀ e ∈ q1, e.1 < rules.length ∧ e.2 < st.len ∧ lexLe (rank, left) e := by
          dsimp only [q1, pushRightPair]
          by_cases ha_lt : after < st.len
          · rw [if_pos ha_lt]
            cases syms' after with
            | none => exact hqRest_bounds
            | some s =>
                exact pushLater_bounds rules rank left st.len left rule.merged s qRest
                  hb_pop.2.1 hqRest_bounds
          · rw [if_neg ha_lt]
            exact hqRest_bounds
        have hq2_bounds :
            ∀ e ∈ q2, e.1 < rules.length ∧ e.2 < st.len ∧ lexLe (rank, left) e := by
          dsimp only [q2, pushLeftPair]
          cases hpL : st.prevPos left with
          | none => exact hq1_bounds
          | some before =>
              dsimp only
              have hblt : before < left :=
                (hinvA.linked.prev_some left before hb_pop.2.1 (by simp [hsymL]) hpL).1
              cases syms' before with
              | none => exact hq1_bounds
              | some s =>
                  exact pushLater_bounds rules rank before st.len left s rule.merged q1
                    (Nat.lt_trans hblt hb_pop.2.1) hq1_bounds
        have hq1_sub_q2 : ∀ e ∈ q1, e ∈ q2 := by
          intro e he
          dsimp only [q2, pushLeftPair]
          cases st.prevPos left with
          | none => exact he
          | some before =>
              dsimp only
              cases syms' before with
              | none => exact he
              | some s => exact mem_pushLater_of_mem rules rank before s rule.merged q1 he
        have hqRest_sub_q1 : ∀ e ∈ qRest, e ∈ q1 := by
          intro e he
          dsimp only [q1, pushRightPair]
          by_cases ha_lt : after < st.len
          · rw [if_pos ha_lt]
            cases syms' after with
            | none => exact he
            | some s => exact mem_pushLater_of_mem rules rank left rule.merged s qRest he
          · rw [if_neg ha_lt]
            exact he
        have hinv' : QueueInv rules st' rank left := by
          refine ⟨hlinked', Nat.le_of_lt hb_pop.1, Nat.le_of_lt hb_pop.2.1, hq2_bounds, ?_⟩
          intro i a b rk2 hi hsa' hnext' hsb' hfr2
          have hiR : i ≠ right := by
            intro heq; subst heq; simp [st', syms'] at hsa'
          by_cases hiL : i = left
          · subst i
            have ha_eq : a = rule.merged := by
              have : some rule.merged = some a := by simpa [st', syms', hiR] using hsa'
              exact (Option.some.inj this).symm
            subst ha_eq
            have hnext_eq : st'.nextPos left = after := by simp [st', next']
            have ha_lt : after < st.len := hnext_eq ▸ hnext'
            have hsb_eq : syms' after = some b := by
              rw [hnext_eq] at hsb'
              exact hsb'
            have hmar : minActiveRank rank left left = rank := by simp [minActiveRank]
            rw [hmar] at hfr2
            have hnot_rank : ¬ ruleMatches rules rank rule.merged b := by
              rintro ⟨r0, hg0, hml, _⟩
              rw [hget] at hg0
              rcases Option.some.inj hg0 with rfl
              exact hne_left hml.symm
            rw [firstRuleFrom_step_of_not_match rules rule.merged b rank hnot_rank] at hfr2
            have hmem1 : (rk2, left) ∈ q1 := by
              dsimp only [q1, pushRightPair]
              rw [if_pos ha_lt, hsb_eq]
              exact mem_pushLater_of_eq rules rank left rule.merged b qRest hfr2
            exact hq1_sub_q2 _ hmem1
          · have hnext_eq : st'.nextPos i = st.nextPos i := by simp [st', next', hiL]
            have hnext_lt : st.nextPos i < st.len := hnext_eq ▸ hnext'
            rw [hnext_eq] at hsb'
            have hsa0 : st.symbols i = some a := by simpa [st', syms', hiR, hiL] using hsa'
            have hnjR : st.nextPos i ≠ right := by
              intro heq
              rw [heq] at hsb'
              simp [st', syms'] at hsb'
            by_cases hnjL : st.nextPos i = left
            · have hlr_ne : left ≠ right := Nat.ne_of_lt hlr
              have hb_eq : b = rule.merged := by
                have : some rule.merged = some b := by
                  simpa [st', syms', hnjL, hlr_ne] using hsb'
                exact (Option.some.inj this).symm
              subst hb_eq
              have hprevL : st.prevPos left = some i :=
                linkedInv_prev_of_next hinvA.linked hi (by simp [hsa0]) hb_pop.2.1 hnjL
              have hilt : i < left := hnjL ▸ hinvA.linked.next_gt i hi (by simp [hsa0])
              have hmar : minActiveRank rank left i = rank + 1 := by
                simp [minActiveRank, hilt]
              rw [hmar] at hfr2
              have hs_before : syms' i = some a := by simpa [st'] using hsa'
              dsimp only [st', q2, pushLeftPair]
              rw [hprevL]
              dsimp only
              rw [hs_before]
              dsimp only
              exact mem_pushLater_of_eq rules rank i a rule.merged q1 hfr2
            · have hsb0 : st.symbols (st.nextPos i) = some b := by
                simpa [st', syms', hnjR, hnjL] using hsb'
              have hmem0 : (rk2, i) ∈ st.queue :=
                hinvA.q_complete i a b rk2 hi hsa0 hnext_lt hsb0 hfr2
              have hne_pair : (rk2, i) ≠ (rank, left) := fun h =>
                hiL (Prod.mk.inj h).2
              have hmemR : (rk2, i) ∈ qRest :=
                ((popBy_mem hpop _).mp hmem0).resolve_left hne_pair
              exact hq1_sub_q2 _ (hqRest_sub_q1 _ hmemR)
        refine ⟨rank, left, hinv', ?_⟩
        rw [hfinA]
        unfold finishFrom
        rw [hget]
        dsimp only
        have hpref_eq : prefixSyms st' left = prefixSyms st left := by
          apply sliceSyms_congr
          intro k _ hk
          have hkr : k ≠ right := by omega
          have hkl : k ≠ left := by omega
          simp [st', syms', hkr, hkl]
        have hsuf_st :
            suffixSyms st left = rule.left :: rule.right :: suffixSyms st (right + 1) := by
          unfold suffixSyms
          rw [sliceSyms_cons st hb_pop.2.1, hsymL,
              sliceSyms_split st (by omega : left + 1 ≤ right) (Nat.le_of_lt hright_lt),
              sliceSyms_all_none st (fun k h1 h2 => hgapLR k (by omega) h2),
              List.nil_append, sliceSyms_cons st hright_lt, hsymR]
        have hsuf_st' :
            suffixSyms st' left = rule.merged :: suffixSyms st (right + 1) := by
          unfold suffixSyms
          have hlen' : left < st'.len := hb_pop.2.1
          have hLneR : left ≠ right := by omega
          rw [sliceSyms_cons st' hlen']
          have hsL' : st'.symbols left = some rule.merged := by simp [st', syms', hLneR]
          have hright1 : right + 1 ≤ st'.len := hright_lt
          rw [hsL', sliceSyms_split st' (by omega : left + 1 ≤ right + 1) hright1]
          have hmid_nil : sliceSyms st' (left + 1) (right + 1) = [] := by
            apply sliceSyms_all_none
            intro k hk1 hk2
            by_cases hkr : k = right
            · simp [st', syms', hkr]
            · have hkl : k ≠ left := by omega
              simp only [st', syms', hkr, hkl, ↓reduceIte]
              exact hgapLR k (by omega) (by omega)
          have htail_eq : sliceSyms st' (right + 1) st'.len = sliceSyms st (right + 1) st.len := by
            apply sliceSyms_congr
            intro k hk1 _
            have hkr : k ≠ right := by omega
            have hkl : k ≠ left := by omega
            simp [st', syms', hkr, hkl]
          rw [hmid_nil, List.nil_append, htail_eq]
        rw [hpref_eq, hsuf_st, hsuf_st', applyRulePass, if_pos ⟨rfl, rfl⟩,
            applyRulePass_cons_ne_left rule hne_left]
      · rw [if_neg hcond]
        refine ⟨rank, left, ?_, ?_⟩
        · have hlinked_noop : LinkedInv { st with queue := qRest } :=
            ⟨hinvA.linked.oob_none, hinvA.linked.next_le, hinvA.linked.next_gt,
             hinvA.linked.next_gap, hinvA.linked.next_live,
             hinvA.linked.prev_none, hinvA.linked.prev_some⟩
          refine ⟨hlinked_noop, hinvA.r_le, hinvA.p_le, hqRest_bounds, ?_⟩
          intro i a b rk2 hi hsa hnext hsb hfr2
          have hmem := hinvA.q_complete i a b rk2 hi hsa hnext hsb hfr2
          have hne : (rk2, i) ≠ (rank, left) := by
            intro heq
            rcases Prod.mk.inj heq with ⟨hrk_eq, hi_eq⟩
            subst rk2; subst i
            have hspec := (firstRuleFrom_eq_some_iff rules a b _ rank).mp hfr2
            rcases hspec.2.2.1 with ⟨r0, hg0, hml, hmr⟩
            rw [hget] at hg0
            rcases Option.some.inj hg0 with rfl
            exact hcond ⟨hnext, hml ▸ hsa, hmr ▸ hsb⟩
          exact ((popBy_mem hpop _).mp hmem).resolve_left hne
        · exact hfinA

private lemma queueLoop_eq_finishFrom {α : Type*} [DecidableEq α]
    {rules : List (MergeRule α)} (hnsl : NoSelfLeft rules)
    {st : QueueState α} {r p : ℕ} (hinv : QueueInv rules st r p) :
    liveSymbols (queueLoop rules st) = finishFrom rules r p st := by
  induction hm : queueMeasure st using Nat.strong_induction_on generalizing st r p with
  | h m ih =>
      unfold queueLoop
      rw [queueLoopBy]
      by_cases hq : st.queue = []
      · rw [if_pos hq]
        rcases Nat.eq_or_lt_of_le hinv.r_le with rfl | hlt
        · unfold finishFrom
          rw [List.getElem?_eq_none (Nat.le_refl rules.length)]
        · have hadv := advanceCursor hinv (Nat.le_refl rules.length) (Nat.zero_le st.len)
            (Or.inl hlt) (by intro e he; rw [hq] at he; cases he)
          rw [hadv.2]
          unfold finishFrom
          rw [List.getElem?_eq_none (Nat.le_refl rules.length)]
      · rw [if_neg hq]
        have hlt := queueMeasure_stepBy_lt (fun x y => decide (lexLe x y)) rules st hq
        rw [hm] at hlt
        rcases step_preserves_inv hnsl hinv hq with ⟨r', p', hinv', hfin⟩
        rw [hfin]
        exact ih _ hlt hinv' rfl

private lemma initState_inv {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (tokens : List α) :
    QueueInv rules (initState rules tokens) 0 0 := by
  refine ⟨?_, Nat.zero_le _, Nat.zero_le _, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> dsimp only [initState]
    · intro i hi; exact List.getElem?_eq_none hi
    · intro i hi; omega
    · intro i _ _; omega
    · intro i _ _ k hk1 hk2; omega
    · intro i _ _ hlt
      rw [List.getElem?_eq_getElem hlt]; simp
    · intro i _ _ hp k hk
      by_cases h0 : i = 0
      · omega
      · rw [if_neg h0] at hp; cases hp
    · intro i j hi _ hp
      by_cases h0 : i = 0
      · rw [if_pos h0] at hp; cases hp
      · rw [if_neg h0] at hp
        have hj : j = i - 1 := (Option.some.inj hp).symm
        subst j
        refine ⟨by omega, ?_, ?_⟩
        · rw [List.getElem?_eq_getElem (by omega)]; simp
        · intro k hk1 hk2; omega
  · intro e he
    simp only [initState, List.mem_filterMap, List.mem_range] at he ⊢
    rcases he with ⟨i, hilt, hfm⟩
    cases hti : tokens[i]? with
    | none => simp [hti] at hfm
    | some a =>
        cases hti1 : tokens[i + 1]? with
        | none => simp [hti, hti1] at hfm
        | some b =>
            simp only [hti, hti1] at hfm
            cases hfr : firstRule rules a b with
            | none => simp [hfr] at hfm
            | some r =>
                simp only [hfr, Option.map_some, Option.some.injEq] at hfm
                subst e
                have hspec := (firstRuleFrom_eq_some_iff rules a b 0 r).mp hfr
                refine ⟨hspec.2.1, by omega, ?_⟩
                rcases Nat.eq_zero_or_pos r with rfl | hpos
                · exact Or.inr ⟨rfl, Nat.zero_le i⟩
                · exact Or.inl hpos
  · intro i a b rk hi hsa hnext hsb hfr
    simp only [initState, List.mem_filterMap, List.mem_range] at hnext hsa hsb ⊢
    have hmar : minActiveRank 0 0 i = 0 := by simp [minActiveRank]
    rw [hmar] at hfr
    refine ⟨i, by omega, ?_⟩
    simp [hsa, hsb, firstRule, hfr]

private lemma range'_succ_map (lo n : ℕ) :
    List.range' (lo + 1) n = (List.range' lo n).map (· + 1) := by
  induction n generalizing lo with
  | zero => rfl
  | succ n ih =>
      rw [List.range'_succ, List.range'_succ, List.map_cons, ih]

private lemma initState_liveSymbols {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (tokens : List α) :
    liveSymbols (initState rules tokens) = tokens := by
  unfold liveSymbols initState
  simp only
  induction tokens with
  | nil => rfl
  | cons x xs ih =>
      rw [List.length_cons, List.range_eq_range', List.range'_succ]
      simp only [List.filterMap_cons, List.getElem?_cons_zero]
      congr 1
      rw [range'_succ_map 0 xs.length, List.filterMap_map]
      simpa [Function.comp, List.range_eq_range'] using ih

private lemma initState_finishFrom {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (tokens : List α) :
    finishFrom rules 0 0 (initState rules tokens) = applyRules rules tokens := by
  unfold finishFrom
  cases rules with
  | nil =>
      simpa [applyRules] using initState_liveSymbols [] tokens
  | cons r rs =>
      simp only [List.getElem?_cons_zero, List.drop_succ_cons, List.drop_zero,
        applyRules_cons]
      have hpref : prefixSyms (initState (r :: rs) tokens) 0 = [] :=
        sliceSyms_empty _ (Nat.le_refl 0)
      have hsuf : suffixSyms (initState (r :: rs) tokens) 0 = tokens := by
        rw [suffixSyms, sliceSyms_zero_len, initState_liveSymbols]
      rw [hpref, List.nil_append, hsuf]

private lemma filterMap_length_le {α β : Type*} (l : List α) (f : α → Option β) :
    (l.filterMap f).length ≤ l.length := by
  induction l with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
      cases hf : f x <;> simp [hf] <;> omega

private lemma initState_measure_le {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (tokens : List α) :
    queueMeasure (initState rules tokens) ≤ 3 * tokens.length := by
  unfold queueMeasure liveCount
  rw [initState_liveSymbols]
  have hqlen : (initState rules tokens).queue.length ≤ tokens.length - 1 := by
    unfold initState
    simp only
    exact Nat.le_trans (filterMap_length_le _ _) (by simp)
  omega

/-! ### 7. Main equivalence, termination, and unknown-token theorems -/

/-- **Main token-merge equivalence.** For every rule list with `NoSelfLeft` and
    every token sequence, the indexed priority-queue merge loop produces the
    exact same token sequence as applying each rule in list order, left to
    right. -/
theorem queue_merges_eq_passes {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (hnsl : NoSelfLeft rules) (tokens : List α) :
    queueMerge rules tokens = applyRules rules tokens := by
  unfold queueMerge
  rw [queueLoop_eq_finishFrom hnsl (initState_inv rules tokens)]
  exact initState_finishFrom rules tokens

/-- **Main vocabulary-ID equivalence.** Mapping the merged tokens through
    `vocab` with fallback `unk` yields the exact same token-ID sequence as the
    one-pass-per-rule reference encoder. -/
theorem queue_token_ids_eq_passes {α β : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (hnsl : NoSelfLeft rules)
    (vocab : α → Option β) (unk : β) (tokens : List α) :
    queueTokenIds rules vocab unk tokens = refTokenIds rules vocab unk tokens := by
  unfold queueTokenIds refTokenIds
  rw [queue_merges_eq_passes rules hnsl tokens]

/-- **Explicit termination with linear step bound.** Starting from
    `initState rules tokens`, iterating `queueStep` reaches an empty queue in
    at most `3 * tokens.length` steps, with live symbols equal to
    `applyRules rules tokens`. -/
theorem queue_terminates {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (hnsl : NoSelfLeft rules) (tokens : List α) :
    ∃ k ≤ 3 * tokens.length,
      ((queueStep rules)^[k] (initState rules tokens)).queue = [] ∧
      liveSymbols ((queueStep rules)^[k] (initState rules tokens)) =
        applyRules rules tokens := by
  rcases queueLoopBy_exists_iter (fun x y => decide (lexLe x y)) rules
    (initState rules tokens) with ⟨k, hk, heq⟩
  refine ⟨k, Nat.le_trans hk (initState_measure_le rules tokens), ?_, ?_⟩
  · change ((queueStepBy (fun x y => decide (lexLe x y)) rules)^[k]
      (initState rules tokens)).queue = []
    rw [heq]
    exact queueLoopBy_queue_nil _ rules _
  · change liveSymbols ((queueStepBy (fun x y => decide (lexLe x y)) rules)^[k]
      (initState rules tokens)) = applyRules rules tokens
    rw [heq]
    exact queue_merges_eq_passes rules hnsl tokens

/-- **Length preservation (no token dropped).** The emitted ID sequence has the
    exact same length as the merged token sequence. -/
theorem queue_token_ids_length {α β : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (hnsl : NoSelfLeft rules)
    (vocab : α → Option β) (unk : β) (tokens : List α) :
    (queueTokenIds rules vocab unk tokens).length =
      (applyRules rules tokens).length := by
  rw [queue_token_ids_eq_passes rules hnsl vocab unk tokens]
  simp [refTokenIds, mapVocab]

/-- **Unknown tokens map to `unk`.** Any merged token absent from `vocab`
    becomes `unk` at its exact index and is never dropped. -/
theorem queue_unknown_maps_to_unk {α β : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (hnsl : NoSelfLeft rules)
    (vocab : α → Option β) (unk : β) (tokens : List α)
    (i : ℕ) (tok : α)
    (htok : (applyRules rules tokens)[i]? = some tok)
    (hunk : vocab tok = none) :
    (queueTokenIds rules vocab unk tokens)[i]? = some unk := by
  rw [queue_token_ids_eq_passes rules hnsl vocab unk tokens]
  simp [refTokenIds, mapVocab, List.getElem?_map, htok, hunk]

/-- **Known tokens map to their vocabulary ID.** Any merged token present in
    `vocab` maps to its vocabulary ID at its exact index. -/
theorem queue_known_maps_to_id {α β : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (hnsl : NoSelfLeft rules)
    (vocab : α → Option β) (unk : β) (tokens : List α)
    (i : ℕ) (tok : α) (id : β)
    (htok : (applyRules rules tokens)[i]? = some tok)
    (hk : vocab tok = some id) :
    (queueTokenIds rules vocab unk tokens)[i]? = some id := by
  rw [queue_token_ids_eq_passes rules hnsl vocab unk tokens]
  simp [refTokenIds, mapVocab, List.getElem?_map, htok, hk]

/-- Byte-sequence merge rules `(a, b) ↦ a ++ b` over `List ℕ` bytes. -/
def byteRules (pairs : List (List ℕ × List ℕ)) : List (MergeRule (List ℕ)) :=
  pairs.map fun p => ⟨p.1, p.2, p.1 ++ p.2⟩

/-- Lift a raw byte sequence into singleton byte tokens (models `to_bytes`). -/
def initByteTokens (bytes : List ℕ) : List (List ℕ) :=
  bytes.map fun b => [b]

/-- **Byte-string BPE equivalence.** When every rule pair `(a, b)` has a
    non-empty right token (`b ≠ []`), `a ++ b ≠ a` holds automatically, so the
    priority-queue encoder matches one-pass-per-rule for every rule list and
    every byte sequence. -/
theorem queue_byte_ids_eq_passes (pairs : List (List ℕ × List ℕ))
    (hne : ∀ p ∈ pairs, p.2 ≠ [])
    (vocab : List ℕ → Option ℕ) (unk : ℕ) (bytes : List ℕ) :
    queueTokenIds (byteRules pairs) vocab unk (initByteTokens bytes) =
      refTokenIds (byteRules pairs) vocab unk (initByteTokens bytes) := by
  apply queue_token_ids_eq_passes
  intro r hr
  simp only [byteRules, List.mem_map] at hr
  rcases hr with ⟨p, hp, rfl⟩
  intro heq
  have hlen := congrArg List.length heq
  simp only [List.length_append] at hlen
  have hpos : 0 < p.2.length := List.length_pos_of_ne_nil (hne p hp)
  omega

/-! ### 8. Concrete witnesses -/

/-- Witness 1: overlapping identical tokens merge left-to-right (`[0,0,0] ↦ [1,0]`). -/
example :
    queueTokenIds [⟨0, 0, 1⟩] (fun n => some (n + 10)) 0 [0, 0, 0] = [11, 10] ∧
    refTokenIds [⟨0, 0, 1⟩] (fun n => some (n + 10)) 0 [0, 0, 0] = [11, 10] := by
  have hq : queueTokenIds [⟨0, 0, 1⟩] (fun n => some (n + 10)) 0 [0, 0, 0] = [11, 10] := by
    unfold queueTokenIds queueMerge queueLoop
    rw [queueLoopBy_eq_iter _ _ _ 2 (by decide)]
    decide
  exact ⟨hq, by decide⟩

/-- Witness 2: duplicate rule pair, earlier rule before its parts exist, and
    merged token missing from `vocab` mapped to `unk = 99`. -/
example :
    queueTokenIds [⟨3, 2, 4⟩, ⟨0, 1, 3⟩, ⟨3, 2, 5⟩]
      (fun n => if n ≤ 4 then some (n + 10) else none) 99 [0, 1, 2] = [99] ∧
    refTokenIds [⟨3, 2, 4⟩, ⟨0, 1, 3⟩, ⟨3, 2, 5⟩]
      (fun n => if n ≤ 4 then some (n + 10) else none) 99 [0, 1, 2] = [99] := by
  have hq : queueTokenIds [⟨3, 2, 4⟩, ⟨0, 1, 3⟩, ⟨3, 2, 5⟩]
      (fun n => if n ≤ 4 then some (n + 10) else none) 99 [0, 1, 2] = [99] := by
    unfold queueTokenIds queueMerge queueLoop
    rw [queueLoopBy_eq_iter _ _ _ 2 (by decide)]
    decide
  exact ⟨hq, by decide⟩

/-- Witness 3: competing rules apply in list order (`(0,1)↦3` before `(1,2)↦4`). -/
example :
    queueTokenIds [⟨0, 1, 3⟩, ⟨1, 2, 4⟩] (fun n => some (n + 10)) 0 [0, 1, 2] = [13, 12] ∧
    refTokenIds [⟨0, 1, 3⟩, ⟨1, 2, 4⟩] (fun n => some (n + 10)) 0 [0, 1, 2] = [13, 12] := by
  have hq : queueTokenIds [⟨0, 1, 3⟩, ⟨1, 2, 4⟩] (fun n => some (n + 10)) 0 [0, 1, 2] =
      [13, 12] := by
    unfold queueTokenIds queueMerge queueLoop
    rw [queueLoopBy_eq_iter _ _ _ 2 (by decide)]
    decide
  exact ⟨hq, by decide⟩

/-- Witness 4: byte-sequence BPE concatenation over `List ℕ` byte tokens. -/
example :
    queueTokenIds (byteRules [([97], [98]), ([97, 98], [97, 98])])
      (fun bs => if bs = [97, 98, 97, 98] then some 300 else none) 0
      (initByteTokens [97, 98, 97, 98]) = [300] ∧
    refTokenIds (byteRules [([97], [98]), ([97, 98], [97, 98])])
      (fun bs => if bs = [97, 98, 97, 98] then some 300 else none) 0
      (initByteTokens [97, 98, 97, 98]) = [300] := by
  have hq : queueTokenIds (byteRules [([97], [98]), ([97, 98], [97, 98])])
      (fun bs => if bs = [97, 98, 97, 98] then some 300 else none) 0
      (initByteTokens [97, 98, 97, 98]) = [300] := by
    unfold queueTokenIds queueMerge queueLoop
    rw [queueLoopBy_eq_iter _ _ _ 3 (by decide)]
    decide
  exact ⟨hq, by decide⟩

/-! ### 9. Planted-fault refutations (every fault makes the statement FALSE) -/

private lemma eraseIdx_replicate_append {α : Type*} (k : ℕ) (x y : α) :
    (List.replicate k x ++ [y]).eraseIdx k = List.replicate k x := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [List.replicate_succ, List.cons_append, List.eraseIdx_cons_succ, ih]

/-- Fault 1 (a rule skipped): skipping any rule index `k` from `rules` makes
    the equivalence claim FALSE. -/
theorem fault_skip_rule_refutes_equiv (k : ℕ) :
    ¬ (∀ (rules : List (MergeRule ℕ)), NoSelfLeft rules →
        ∀ (vocab : ℕ → Option ℕ) (unk : ℕ) (tokens : List ℕ),
          queueTokenIds (rules.eraseIdx k) vocab unk tokens =
            refTokenIds rules vocab unk tokens) := by
  intro hall
  let rules : List (MergeRule ℕ) :=
    List.replicate k ⟨9, 9, 8⟩ ++ [⟨0, 1, 2⟩]
  have hnsl : NoSelfLeft rules := by
    intro r hr
    simp only [rules, List.mem_append, List.mem_replicate, List.mem_singleton] at hr
    rcases hr with ⟨_, rfl⟩ | rfl <;> decide
  have heq := hall rules hnsl (fun n => some (n + 10)) 0 [0, 1]
  have herase : rules.eraseIdx k = List.replicate k ⟨9, 9, 8⟩ :=
    eraseIdx_replicate_append k (⟨9, 9, 8⟩ : MergeRule ℕ) ⟨0, 1, 2⟩
  have hpass_rep : ∀ m, applyRules (List.replicate m ⟨9, 9, 8⟩) [0, 1] = [0, 1] := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih =>
        rw [List.replicate_succ, applyRules_cons]
        simpa [applyRulePass] using ih
  have hnsl_rep : NoSelfLeft (List.replicate k ⟨9, 9, 8⟩) := by
    intro r hr
    rcases List.mem_replicate.mp hr with ⟨_, rfl⟩
    decide
  rw [herase, queue_token_ids_eq_passes _ hnsl_rep] at heq
  have hlhs : refTokenIds (List.replicate k ⟨9, 9, 8⟩) (fun n => some (n + 10)) 0 [0, 1] =
      [10, 11] := by
    simp [refTokenIds, mapVocab, hpass_rep k]
  have hrhs : refTokenIds rules (fun n => some (n + 10)) 0 [0, 1] = [12] := by
    have happ : applyRules rules [0, 1] = [2] := by
      simp only [rules, applyRules, List.foldl_append, List.foldl_cons, List.foldl_nil]
      change applyRulePass ⟨0, 1, 2⟩ (applyRules (List.replicate k ⟨9, 9, 8⟩) [0, 1]) = [2]
      rw [hpass_rep k]
      decide
    simp [refTokenIds, mapVocab, happ]
  rw [hlhs, hrhs] at heq
  cases heq

/-- Faulty comparator that pops higher rank first (a later rule applied first). -/
def revRankLe (x y : ℕ × ℕ) : Bool :=
  decide (y.1 < x.1 ∨ (x.1 = y.1 ∧ x.2 ≤ y.2))

/-- Faulty encoder applying higher-rank (later) rules before earlier rules. -/
def queueTokenIdsMaxRank {α β : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (vocab : α → Option β) (unk : β)
    (tokens : List α) : List β :=
  mapVocab vocab unk (liveSymbols (queueLoopBy revRankLe rules (initState rules tokens)))

/-- Fault 2 (a later rule applied first): popping max rank instead of min rank
    makes the equivalence claim FALSE. -/
theorem fault_later_rule_first_refutes_equiv :
    ¬ (∀ (rules : List (MergeRule ℕ)), NoSelfLeft rules →
        ∀ (vocab : ℕ → Option ℕ) (unk : ℕ) (tokens : List ℕ),
          queueTokenIdsMaxRank rules vocab unk tokens =
            refTokenIds rules vocab unk tokens) := by
  intro hall
  have hnsl : NoSelfLeft ([⟨0, 1, 3⟩, ⟨1, 2, 4⟩] : List (MergeRule ℕ)) := by
    intro r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl <;> decide
  have heq := hall [⟨0, 1, 3⟩, ⟨1, 2, 4⟩] hnsl (fun n => some (n + 10)) 0 [0, 1, 2]
  have hne :
      queueTokenIdsMaxRank [⟨0, 1, 3⟩, ⟨1, 2, 4⟩] (fun n => some (n + 10)) 0 [0, 1, 2] ≠
        refTokenIds [⟨0, 1, 3⟩, ⟨1, 2, 4⟩] (fun n => some (n + 10)) 0 [0, 1, 2] := by
    unfold queueTokenIdsMaxRank
    rw [queueLoopBy_eq_iter _ _ _ 2 (by decide)]
    decide
  exact hne heq

/-- Faulty comparator breaking same-rank ties right-to-left instead of left-to-right. -/
def rightFirstLe (x y : ℕ × ℕ) : Bool :=
  decide (x.1 < y.1 ∨ (x.1 = y.1 ∧ y.2 ≤ x.2))

/-- Faulty encoder breaking same-rank position ties right-to-left. -/
def queueTokenIdsRightFirst {α β : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (vocab : α → Option β) (unk : β)
    (tokens : List α) : List β :=
  mapVocab vocab unk (liveSymbols (queueLoopBy rightFirstLe rules (initState rules tokens)))

/-- Bonus Fault 2b (wrong position tie-breaker): breaking ties right-to-left
    makes the equivalence claim FALSE on overlapping triples `[0, 0, 0]`. -/
theorem fault_right_to_left_refutes_equiv :
    ¬ (∀ (rules : List (MergeRule ℕ)), NoSelfLeft rules →
        ∀ (vocab : ℕ → Option ℕ) (unk : ℕ) (tokens : List ℕ),
          queueTokenIdsRightFirst rules vocab unk tokens =
            refTokenIds rules vocab unk tokens) := by
  intro hall
  have hnsl : NoSelfLeft ([⟨0, 0, 1⟩] : List (MergeRule ℕ)) := by
    intro r hr
    simp only [List.mem_singleton] at hr
    subst hr; decide
  have heq := hall [⟨0, 0, 1⟩] hnsl (fun n => some (n + 10)) 0 [0, 0, 0]
  have hne :
      queueTokenIdsRightFirst [⟨0, 0, 1⟩] (fun n => some (n + 10)) 0 [0, 0, 0] ≠
        refTokenIds [⟨0, 0, 1⟩] (fun n => some (n + 10)) 0 [0, 0, 0] := by
    unfold queueTokenIdsRightFirst
    rw [queueLoopBy_eq_iter _ _ _ 2 (by decide)]
    decide
  exact hne heq

/-- Faulty step function that peeks the minimum queue entry WITHOUT removing it
    (models Fault 3: popped entry not removed). -/
def queueStepNoPop {α : Type*} [DecidableEq α] (rules : List (MergeRule α))
    (st : QueueState α) : QueueState α :=
  match popMin st.queue with
  | none => st
  | some ((rank, left), _) =>
      match rules[rank]? with
      | none => st
      | some rule =>
          let right := st.nextPos left
          if right < st.len ∧ st.symbols left = some rule.left ∧
             st.symbols right = some rule.right then
            let after := st.nextPos right
            let syms' : ℕ → Option α := fun i =>
              if i = right then none
              else if i = left then some rule.merged
              else st.symbols i
            let next' : ℕ → ℕ := fun i =>
              if i = left then after else st.nextPos i
            let prev' : ℕ → Option ℕ := fun i =>
              if after < st.len ∧ i = after then some left else st.prevPos i
            let q1 := pushRightPair rules rank left after st.len rule.merged syms' st.queue
            let q2 := pushLeftPair rules rank (st.prevPos left) rule.merged syms' q1
            { len := st.len
              symbols := syms'
              nextPos := next'
              prevPos := prev'
              queue := q2 }
          else
            st

private lemma pushLater_length_ge {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank atPos : ℕ) (a b : α) (q : List (ℕ × ℕ)) :
    q.length ≤ (pushLater rules rank atPos a b q).length := by
  unfold pushLater
  cases ruleAfter rules a b rank <;> simp

private lemma pushRightPair_length_ge {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank left after len : ℕ) (merged : α)
    (syms : ℕ → Option α) (q : List (ℕ × ℕ)) :
    q.length ≤ (pushRightPair rules rank left after len merged syms q).length := by
  unfold pushRightPair
  by_cases hlt : after < len
  · rw [if_pos hlt]
    cases syms after with
    | none => exact Nat.le_refl _
    | some s => exact pushLater_length_ge rules rank left merged s q
  · rw [if_neg hlt]

private lemma pushLeftPair_length_ge {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (rank : ℕ) (prevLeft : Option ℕ) (merged : α)
    (syms : ℕ → Option α) (q : List (ℕ × ℕ)) :
    q.length ≤ (pushLeftPair rules rank prevLeft merged syms q).length := by
  unfold pushLeftPair
  cases prevLeft with
  | none => exact Nat.le_refl _
  | some before =>
      dsimp only
      cases syms before with
      | none => exact Nat.le_refl _
      | some s => exact pushLater_length_ge rules rank before s merged q

private lemma queueStepNoPop_length_ge {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (st : QueueState α) :
    st.queue.length ≤ (queueStepNoPop rules st).queue.length := by
  unfold queueStepNoPop
  cases popMin st.queue with
  | none => exact Nat.le_refl _
  | some pair =>
      rcases pair with ⟨⟨rank, left⟩, _⟩
      dsimp only
      cases rules[rank]? with
      | none => exact Nat.le_refl _
      | some rule =>
          dsimp only
          by_cases hcond :
              st.nextPos left < st.len ∧ st.symbols left = some rule.left ∧
              st.symbols (st.nextPos left) = some rule.right
          · rw [if_pos hcond]
            exact Nat.le_trans (pushRightPair_length_ge _ _ _ _ _ _ _ _)
              (pushLeftPair_length_ge _ _ _ _ _ _)
          · rw [if_neg hcond]

private lemma queueStepNoPop_iter_length_ge {α : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (st : QueueState α) (k : ℕ) :
    st.queue.length ≤ ((queueStepNoPop rules)^[k] st).queue.length := by
  induction k generalizing st with
  | zero => exact Nat.le_refl _
  | succ k ih =>
      rw [Function.iterate_succ_apply]
      exact Nat.le_trans (queueStepNoPop_length_ge rules st) (ih _)

/-- Fault 3 (popped entry not removed): the queue never empties for any
    step count `k`, so the termination statement is FALSE. -/
theorem fault_no_pop_violates_termination :
    ¬ (∀ (rules : List (MergeRule ℕ)), NoSelfLeft rules →
        ∀ (tokens : List ℕ),
          ∃ k : ℕ, ((queueStepNoPop rules)^[k] (initState rules tokens)).queue = []) := by
  intro hall
  have hnsl : NoSelfLeft ([⟨0, 1, 2⟩] : List (MergeRule ℕ)) := by
    intro r hr
    simp only [List.mem_singleton] at hr
    subst hr; decide
  rcases hall [⟨0, 1, 2⟩] hnsl [0, 1] with ⟨k, hnil⟩
  have hge := queueStepNoPop_iter_length_ge [⟨0, 1, 2⟩] (initState [⟨0, 1, 2⟩] [0, 1]) k
  have hinit : (initState [⟨0, 1, 2⟩] [0, 1]).queue.length = 1 := by decide
  rw [hinit, hnil] at hge
  simp at hge

/-- Faulty ID mapper that drops unknown tokens instead of substituting `unk`. -/
def queueTokenIdsDropUnk {α β : Type*} [DecidableEq α]
    (rules : List (MergeRule α)) (vocab : α → Option β)
    (tokens : List α) : List β :=
  (queueMerge rules tokens).filterMap vocab

/-- Fault 4 (an unknown token dropped): dropping tokens absent from `vocab`
    makes the equivalence claim FALSE. -/
theorem fault_drop_unk_refutes_equiv :
    ¬ (∀ (rules : List (MergeRule ℕ)), NoSelfLeft rules →
        ∀ (vocab : ℕ → Option ℕ) (unk : ℕ) (tokens : List ℕ),
          queueTokenIdsDropUnk rules vocab tokens =
            refTokenIds rules vocab unk tokens) := by
  intro hall
  have hnsl : NoSelfLeft ([⟨0, 1, 2⟩] : List (MergeRule ℕ)) := by
    intro r hr
    simp only [List.mem_singleton] at hr
    subst hr; decide
  let vocab : ℕ → Option ℕ := fun n => if n < 2 then some (n + 10) else none
  have heq := hall [⟨0, 1, 2⟩] hnsl vocab 0 [0, 1]
  have hne :
      queueTokenIdsDropUnk [⟨0, 1, 2⟩] vocab [0, 1] ≠
        refTokenIds [⟨0, 1, 2⟩] vocab 0 [0, 1] := by
    unfold queueTokenIdsDropUnk queueMerge queueLoop
    rw [queueLoopBy_eq_iter _ _ _ 1 (by decide)]
    decide
  exact hne heq

/-- Sharpness of `NoSelfLeft`: if a rule merges `(a, b)` back to `a`, duplicate
    entries in the multiset priority queue can re-fire the same rule at the same
    position, making `queueMerge` diverge from one-pass-per-rule `applyRules`. -/
theorem fault_self_left_sharpness :
    ¬ (∀ (rules : List (MergeRule ℕ)) (tokens : List ℕ),
        queueMerge rules tokens = applyRules rules tokens) := by
  intro hall
  have heq := hall [⟨1, 2, 1⟩, ⟨0, 1, 0⟩] [0, 1, 2, 1]
  have hne :
      queueMerge [⟨1, 2, 1⟩, ⟨0, 1, 0⟩] [0, 1, 2, 1] ≠
        applyRules [⟨1, 2, 1⟩, ⟨0, 1, 0⟩] [0, 1, 2, 1] := by
    unfold queueMerge queueLoop
    rw [queueLoopBy_eq_iter _ _ _ 3 (by decide)]
    decide
  exact hne heq

end ProvableContracts.BpeMergeQueue
