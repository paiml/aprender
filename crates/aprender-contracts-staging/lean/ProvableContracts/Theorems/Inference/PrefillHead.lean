/-!
# Prefill needs the LM head of the last token only

A session feeds the tokens `start, start + 1, .., n - 1` of a turn through the layers, one
at a time. Each step takes the cache, the token and its position, and gives the new cache and
a hidden state, or it fails. The head turns a hidden state into logits; it does not touch the
cache. `prefillAll` runs the head for every token and keeps the newest logits. `prefillLast`
runs it only for the position `p` with `p + 1 = n`.

`prefillLast_eq` proves that both end with the same cache and the same logits, or both fail,
for every start. `prefillLast_heads` counts the runs of the head: one.
-/

namespace ProvableContracts.Inference

variable {C T H L : Type}

/-- What a prefill has so far: the cache, the newest logits and how often the head ran. -/
structure Prefill (C L : Type) where
  cache : C
  logits : Option L
  heads : Nat

/-- The head after every token. -/
def prefillAll (step : C → T → Nat → Option (C × H)) (head : H → L) :
    Nat → List T → Prefill C L → Option (Prefill C L)
  | _, [], s => some s
  | p, t :: ts, s =>
    (step s.cache t p).bind fun r =>
      prefillAll step head (p + 1) ts ⟨r.1, some (head r.2), s.heads + 1⟩

/-- The head only at the position `p` with `p + 1 = n`. -/
def prefillLast (step : C → T → Nat → Option (C × H)) (head : H → L) (n : Nat) :
    Nat → List T → Prefill C L → Option (Prefill C L)
  | _, [], s => some s
  | p, t :: ts, s =>
    (step s.cache t p).bind fun r =>
      prefillLast step head n (p + 1) ts
        (if p + 1 = n then ⟨r.1, some (head r.2), s.heads + 1⟩ else ⟨r.1, s.logits, s.heads⟩)

/-- For at least one token the result does not depend on the logits held before, and both
prefills agree. -/
theorem prefill_agree (step : C → T → Nat → Option (C × H)) (head : H → L) (n : Nat)
    (ts : List T) (hne : ts ≠ []) (p : Nat) (hp : p + ts.length = n) (a b : Prefill C L)
    (hc : a.cache = b.cache) :
    (prefillLast step head n p ts a).map (fun s => (s.cache, s.logits)) =
      (prefillAll step head p ts b).map (fun s => (s.cache, s.logits)) := by
  induction ts generalizing p a b with
  | nil => exact absurd rfl hne
  | cons t ts ih =>
    simp only [prefillLast, prefillAll, hc]
    cases step b.cache t p with
    | none => rfl
    | some r =>
      simp only [Option.bind_some]
      cases ts with
      | nil =>
        have h : p + 1 = n := by simpa using hp
        simp [prefillLast, prefillAll, h]
      | cons u us =>
        have h : p + 1 ≠ n := by simp only [List.length_cons] at hp; omega
        rw [if_neg h]
        exact ih (by simp) (p + 1) (by simp only [List.length_cons] at hp ⊢; omega) _ _ rfl

/-- The tokens from `start` on: same cache, same logits, same failures. -/
theorem prefillLast_eq (step : C → T → Nat → Option (C × H)) (head : H → L)
    (tokens : List T) (start : Nat) (hs : start ≤ tokens.length) (c : C) :
    (prefillLast step head tokens.length start (tokens.drop start) ⟨c, none, 0⟩).map
        (fun s => (s.cache, s.logits)) =
      (prefillAll step head start (tokens.drop start) ⟨c, none, 0⟩).map
        (fun s => (s.cache, s.logits)) := by
  by_cases h : tokens.drop start = []
  · rw [h]; rfl
  · exact prefill_agree step head _ _ h start (by rw [List.length_drop]; omega) _ _ rfl

/-- A prefill of at least one token that does not fail runs the head once. -/
theorem prefillLast_heads (step : C → T → Nat → Option (C × H)) (head : H → L) (n : Nat)
    (ts : List T) (hne : ts ≠ []) (p : Nat) (hp : p + ts.length = n) (a s : Prefill C L)
    (h : prefillLast step head n p ts a = some s) : s.heads = a.heads + 1 := by
  induction ts generalizing p a with
  | nil => exact absurd rfl hne
  | cons t ts ih =>
    simp only [prefillLast] at h
    cases hr : step a.cache t p with
    | none => simp [hr] at h
    | some r =>
      simp only [hr, Option.bind_some] at h
      cases ts with
      | nil =>
        have h1 : p + 1 = n := by simpa using hp
        simp only [prefillLast, if_pos h1, Option.some.injEq] at h
        rw [← h]
      | cons u us =>
        have h1 : p + 1 ≠ n := by simp only [List.length_cons] at hp; omega
        rw [if_neg h1] at h
        exact ih (by simp) (p + 1) (by simp only [List.length_cons] at hp ⊢; omega)
          ⟨r.1, a.logits, a.heads⟩ h

end ProvableContracts.Inference
