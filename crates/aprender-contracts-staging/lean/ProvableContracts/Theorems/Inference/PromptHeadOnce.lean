import Mathlib.Tactic

/-!
# The output head runs once for a prompt

`forward_tokens_with_cache` (`crates/aprender-serve/src/apr_transformer/forward_with_cache.rs`) runs
the layers for every token of the prompt and the output head only for the last one. Before, the head
ran for every token and all but the last logits were dropped.

`step` stands for the layers: the cache, the position and the token give a new cache and a hidden
state. `head` stands for the head. Both may fail. Nothing is assumed about either, so the theorems
hold for the function with all its roundings, as long as the head changes nothing that a later step
reads: `head` gets the hidden state and returns no cache.
-/

namespace ProvableContracts.PromptHeadOnce

variable {C T H L E : Type*}

/-- Before: the layers and the head for every token; the last logits are kept -/
def everyToken (step : C → ℕ → T → Except E (C × H)) (head : H → Except E L) :
    C → ℕ → List T → L → Except E (C × L)
  | c, _, [], l => .ok (c, l)
  | c, p, t :: ts, _ =>
    match step c p t with
    | .error e => .error e
    | .ok (c, h) =>
      match head h with
      | .error e => .error e
      | .ok l => everyToken step head c (p + 1) ts l

/-- Now: the head only for the last token -/
def lastToken (step : C → ℕ → T → Except E (C × H)) (head : H → Except E L) :
    C → ℕ → List T → L → Except E (C × L)
  | c, _, [], l => .ok (c, l)
  | c, p, [t], _ =>
    match step c p t with
    | .error e => .error e
    | .ok (c, h) =>
      match head h with
      | .error e => .error e
      | .ok l => .ok (c, l)
  | c, p, t :: u :: ts, l =>
    match step c p t with
    | .error e => .error e
    | .ok (c, _) => lastToken step head c (p + 1) (u :: ts) l

/-- Where the old loop gave an answer, the new one gives the same logits and the same cache -/
theorem same_answer (step : C → ℕ → T → Except E (C × H)) (head : H → Except E L) :
    ∀ (ts : List T) (c : C) (p : ℕ) (l : L) (r : C × L),
      everyToken step head c p ts l = .ok r → lastToken step head c p ts l = .ok r
  | [], _, _, _, _, h => h
  | [t], c, p, l, r, h => by
    unfold everyToken at h
    unfold lastToken
    cases hs : step c p t with
    | error e => simp [hs] at h
    | ok x =>
      cases hh : head x.2 with
      | error e => simp [hs, hh] at h
      | ok l' => simpa [hs, hh, everyToken] using h
  | t :: u :: ts, c, p, l, r, h => by
    unfold everyToken at h
    unfold lastToken
    cases hs : step c p t with
    | error e => simp [hs] at h
    | ok x =>
      cases hh : head x.2 with
      | error e => simp [hs, hh] at h
      | ok l' =>
        simp only [hs, hh] at h ⊢
        exact same_answer step head (u :: ts) x.1 (p + 1) l r (by simpa only [everyToken] using h)

/-- With a head that cannot fail the two loops are one function, errors of the layers included -/
theorem same_function (step : C → ℕ → T → Except E (C × H)) (head : H → L) :
    ∀ (ts : List T) (c : C) (p : ℕ) (l : L),
      lastToken step (fun h => .ok (head h)) c p ts l =
        everyToken step (fun h => .ok (head h)) c p ts l
  | [], _, _, _ => rfl
  | [t], c, p, l => by
    unfold everyToken lastToken
    cases step c p t <;> simp [everyToken]
  | t :: u :: ts, c, p, l => by
    unfold everyToken lastToken
    cases hs : step c p t with
    | error e => rfl
    | ok x =>
      simp only
      rw [same_function step head (u :: ts)]
      simp only [everyToken]

/-- A model whose head never works is still refused, for every prompt with a token -/
theorem broken_head_is_refused (step : C → ℕ → T → Except E (C × H)) (head : H → Except E L)
    (broken : ∀ h, ∃ e, head h = .error e) :
    ∀ (ts : List T), ts ≠ [] → ∀ (c : C) (p : ℕ) (l : L),
      ∃ e, lastToken step head c p ts l = .error e
  | [], h, _, _, _ => absurd rfl h
  | [t], _, c, p, l => by
    unfold lastToken
    cases hs : step c p t with
    | error e => exact ⟨e, by simp⟩
    | ok x =>
      obtain ⟨e, he⟩ := broken x.2
      exact ⟨e, by simp [he]⟩
  | t :: u :: ts, _, c, p, l => by
    unfold lastToken
    cases hs : step c p t with
    | error e => exact ⟨e, by simp⟩
    | ok x => exact broken_head_is_refused step head broken (u :: ts) (by simp) x.1 (p + 1) l

/-! ## Cases for a prompt with a cache

The test `prefill_gives_the_proved_cases` reads the same lines. A case is: the length of the prompt,
how much of it the cache already holds, whether the head is broken, and the answer: nothing if the
call is refused, else the length of the cache and the place whose logits come back, if any. -/

/-- The layers as a record: the cache grows by the place of the token, which is also the hidden
state -/
def note (c : List ℕ) (p : ℕ) (_ : Unit) : Except Unit (List ℕ × ℕ) := .ok (c ++ [p], p)

/-- A head that gives back the place, or cannot run -/
def headAt (broken : Bool) (h : ℕ) : Except Unit (List ℕ) := if broken then .error () else .ok [h]

/-- What the model answers to a case -/
def answer (len held : ℕ) (broken : Bool) : List (ℕ × List ℕ) :=
  match lastToken note (headAt broken) (List.range held) held
      (List.replicate (len - held) ()) [] with
  | .ok r => [(r.1.length, r.2)]
  | .error _ => []

def cases : List (ℕ × ℕ × Bool × List (ℕ × List ℕ)) :=
  [
  (0, 0, false, [(0, [])]),
  (1, 0, false, [(1, [0])]),
  (7, 0, false, [(7, [6])]),
  (7, 3, false, [(7, [6])]),
  (7, 7, false, [(7, [])]),
  (1, 0, true, []),
  (7, 3, true, []),
  (7, 7, true, [(7, [])])]

theorem cases_hold : ∀ c ∈ cases, answer c.1 c.2.1 c.2.2.1 = c.2.2.2 := by decide

end ProvableContracts.PromptHeadOnce
