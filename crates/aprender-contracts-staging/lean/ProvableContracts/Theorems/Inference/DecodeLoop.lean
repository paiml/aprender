import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# When an answer ends, and why

The decode loop of a Qwen4 file feeds the prompt, picks a token, and goes on until a stop token is
picked or the budget is used up. What it picks depends on the tokens fed so far and on nothing else
(a seeded draw counts them), so `pick` is a function of that list: any model, any sampler.
-/

namespace ProvableContracts.Inference.DecodeLoop

/-- `run_timed_phases_streaming_stops`: `n` tokens of the budget are left, `gen` is made -/
def goOn (pick : List ℕ → ℕ) (stops prompt : List ℕ) : ℕ → List ℕ → List ℕ
  | 0, gen => gen
  | n + 1, gen =>
    if pick (prompt ++ gen) ∈ stops then gen
    else goOn pick stops prompt n (gen ++ [pick (prompt ++ gen)])

/-- The answer to a prompt -/
def answer (pick : List ℕ → ℕ) (stops prompt : List ℕ) (budget : ℕ) : List ℕ :=
  goOn pick stops prompt budget []

/-- The budget: `max_tokens`, or what the prompt leaves of the context if that is less -/
def budget (maxTokens ctx promptLength : ℕ) : ℕ := min maxTokens (ctx - promptLength)

inductive Reason
  | stop | length
  deriving DecidableEq

/-- `finish_reason`: it sees only how long the answer is -/
def reason (generated maxTokens ctx promptLength : ℕ) : Reason :=
  if generated < budget maxTokens ctx promptLength then .stop else .length

theorem goOn_spec {pick : List ℕ → ℕ} {stops prompt : List ℕ} : ∀ (n : ℕ) (gen : List ℕ),
    (∀ i (h : i < gen.length), gen[i] = pick (prompt ++ gen.take i) ∧ gen[i] ∉ stops) →
    (∀ i (h : i < (goOn pick stops prompt n gen).length),
      (goOn pick stops prompt n gen)[i] =
        pick (prompt ++ (goOn pick stops prompt n gen).take i) ∧
      (goOn pick stops prompt n gen)[i] ∉ stops) ∧
    (goOn pick stops prompt n gen).length ≤ gen.length + n ∧
    ((goOn pick stops prompt n gen).length < gen.length + n →
      pick (prompt ++ goOn pick stops prompt n gen) ∈ stops) := by
  intro n
  induction n with
  | zero => intro gen h; exact ⟨h, le_rfl, fun h => absurd h (lt_irrefl _)⟩
  | succ n ih =>
    intro gen h
    rw [goOn]
    split
    · next hs => exact ⟨h, by omega, fun _ => hs⟩
    · next hs =>
      have := ih (gen ++ [pick (prompt ++ gen)]) (by
        intro i hi
        rcases Nat.lt_or_ge i gen.length with hi' | hi'
        · rw [List.getElem_append_left hi', List.take_append_of_le_length hi'.le]
          exact h i hi'
        · have : i = gen.length := by simp at hi; omega
          subst this
          simp [hs])
      simp only [List.length_append, List.length_singleton] at this
      exact ⟨this.1, by omega, fun h => this.2.2 (by omega)⟩

/-- For every model, sampler, budget and list of stop tokens:
each token of the answer is the pick after those before it, and none is a stop token;
the answer is at most the budget long;
it is shorter exactly when a stop token was picked within the budget. -/
theorem answer_ends_at_a_stop_token_or_the_budget (pick : List ℕ → ℕ) (stops prompt : List ℕ)
    (n : ℕ) :
    (∀ i (h : i < (answer pick stops prompt n).length),
      (answer pick stops prompt n)[i] = pick (prompt ++ (answer pick stops prompt n).take i) ∧
      (answer pick stops prompt n)[i] ∉ stops) ∧
    (answer pick stops prompt n).length ≤ n ∧
    ((answer pick stops prompt n).length < n ↔
      ∃ i < n, pick (prompt ++ (answer pick stops prompt n).take i) ∈ stops) := by
  obtain ⟨h1, h2, h3⟩ := goOn_spec (pick := pick) (stops := stops) (prompt := prompt) n []
    (by simp)
  simp only [List.length_nil, Nat.zero_add] at h2 h3
  refine ⟨h1, h2, fun h => ⟨_, h, ?_⟩, ?_⟩
  · rw [List.take_length]
    exact h3 h
  · rintro ⟨i, hi, hs⟩
    by_contra h
    have hi' : i < (answer pick stops prompt n).length := by
      have : (answer pick stops prompt n).length = n := le_antisymm h2 (not_lt.1 h)
      omega
    obtain ⟨e, he⟩ := h1 i hi'
    exact he (e ▸ hs)

/-- So the reason is true: it says `stop` exactly when a stop token was picked within the budget,
and `length` when the budget or the context cut the answer. -/
theorem reason_is_true (pick : List ℕ → ℕ) (stops prompt : List ℕ) (maxTokens ctx : ℕ) :
    reason (answer pick stops prompt (budget maxTokens ctx prompt.length)).length maxTokens ctx
      prompt.length = .stop ↔
    ∃ i < budget maxTokens ctx prompt.length, pick (prompt ++
      (answer pick stops prompt (budget maxTokens ctx prompt.length)).take i) ∈ stops := by
  rw [← (answer_ends_at_a_stop_token_or_the_budget pick stops prompt _).2.2, reason]
  split <;> simp_all

/-- Prompt and answer fit the context -/
theorem fits_the_context (pick : List ℕ → ℕ) (stops : List ℕ) {prompt : List ℕ} (maxTokens : ℕ)
    {ctx : ℕ} (h : prompt.length < ctx) :
    prompt.length + (answer pick stops prompt (budget maxTokens ctx prompt.length)).length ≤
      ctx := by
  have := (answer_ends_at_a_stop_token_or_the_budget pick stops prompt
    (budget maxTokens ctx prompt.length)).2.1
  have : budget maxTokens ctx prompt.length ≤ ctx - prompt.length := min_le_right _ _
  omega

/-- The budget is used, no more and no less: an answer is never longer than `max_tokens`, and one
that ends for `length` has all the tokens that `max_tokens` and the context allow -/
theorem budget_is_used (pick : List ℕ → ℕ) (stops prompt : List ℕ) (maxTokens ctx : ℕ) :
    (answer pick stops prompt (budget maxTokens ctx prompt.length)).length ≤ maxTokens ∧
    (reason (answer pick stops prompt (budget maxTokens ctx prompt.length)).length maxTokens ctx
        prompt.length = .length →
      (answer pick stops prompt (budget maxTokens ctx prompt.length)).length =
        min maxTokens (ctx - prompt.length)) := by
  have h := (answer_ends_at_a_stop_token_or_the_budget pick stops prompt
    (budget maxTokens ctx prompt.length)).2.1
  refine ⟨h.trans (min_le_left _ _), fun hr => ?_⟩
  unfold reason at hr
  split at hr
  · cases hr
  · next hn => exact le_antisymm h (not_lt.1 hn)

/-! ### The tables of cases that the Rust tests read too -/

/-- A made-up model: its pick depends on every token before it and on their order -/
def madeUp (seed : ℕ) (fed : List ℕ) : ℕ :=
  fed.foldl (fun h t => (h * 7 + t * t + 3) % 101) seed % 5

/-- Seed of the model, stop tokens, prompt, budget, and the answer -/
def cases : List (ℕ × List ℕ × List ℕ × ℕ × List ℕ) :=
  [(0, [2], [1], 0, []), (0, [], [1], 0, []),
   (1, [2], [3, 1], 6, [1, 4, 4, 1]), (2, [2], [3, 1], 6, [0, 3]),
   (3, [2], [3], 6, [3, 1, 4, 1, 4, 4]), (4, [2], [3, 1, 4], 6, [3]),
   (5, [], [3, 1], 6, [0, 1, 1, 1, 2, 2]), (6, [0, 4], [1], 6, [1, 3, 2, 1, 1, 3]),
   (7, [1, 3], [2], 6, []), (8, [4], [1, 1], 1, [0]),
   (9, [0], [2, 2], 3, [3, 2, 2]), (10, [3], [4], 5, [4, 1, 4, 4, 1]),
   (11, [2], [0], 4, [0, 3, 4, 1]), (12, [1], [1, 2, 3, 4], 2, [2, 0]),
   (13, [0, 1, 2, 3, 4], [2], 5, []), (14, [9], [0, 0], 5, [3, 3, 1, 4, 1])]

theorem cases_hold : ∀ c ∈ cases, answer (madeUp c.1) c.2.1 c.2.2.1 c.2.2.2.1 = c.2.2.2.2 := by
  decide +kernel

/-- The word in the answer of the server -/
def Reason.word : Reason → String
  | .stop => "stop"
  | .length => "length"

/-- Length of the answer, `max_tokens`, context, length of the prompt, and the reason -/
def reasonCases : List (ℕ × ℕ × ℕ × ℕ × String) :=
  [(4, 4, 16, 3, "length"), (3, 4, 16, 3, "stop"),
   (0, 4, 16, 3, "stop"), (0, 0, 16, 3, "length"),
   (6, 20, 16, 10, "length"), (5, 20, 16, 10, "stop"),
   (1, 20, 16, 15, "length"), (0, 20, 16, 15, "stop"),
   (0, 5, 16, 16, "length"), (0, 5, 16, 20, "length"),
   (7, 7, 8, 1, "length"), (6, 9, 8, 1, "stop"),
   (7, 9, 8, 1, "length")]

theorem reason_cases_hold : ∀ c ∈ reasonCases,
    (reason c.1 c.2.1 c.2.2.1 c.2.2.2.1).word = c.2.2.2.2 := by
  decide +kernel

end ProvableContracts.Inference.DecodeLoop
