import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# The options of a Qwen4 run: obeyed or refused

`refuse_unbuilt_options` (`crates/apr-cli/src/commands/qwen4_run.rs`) looks at the options the Qwen4
decoder does not obey, and refuses the first one that asks for something. The options it obeys are
named in the same function and are not in this file.

Proved here: which options pass, written as plain conditions (`passes_iff`); and that the penalty
for repeated tokens, at a value that passes, leaves every logit as it is (`penalty_asks_nothing`).

That a new option cannot be forgotten is not proved here. The compiler sees to it: the function
takes the options apart field by field.
-/

namespace ProvableContracts.RunOptions

/-- The options that are refused at some value -/
structure Options where
  temperature : ℝ
  topP : Option ℝ
  jsonSchema : Option String
  grammar : Option String
  logprobs : ℕ
  repeatPenalty : ℝ
  repeatLastN : ℕ
  splitPrompt : Bool
  revalidate : Bool
  /-- `--backend wgpu`, not taken back by `--no-gpu` -/
  wgpu : Bool
  language : Option String
  task : Option String
  format : String
  traceSteps : Option (List String)
  traceVerbose : Bool
  traceOutput : Option String
  trace : Bool
  traceLevel : String

/-! The words the options are compared with. A statement holds no text of its own: the copy of a
statement that is compared with the proof cannot keep one. -/

abbrev srt := "srt"
abbrev vtt := "vtt"
abbrev chromeLevel := "chrome"
abbrev basicLevel := "basic"
abbrev noLevel := "none"

open Classical in
/-- The checks in the order of the program: the condition, and the option that is named -/
noncomputable def checks (o : Options) : List (Prop × String) :=
  let chrome := o.trace = true ∧ o.traceLevel = chromeLevel
  [(o.temperature < 0, "--temperature"),
   (∃ p, o.topP = some p ∧ ¬(0 ≤ p ∧ p ≤ 1), "--top-p"),
   (o.jsonSchema ≠ none, "--json-schema"), (o.grammar ≠ none, "--grammar"),
   (0 < o.logprobs, "--logprobs"),
   (o.repeatPenalty ≠ 1 ∧ 0 < o.repeatLastN, "--repeat-penalty"),
   (o.splitPrompt = true, "--split-prompt"), (o.revalidate = true, "--revalidate"),
   (o.wgpu = true, "--backend wgpu"),
   (o.language ≠ none, "--language"), (o.task ≠ none, "--task"),
   (o.format = srt, "--format srt"), (o.format = vtt, "--format vtt"),
   (o.traceSteps ≠ none, "--trace-steps"), (o.traceVerbose = true, "--trace-verbose"),
   (o.traceOutput ≠ none ∧ ¬chrome, "--trace-output"),
   (o.trace = true ∧ o.traceLevel = basicLevel, "--trace"),
   (o.trace = false ∧ ¬(o.traceLevel = basicLevel ∨ o.traceLevel = noLevel),
     "--trace-level without --trace")]

open Classical in
/-- The option that is refused, if there is one -/
noncomputable def refused (o : Options) : Option String :=
  ((checks o).find? fun c => decide c.1).map Prod.snd

/-- What is refused asked for something: its own condition holds -/
theorem refused_for_a_reason {o : Options} {name : String} (h : refused o = some name) :
    ∃ c ∈ checks o, c.2 = name ∧ c.1 := by
  simp only [refused, Option.map_eq_some_iff] at h
  obtain ⟨c, hc, rfl⟩ := h
  exact ⟨c, List.mem_of_find?_eq_some hc, rfl, by simpa using List.find?_some hc⟩

/-- The options pass exactly if each of them asks for nothing the decoder does not do -/
theorem passes_iff (o : Options) :
    refused o = none ↔
      0 ≤ o.temperature ∧ (∀ p, o.topP = some p → 0 ≤ p ∧ p ≤ 1) ∧
      o.jsonSchema = none ∧ o.grammar = none ∧ o.logprobs = 0 ∧
      (o.repeatPenalty = 1 ∨ o.repeatLastN = 0) ∧ o.splitPrompt = false ∧
      o.revalidate = false ∧ o.wgpu = false ∧
      o.language = none ∧ o.task = none ∧ o.format ≠ srt ∧ o.format ≠ vtt ∧
      o.traceSteps = none ∧ o.traceVerbose = false ∧
      (o.traceOutput = none ∨ o.trace = true ∧ o.traceLevel = chromeLevel) ∧
      (o.trace = true → o.traceLevel ≠ basicLevel) ∧
      (o.trace = false → o.traceLevel = basicLevel ∨ o.traceLevel = noLevel) := by
  have h : refused o = none ↔ ∀ c ∈ checks o, ¬c.1 := by
    simp [refused, List.find?_eq_none]
  rw [h]
  simp only [checks, List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
  constructor
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17, h18⟩
    refine ⟨not_lt.1 h1, fun p hp => ?_, not_not.1 h3, not_not.1 h4, by omega, ?_,
      by simpa using h7, by simpa using h8, by simpa using h9, not_not.1 h10,
      not_not.1 h11, h12, h13, not_not.1 h14, by simpa using h15, ?_, ?_, ?_⟩
    · by_contra g
      exact h2 ⟨p, hp, g⟩
    · by_contra g
      exact h6 ⟨fun e => g (.inl e), Nat.pos_of_ne_zero fun e => g (.inr e)⟩
    · by_contra g
      exact h16 ⟨fun e => g (.inl e), fun e => g (.inr e)⟩
    · exact fun t e => h17 ⟨t, e⟩
    · intro t
      by_contra g
      exact h18 ⟨t, g⟩
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17, h18⟩
    refine ⟨not_lt.2 h1, ?_, not_not.2 h3, not_not.2 h4, by omega, ?_, by simp [h7], by simp [h8],
      by simp [h9], not_not.2 h10, not_not.2 h11, h12, h13, not_not.2 h14, by simp [h15], ?_,
      fun g => h17 g.1 g.2,
      fun g => g.2 (h18 g.1)⟩
    · rintro ⟨p, hp, g⟩
      exact g (h2 p hp)
    · rintro ⟨a, b⟩
      rcases h6 with h | h
      · exact a h
      · omega
    · rintro ⟨a, b⟩
      rcases h16 with h | h
      · exact a h
      · exact b h

/-- The penalty for repeated tokens: if the token stands among the last `n`, a logit above 0 is
divided and another one multiplied, once, however often the token stands there -/
noncomputable def penalised (p : ℝ) (n : ℕ) (recent : List ℕ) (token : ℕ) (x : ℝ) : ℝ :=
  if token ∈ recent.drop (recent.length - n) then if 0 < x then x / p else x * p else x

/-- At a value that passes the penalty leaves every logit as it is -/
theorem penalty_asks_nothing {o : Options} (h : refused o = none) (recent : List ℕ) (token : ℕ)
    (x : ℝ) : penalised o.repeatPenalty o.repeatLastN recent token x = x := by
  rcases ((passes_iff o).1 h).2.2.2.2.2.1 with h | h <;> simp [penalised, h]

/-- The defaults of the command pass, and a penalty with a window does not -/
example : let o : Options := ⟨0, none, none, none, 0, 1, 64, false, false, false, none, none,
      "text", none, false, none, false, "basic"⟩
    refused o = none ∧ refused { o with repeatPenalty := 2 } ≠ none := by
  refine ⟨(passes_iff _).2 (by simp [srt, vtt, basicLevel]), fun h => ?_⟩
  have := ((passes_iff _).1 h).2.2.2.2.2.1
  norm_num at this

/-! ### The table of cases that the Rust test reads too -/

/-- The options of a row: temperature, `--top-p` and the penalty in tenths, `[]` for an option that
is not given -/
noncomputable def optionsOf (c : (ℤ × List ℤ × ℕ × ℤ × ℕ) ×
    (List String × List String × List String × List String) × (Bool × Bool × Bool × String) ×
    (Bool × String × List (List String) × Bool × List String) × List String) : Options where
  temperature := c.1.1 / 10
  topP := c.1.2.1.head?.map fun p => p / 10
  logprobs := c.1.2.2.1
  repeatPenalty := c.1.2.2.2.1 / 10
  repeatLastN := c.1.2.2.2.2
  jsonSchema := c.2.1.1.head?
  grammar := c.2.1.2.1.head?
  language := c.2.1.2.2.1.head?
  task := c.2.1.2.2.2.head?
  splitPrompt := c.2.2.1.1
  revalidate := c.2.2.1.2.1
  wgpu := c.2.2.1.2.2.1
  format := c.2.2.1.2.2.2
  trace := c.2.2.2.1.1
  traceLevel := c.2.2.2.1.2.1
  traceSteps := c.2.2.2.1.2.2.1.head?
  traceVerbose := c.2.2.2.1.2.2.2.1
  traceOutput := c.2.2.2.1.2.2.2.2.head?

/-- Numbers: temperature, `--top-p`, `--logprobs`, penalty, window. Texts: JSON schema, grammar,
language, task. `--split-prompt`, `--revalidate`, `--backend wgpu`, format. Trace: on, level,
steps, verbose, output. Then the option that is refused, if one is. Where a row asks for two such
things the first check names it. -/
def cases : List ((ℤ × List ℤ × ℕ × ℤ × ℕ) ×
    (List String × List String × List String × List String) × (Bool × Bool × Bool × String) ×
    (Bool × String × List (List String) × Bool × List String) × List String) :=
  [((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "basic", [], false, []), []),
   ((7, [9], 0, 13, 0), ([], [], [], []), (false, false, false, "json"),
    (true, "chrome", [], false, ["t.json"]), []),
   ((0, [0], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "none", [], false, []), []),
   ((0, [10], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (true, "layer", [], false, []), []),
   ((-1, [11], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "basic", [], false, []), ["--temperature"]),
   ((0, [11], 0, 10, 64), (["{}"], [], [], []), (false, false, false, "text"),
    (false, "basic", [], false, []), ["--top-p"]),
   ((0, [-1], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "basic", [], false, []), ["--top-p"]),
   ((0, [], 0, 10, 64), (["{}"], ["g"], [], []), (false, false, false, "text"),
    (false, "basic", [], false, []), ["--json-schema"]),
   ((0, [], 1, 10, 64), ([], ["g"], [], []), (false, false, false, "text"),
    (false, "basic", [], false, []), ["--grammar"]),
   ((0, [], 1, 13, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "basic", [], false, []), ["--logprobs"]),
   ((0, [], 0, 13, 64), ([], [], [], []), (true, false, false, "text"),
    (false, "basic", [], false, []), ["--repeat-penalty"]),
   ((0, [], 0, 9, 1), ([], [], [], []), (false, false, false, "text"),
    (false, "basic", [], false, []), ["--repeat-penalty"]),
   ((0, [], 0, 10, 64), ([], [], ["en"], []), (true, true, false, "text"),
    (false, "basic", [], false, []), ["--split-prompt"]),
   ((0, [], 0, 10, 64), ([], [], ["en"], []), (false, true, true, "text"),
    (false, "basic", [], false, []), ["--revalidate"]),
   ((0, [], 0, 10, 64), ([], [], ["en"], []), (false, false, true, "text"),
    (false, "basic", [], false, []), ["--backend wgpu"]),
   ((0, [], 0, 10, 64), ([], [], ["en"], ["translate"]), (false, false, false, "text"),
    (false, "basic", [], false, []), ["--language"]),
   ((0, [], 0, 10, 64), ([], [], [], ["translate"]), (false, false, false, "srt"),
    (false, "basic", [], false, []), ["--task"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "srt"),
    (false, "basic", [["sample"]], false, []), ["--format srt"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "vtt"),
    (false, "basic", [["sample"]], false, []), ["--format vtt"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "basic", [["sample"]], true, []), ["--trace-steps"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "basic", [], true, ["t.json"]), ["--trace-verbose"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "chrome", [], false, ["t.json"]), ["--trace-output"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (true, "basic", [], false, ["t.json"]), ["--trace-output"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (true, "basic", [], false, []), ["--trace"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "layer", [], false, []), ["--trace-level without --trace"]),
   ((0, [], 0, 10, 64), ([], [], [], []), (false, false, false, "text"),
    (false, "chrome", [], false, []), ["--trace-level without --trace"])]

open Classical in
theorem first_check (p : Prop) (name : String) (rest : List (Prop × String)) :
    (((p, name) :: rest).find? fun c => decide c.1).map Prod.snd =
      if p then some name else (rest.find? fun c => decide c.1).map Prod.snd := by
  by_cases h : p <;> simp [h]

theorem cases_hold : ∀ c ∈ cases, refused (optionsOf c) = c.2.2.2.2.head? := by
  simp only [cases, List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_⟩ <;>
    simp [refused, checks, optionsOf, first_check, srt, vtt, chromeLevel, basicLevel, noLevel] <;>
    norm_num

end ProvableContracts.RunOptions
