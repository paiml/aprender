import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# A request to the Qwen4 server: obeyed or refused

`qwen4_refused_field` with `qwen4_obeys` (`crates/apr-cli/src/commands/serve/handler_qwen4.rs`)
reads the body of a request. A field passes if it is null, if the route reads it, or if the table
below takes its value. The first field that does not pass is refused by name.

Proved here:

- a field the table does not name is refused, whatever its value (`unknown_field_is_refused`),
- the names that pass with every value are exactly four (`names_that_always_pass`): `user` is a
  label, `stream` has a refusal of its own, `stream_options` belongs to it, and `repeat_last_n` is
  the window of a penalty that is refused unless it is 1,
- in a body that passes, the penalties and the bias have values at which the formulas leave every
  logit as it is, for every window (`nothing_is_dropped`), and `min_p` keeps every token
  (`min_p_keeps_all`),
- where a whole number is needed, `1.0` is refused (`counts_are_whole`),
- a temperature that passes is at least 0, and a `top_p` lies between 0 and 1 (`sampler_values`),
- a chat answers no more tokens than each of `max_tokens` and `max_completion_tokens` allows, and
  32 if neither gives a number: null and -1 count as not set (`limit_keeps_to_both`),
- `developer` is read as `system`, and no other two roles are taken for one another
  (`roles_stay_apart`).

Not here: whether the values of the other fields change nothing (`store`, `tools` and so on); the
table lists them, and the reasons stand beside it in the code.
-/

namespace ProvableContracts.RequestFields

/-- A value of a request body. A number written as a whole number that fits 64 bits is `int`, every
other one is `num`: the program tells `1` from `1.0`. -/
inductive Json where
  | null
  | bool (b : Bool)
  | int (z : ℤ)
  | num (q : ℚ)
  | str (s : String)
  | arr (l : List Json)
  | obj (l : List (String × Json))

abbrev Body := List (String × Json)

/-- `as_f64`: the number, however it is written -/
def value : Json → Option ℚ
  | .int z => some z
  | .num q => some q
  | _ => none

/-- The largest 32-bit float -/
def maxF32 : ℚ := (2 ^ 24 - 1) * 2 ^ 104

def isText : Json → Prop
  | .obj l => ∃ s, l.find? (·.1 == "type") = some ("type", s) ∧ s = .str "text"
  | _ => False

/-- `is_u64`: a whole number from 0 that fits 64 bits -/
def isCount (v : Json) : Prop := ∃ n : ℕ, n < 2 ^ 64 ∧ v = .int n

/-- A whole number, or -1, which clients send for "not set" -/
def isCountOrUnset (v : Json) : Prop := isCount v ∨ v = .int (-1)

/-- `qwen4_obeys`: the names it knows, and which values pass -/
def table : List (String × (Json → Prop)) :=
  [("user", fun _ => True), ("stream_options", fun _ => True), ("repeat_last_n", fun _ => True),
   ("stream", fun _ => True),
   ("metadata", fun v => ∃ l, v = .obj l),
   ("service_tier", fun v => v = .str "auto" ∨ v = .str "default"),
   ("modalities", fun v => v = .arr [.str "text"]),
   ("parallel_tool_calls", fun v => ∃ b, v = .bool b),
   ("model", fun v => ∃ s, v = .str s),
   ("temperature", fun v => ∃ q, value v = some q ∧ 0 ≤ q ∧ q ≤ maxF32),
   ("top_p", fun v => ∃ q, value v = some q ∧ 0 ≤ q ∧ q ≤ 1),
   ("max_tokens", isCountOrUnset), ("top_k", isCount), ("seed", isCountOrUnset),
   ("logprobs", fun v => v = .bool false), ("ignore_eos", fun v => v = .bool false),
   ("echo", fun v => v = .bool false), ("store", fun v => v = .bool false),
   ("presence_penalty", fun v => value v = some 0),
   ("frequency_penalty", fun v => value v = some 0),
   ("min_p", fun v => value v = some 0),
   ("repeat_penalty", fun v => value v = some 1), ("repetition_penalty", fun v => value v = some 1),
   ("top_logprobs", fun v => v = .int 0),
   ("n", fun v => v = .int 1), ("best_of", fun v => v = .int 1),
   ("stop", fun v => v = .arr []), ("tools", fun v => v = .arr []),
   ("functions", fun v => v = .arr []),
   ("tool_choice", fun v => v = .str "none" ∨ v = .str "auto"),
   ("function_call", fun v => v = .str "none" ∨ v = .str "auto"),
   ("response_format", isText),
   ("logit_bias", fun v => v = .obj []),
   ("prompt_cache_key", fun v => ∃ s, v = .str s)]

def Obeys (name : String) (v : Json) : Prop := ∃ row ∈ table, row.1 = name ∧ row.2 v

/-- No field is refused. `read` holds the names the route itself reads. -/
def Passes (read : List String) (body : Body) : Prop :=
  ∀ f ∈ body, f.2 = .null ∨ f.1 ∈ read ∨ Obeys f.1 f.2

/-! The names the theorems speak about. A statement holds no text of its own: the copy of a
statement that is compared with the proof cannot keep one. `the_names` checks them. -/

abbrev repeatPenalty := "repeat_penalty"
abbrev repetitionPenalty := "repetition_penalty"
abbrev frequencyPenalty := "frequency_penalty"
abbrev presencePenalty := "presence_penalty"
abbrev logitBias := "logit_bias"
abbrev minP := "min_p"
abbrev temperatureName := "temperature"
abbrev topP := "top_p"

/-- The names that pass with every value -/
abbrev alwaysPass : List String := ["user", "stream_options", "repeat_last_n", "stream"]

/-- The names that need a whole number -/
abbrev wholeNumbers : List String :=
  ["max_tokens", "top_k", "seed", "top_logprobs", "n", "best_of"]

/-- Each name stands in the table once, so the first row that fits is the only one -/
theorem one_row_for_each_name : (table.map Prod.fst).Nodup := by decide

theorem unknown_field_is_refused {read : List String} {body : Body} {name : String} {v : Json}
    (given : (name, v) ∈ body) (value : v ≠ .null) (unread : name ∉ read)
    (unknown : name ∉ table.map Prod.fst) : ¬Passes read body := by
  intro h
  rcases h _ given with h | h | ⟨row, hr, e, -⟩
  · exact value h
  · exact unread h
  · exact unknown (List.mem_map.2 ⟨row, hr, e⟩)

theorem names_that_always_pass (name : String) :
    (∀ v, Obeys name v) ↔ name ∈ alwaysPass := by
  constructor
  · intro h
    obtain ⟨row, hr, e, hv⟩ := h (.num (-1))
    have hn : ¬isCount (.num (-1)) := by
      rintro ⟨n, -, h⟩
      cases h
    have hu : ¬isCountOrUnset (.num (-1)) := by
      rintro (h | h)
      · exact hn h
      · cases h
    subst e
    simp only [table, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl <;>
      first
        | (simp; done)
        | exact absurd hv hn
        | exact absurd hv hu
        | (exfalso; simp [isText, value] at hv; done)
        | (exfalso; norm_num [value] at hv)
  · intro h v
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl | rfl | rfl <;>
      exact ⟨(_, fun _ => True), by simp [table], rfl, trivial⟩

/-- The number a body gives for a name, or the value a server takes without it -/
def number (body : Body) (name : String) (without : ℚ) : ℚ :=
  match body.find? (·.1 == name) with
  | some (_, v) => (value v).getD without
  | none => without

/-- The entries of `logit_bias` -/
def biases (body : Body) : List (String × Json) :=
  match body.find? (·.1 == logitBias) with
  | some (_, .obj l) => l
  | _ => []

/-- A name whose only value in the table is the number `q` has that value in a body that passes -/
theorem number_is {read : List String} {body : Body} {name : String} {q : ℚ}
    (h : Passes read body) (unread : name ∉ read) (only : ∀ v, Obeys name v → value v = some q) :
    number body name q = q := by
  unfold number
  split
  · rename_i n v found
    have hm := List.mem_of_find?_eq_some found
    have hn : n = name := by simpa using List.find?_some found
    subst hn
    rcases h _ hm with h | h | h
    · have h : v = .null := h
      rw [h]
      rfl
    · exact absurd h unread
    · rw [only v h]
      rfl
  · rfl

theorem row_of {name : String} {v : Json} {p : Json → Prop} (h : Obeys name v)
    (row : (name, p) ∈ table) : p v := by
  obtain ⟨⟨n, r⟩, hr, e, hv⟩ := h
  simp only at e hv
  subst e
  have := List.inj_on_of_nodup_map one_row_for_each_name hr row rfl
  simp only [Prod.mk.injEq, true_and] at this
  exact this ▸ hv

/-- What a server that knows all these fields does to one logit `x`: the penalty for a token that
was seen in the window, the penalties by count and for being there at all, and the bias -/
noncomputable def adjust (repeated repetition frequency presence bias : ℝ) (seen count : ℕ)
    (x : ℝ) : ℝ :=
  let once (p y : ℝ) := if 0 < seen then if 0 < y then y / p else y * p else y
  once repetition (once repeated x) - frequency * count - (if 0 < count then presence else 0) + bias

/-- In a body that passes these fields ask for nothing: every logit stays as it is. `seen` counts
in any window, so `repeat_last_n` may have any value. -/
theorem nothing_is_dropped {read : List String} {body : Body} (h : Passes read body)
    (unread : ∀ name ∈ [repeatPenalty, repetitionPenalty, frequencyPenalty, presencePenalty,
      logitBias], name ∉ read) (seen count : ℕ) (x : ℝ) :
    biases body = [] ∧
    adjust (number body repeatPenalty 1) (number body repetitionPenalty 1)
      (number body frequencyPenalty 0) (number body presencePenalty 0)
      0 seen count x = x := by
  constructor
  · unfold biases
    split
    · rename_i n l found
      have hm := List.mem_of_find?_eq_some found
      have hn : n = "logit_bias" := by simpa using List.find?_some found
      subst hn
      rcases h _ hm with h | h | h
      · cases h
      · exact absurd h (unread _ (by simp))
      · simpa using row_of h (p := fun v => v = .obj []) (by simp [table])
    · rfl
  · rw [number_is h (unread _ (by simp)) fun v hv =>
        row_of (p := fun v => value v = some 1) hv (by simp [table]),
      number_is h (unread _ (by simp)) fun v hv =>
        row_of (p := fun v => value v = some 1) hv (by simp [table]),
      number_is h (unread _ (by simp)) fun v hv =>
        row_of (p := fun v => value v = some 0) hv (by simp [table]),
      number_is h (unread _ (by simp)) fun v hv =>
        row_of (p := fun v => value v = some 0) hv (by simp [table])]
    simp [adjust]

/-- `min_p` keeps the tokens whose probability is at least that share of the largest one: with the
value that passes, all of them -/
theorem min_p_keeps_all {read : List String} {body : Body} (h : Passes read body)
    (unread : minP ∉ read) {p largest : ℚ} (hp : 0 ≤ p) :
    number body minP 0 * largest ≤ p := by
  rw [number_is h unread fun v hv =>
        row_of (p := fun v => value v = some 0) hv (by simp [table]), zero_mul]
  exact hp

/-- What reaches the sampler is in its range -/
theorem sampler_values {read : List String} {body : Body} (h : Passes read body)
    (unread : temperatureName ∉ read ∧ topP ∉ read) {v : Json} (given : v ≠ .null) :
    ((temperatureName, v) ∈ body → ∃ q, value v = some q ∧ 0 ≤ q ∧ q ≤ maxF32) ∧
      ((topP, v) ∈ body → ∃ q, value v = some q ∧ 0 ≤ q ∧ q ≤ 1) := by
  constructor <;> intro hv <;> rcases h _ hv with h | h | h
  · exact absurd h given
  · exact absurd h unread.1
  · exact row_of (p := fun v => ∃ q, value v = some q ∧ 0 ≤ q ∧ q ≤ maxF32) h (by simp [table])
  · exact absurd h given
  · exact absurd h unread.2
  · exact row_of (p := fun v => ∃ q, value v = some q ∧ 0 ≤ q ∧ q ≤ 1) h (by simp [table])

/-- Where the program needs a whole number, only one written as such passes: `1.0` does not -/
theorem counts_are_whole (q : ℚ) :
    ∀ name ∈ wholeNumbers,
      ¬Obeys name (.num q) := by
  intro name hn h
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hn
  rcases hn with rfl | rfl | rfl | rfl | rfl | rfl
  · rcases row_of (p := isCountOrUnset) h (by simp [table]) with ⟨n, -, h⟩ | h <;> cases h
  · obtain ⟨n, -, h⟩ := row_of (p := isCount) h (by simp [table])
    cases h
  · rcases row_of (p := isCountOrUnset) h (by simp [table]) with ⟨n, -, h⟩ | h <;> cases h
  · cases row_of (p := fun v => v = .int 0) h (by simp [table])
  · cases row_of (p := fun v => v = .int 1) h (by simp [table])
  · cases row_of (p := fun v => v = .int 1) h (by simp [table])

/-! ### The table of cases that the Rust test reads too -/

/-- A number below 0, written so that the test can read it -/
def neg (q : ℚ) : Json := .num (-q)
def negInt (z : ℤ) : Json := .int (-z)

/-- For each name of the table values it takes, and values it does not -/
def cases : List (String × List Json × List Json) :=
  [("user", [.str "u", .int 5, .arr [], .obj [], .bool true], []),
   ("stream_options", [.obj [("include_usage", .bool true)], .str "x"], []),
   ("repeat_last_n", [.int 8, negInt 1, .str "x"], []),
   ("stream", [.bool false], []),
   ("metadata", [.obj [], .obj [("run", .str "1")]], [.str "run", .arr []]),
   ("service_tier", [.str "auto", .str "default"], [.str "flex", .bool true]),
   ("modalities", [.arr [.str "text"]],
    [.arr [.str "text", .str "audio"], .arr [.str "audio"], .arr [], .str "text"]),
   ("parallel_tool_calls", [.bool true, .bool false], [.str "true", .int 1]),
   ("model", [.str "q4", .str "apr"], [.int 5, .arr [.str "q4"]]),
   ("temperature", [.int 0, .num 0.7, .int 2, .num 3e38],
    [negInt 1, neg 0.01, .num 1e39, .str "1", .bool true]),
   ("top_p", [.int 0, .num 0.5, .int 1, .num 1.0], [neg 0.1, .num 1.01, .int 2, .str "1"]),
   ("max_tokens", [.int 0, .int 2, negInt 1], [negInt 2, .num 1.5, .num 2.0, .str "2"]),
   ("top_k", [.int 0, .int 1, .int 40], [negInt 1, .num 1.5, .num 2.0, .str "2"]),
   ("seed", [.int 0, .int 18446744073709551615, negInt 1],
    [negInt 2, .num 1.5, .num 2.0, .num 18446744073709551616, .str "2"]),
   ("logprobs", [.bool false], [.bool true, .int 0]),
   ("ignore_eos", [.bool false], [.bool true, .int 0]),
   ("echo", [.bool false], [.bool true, .int 0]),
   ("store", [.bool false], [.bool true, .int 0]),
   ("presence_penalty", [.int 0, .num 0.0], [.num 0.5, neg 0.5, .str "0"]),
   ("frequency_penalty", [.int 0, .num 0.0], [.num 0.5, neg 0.5, .str "0"]),
   ("min_p", [.int 0, .num 0.0], [.num 0.1, .str "0"]),
   ("repeat_penalty", [.int 1, .num 1.0], [.num 1.3, .int 0, .str "1"]),
   ("repetition_penalty", [.int 1, .num 1.0], [.num 1.3, .int 0, .str "1"]),
   ("top_logprobs", [.int 0], [.int 2, .num 0.0, .str "0"]),
   ("n", [.int 1], [.int 2, .int 0, .num 1.0, .str "1"]),
   ("best_of", [.int 1], [.int 2, .int 0, .num 1.0, .str "1"]),
   ("stop", [.arr []], [.arr [.str "a"], .str "a", .str ""]),
   ("tools", [.arr []], [.arr [.obj [("type", .str "function")]], .obj []]),
   ("functions", [.arr []], [.arr [.obj [("name", .str "now")]], .obj []]),
   ("tool_choice", [.str "none", .str "auto"], [.str "required", .obj []]),
   ("function_call", [.str "none", .str "auto"], [.str "now", .obj [("name", .str "now")]]),
   ("response_format", [.obj [("type", .str "text")]],
    [.obj [("type", .str "json_object")], .obj [], .str "text"]),
   ("logit_bias", [.obj []], [.obj [("2", .int 5)], .arr []]),
   ("prompt_cache_key", [.str "k", .str ""], [.int 5, .obj []])]

/-- The table of cases has a row for each name -/
theorem cases_are_complete : cases.map Prod.fst = table.map Prod.fst := by decide

theorem cases_hold : ∀ c ∈ cases.zip table,
    (∀ v ∈ c.1.2.1, c.2.2 v) ∧ ∀ v ∈ c.1.2.2, ¬c.2.2 v := by
  have whole : ∀ n : ℕ, n < 2 ^ 64 → isCount (.int n) := fun n h => ⟨n, h, rfl⟩
  have below : ¬isCount (negInt 1) := by
    rintro ⟨n, -, h⟩
    simp only [negInt, Json.int.injEq] at h
    omega
  have broken : ∀ q, ¬isCount (.num q) := by
    rintro q ⟨n, -, h⟩
    cases h
  have unset : isCountOrUnset (negInt 1) := .inr rfl
  have below2 : ¬isCountOrUnset (negInt 2) := by
    rintro (⟨n, -, h⟩ | h) <;> simp only [negInt, Json.int.injEq] at h <;> omega
  have broken2 : ∀ q, ¬isCountOrUnset (.num q) := by
    rintro q (h | h)
    · exact broken q h
    · cases h
  have word : ∀ s, ¬isCount (.str s) := by
    rintro s ⟨n, -, h⟩
    cases h
  have word2 : ∀ s, ¬isCountOrUnset (.str s) := by
    rintro s (h | h)
    · exact word s h
    · cases h
  have whole2 : ∀ n : ℕ, n < 2 ^ 64 → isCountOrUnset (.int n) := fun n h => .inl (whole n h)
  have h0 := whole 0 (by norm_num)
  have k0 := whole2 0 (by norm_num)
  have k2 := whole2 2 (by norm_num)
  have kmax := whole2 18446744073709551615 (by norm_num)
  have h1 := whole 1 (by norm_num)
  have h2 := whole 2 (by norm_num)
  have h40 := whole 40 (by norm_num)
  have hmax := whole 18446744073709551615 (by norm_num)
  norm_num at h0 h1 h2 h40 hmax k0 k2 kmax
  simp only [cases, table, List.zip_cons_cons, List.zip_nil_right, List.forall_mem_cons,
    List.not_mem_nil, false_imp_iff, implies_true, and_true, true_and]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [isText, value, maxF32, neg, negInt, *] at * <;>
    first | exact below | exact ⟨unset, below2⟩ | simp

/-- The row refuses `0.0`, `1.0` or `2.0` -/
def refusesPoint (c : String × List Json × List Json) : Bool :=
  c.2.2.any fun v => match v with
    | .num q => q = 0 ∨ q = 1 ∨ q = 2
    | _ => false

/-- The names in the statements above are the ones of the table: those it knows, those that take any
value, and those that take a whole number only -/
theorem the_names :
    (∀ name ∈ [repeatPenalty, repetitionPenalty, frequencyPenalty, presencePenalty, logitBias, minP,
      temperatureName, topP], name ∈ table.map Prod.fst) ∧
    cases.filterMap (fun c => if c.2.2 = [] then some c.1 else none) = alwaysPass ∧
    (cases.filter refusesPoint).map Prod.fst = wholeNumbers := by
  decide +kernel

/-! ### The token limit and the roles of a chat (`qwen4_chat_prompt`) -/

/-- The number a limit asks for. Null and -1 count as not set. -/
def asked : Json → Option ℕ
  | .int z => if 0 ≤ z then some z.toNat else none
  | _ => none

/-- How many tokens a chat may answer, from `max_tokens` and `max_completion_tokens` -/
def limit (maxTokens maxCompletionTokens : Json) : ℕ :=
  match asked maxTokens, asked maxCompletionTokens with
  | some a, some b => min a b
  | some a, none => a
  | none, some b => b
  | none, none => 32

/-- The limit is at most each number that is given, and it is one of them, or 32 if none is -/
theorem limit_keeps_to_both (v w : Json) :
    (∀ n : ℕ, v = .int n ∨ w = .int n → limit v w ≤ n) ∧
    (v = .int (limit v w) ∨ w = .int (limit v w) ∨
      limit v w = 32 ∧ ∀ n : ℕ, v ≠ .int n ∧ w ≠ .int n) := by
  have given : ∀ n : ℕ, asked (.int n) = some n := by simp [asked]
  have is_given : ∀ {v : Json} {n : ℕ}, asked v = some n → v = .int n := by
    intro v n h
    cases v <;> simp only [asked, reduceCtorEq] at h
    split at h
    · rename_i z hz
      simp only [Option.some.injEq] at h
      rw [← h, Int.toNat_of_nonneg hz]
    · cases h
  rcases hv : asked v with _ | a <;> rcases hw : asked w with _ | b <;>
    simp only [limit, hv, hw]
  · refine ⟨?_, .inr (.inr ⟨trivial, ?_⟩)⟩
    · rintro n (rfl | rfl)
      · simp [given] at hv
      · simp [given] at hw
    · refine fun n => ⟨?_, ?_⟩ <;> rintro rfl
      · simp [given] at hv
      · simp [given] at hw
  · refine ⟨?_, .inr (.inl (is_given hw))⟩
    rintro n (rfl | rfl)
    · simp [given] at hv
    · simp_all
  · refine ⟨?_, .inl (is_given hv)⟩
    rintro n (rfl | rfl)
    · simp_all
    · simp [given] at hw
  · constructor
    · rintro n (rfl | rfl)
      · have : n = a := by simpa [given] using hv
        omega
      · have : n = b := by simpa [given] using hw
        omega
    · rcases Nat.le_total a b with h | h
      · rw [min_eq_left h]
        exact .inl (is_given hv)
      · rw [min_eq_right h]
        exact .inr (.inl (is_given hw))

/-- `max_tokens`, `max_completion_tokens`, and the limit -/
def limitCases : List (Json × Json × ℕ) :=
  [(.null, .null, 32), (.int 4, .null, 4), (.null, .int 4, 4), (.int 4, .int 4, 4),
   (.int 4, .int 1, 1), (.int 1, .int 4, 1), (negInt 1, .null, 32), (.null, negInt 1, 32),
   (negInt 1, negInt 1, 32), (negInt 1, .int 4, 4), (.int 4, negInt 1, 4), (.int 0, .null, 0),
   (.int 0, .int 4, 0), (.int 40, .int 64, 40)]

theorem limit_cases_hold : ∀ c ∈ limitCases, limit c.1 c.2.1 = c.2.2 := by
  simp [limitCases, limit, asked, negInt]

abbrev system := "system"
abbrev developer := "developer"

/-- The role a message is given to the template with -/
def readRole (role : String) : String := if role = developer then system else role

theorem roles_stay_apart (a b : String) :
    readRole a = readRole b ↔ a = b ∨ a ∈ [system, developer] ∧ b ∈ [system, developer] := by
  unfold readRole
  split <;> split <;> simp_all
  grind

/-- A role of a request, and the one the template reads -/
def roleCases : List (String × String) :=
  [("system", "system"), ("developer", "system"), ("user", "user"), ("assistant", "assistant"),
   ("tool", "tool"), ("Developer", "Developer")]

theorem role_cases_hold : ∀ c ∈ roleCases, readRole c.1 = c.2 := by
  decide

/-- Both kinds of body exist: one that passes, and one that does not -/
example : Passes ["messages"] [("messages", .arr []), ("temperature", .num 0), ("user", .null)] ∧
    ¬Passes ["messages"] [("messages", .arr []), ("beam_width", .num 4)] := by
  constructor
  · intro f hf
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl | rfl
    · simp
    · exact .inr (.inr ⟨("temperature", fun v => ∃ q, value v = some q ∧ 0 ≤ q ∧ q ≤ maxF32),
        by simp [table], rfl, 0, by simp [value], le_rfl, by norm_num [maxF32]⟩)
    · simp
  · exact unknown_field_is_refused (name := "beam_width") (v := .num 4) (by simp) (by simp)
      (by simp) (by decide)

end ProvableContracts.RequestFields
