import Mathlib.Data.List.Infix
import Mathlib.Tactic

/-!
# Every message reaches a Qwen4 model

`/v1/chat/completions`, `apr run` and `apr chat` send a Qwen4 file all messages through the chat
template in the file. The template is data, so this is a model of one: the template of a public
Qwen4 GGUF, for messages that hold a role and a text, without tools. Texts are lists of characters.
`ws` says which characters count as white space.
-/

namespace ProvableContracts.Inference.Qwen4Messages

inductive Role
  | system | developer | user | assistant | tool
  deriving DecidableEq

abbrev Text := List Char

def startMark : Text := "<|im_start|>".toList
def endMark : Text := "<|im_end|>".toList

/-- The name in the prompt; `developer` is written as `system` -/
def Role.name : Role → Text
  | .system | .developer => "system".toList
  | .user => "user".toList
  | .assistant => "assistant".toList
  | .tool => "tool".toList

def trim (ws : Char → Bool) (t : Text) : Text :=
  ((t.dropWhile ws).reverse.dropWhile ws).reverse

/-- What stands between the role and the end mark -/
def body (ws : Char → Bool) : Role × Text → Text
  | (.assistant, c) => "<think></think>".toList ++ trim ws c
  | (.tool, c) => c ++ ['\n']
  | (_, c) => c

def block (ws : Char → Bool) (m : Role × Text) : Text :=
  startMark ++ (m.1.name ++ ('\n' :: (body ws m ++ (endMark ++ ['\n']))))

/-- The first block names the effort; the last one is open and waits for the answer -/
def opening (thinking : Bool) : Text :=
  ("<|im_start|>system\nReasoning effort is set to " ++ (if thinking then "high" else "off") ++
    ".<|im_end|>\n").toList

def closing (thinking : Bool) : Text :=
  ("<|im_start|>assistant\n<think>" ++ (if thinking then "" else "</think>")).toList

def prompt (ws : Char → Bool) (thinking : Bool) (ms : List (Role × Text)) : Text :=
  opening thinking ++ ((ms.map (block ws)).flatten ++ closing thinking)

/-- What the prompt says of a message: `developer` counts as `system`, and the white space around
the text of an earlier answer is gone -/
def said (ws : Char → Bool) : Role × Text → Role × Text
  | (.developer, c) => (.system, c)
  | (.assistant, c) => (.assistant, trim ws c)
  | m => m

/-! ### A text without the mark ends at the first mark -/

theorem mark_in_front {a : Char} {w d r r' : Text} (ha : a ∉ w)
    (h : a :: w ++ r = d ++ (a :: w ++ r')) : d = [] ∨ a :: w <+: d := by
  cases d with
  | nil => exact Or.inl rfl
  | cons x d =>
    right
    simp only [List.cons_append, List.cons.injEq] at h
    obtain ⟨rfl, h⟩ := h
    rw [List.append_eq_append_iff] at h
    rcases h with ⟨e, h1, -⟩ | ⟨e, h1, h2⟩
    · exact ⟨e, by rw [h1]; rfl⟩
    · cases e with
      | nil => exact ⟨[], by rw [h1]; simp⟩
      | cons y e =>
        simp only [List.cons_append, List.cons.injEq] at h2
        exact absurd (by rw [h1, h2.1]; simp) ha

theorem split_at_mark {a : Char} {w c c' r r' : Text} (ha : a ∉ w) (hc : ¬a :: w <:+: c)
    (hc' : ¬a :: w <:+: c') (h : c ++ (a :: w ++ r) = c' ++ (a :: w ++ r')) : c = c' ∧ r = r' := by
  have key : c = c' := by
    rcases List.append_eq_append_iff.1 h with ⟨d, h1, h2⟩ | ⟨d, h1, h2⟩
    · rcases mark_in_front ha h2 with rfl | h3
      · simpa using h1.symm
      · exact absurd (h1 ▸ h3.isInfix.trans (List.suffix_append c d).isInfix) hc'
    · rcases mark_in_front ha h2 with rfl | h3
      · simpa using h1
      · exact absurd (h1 ▸ h3.isInfix.trans (List.suffix_append c' d).isInfix) hc
  subst key
  exact ⟨rfl, List.append_cancel_left (List.append_cancel_left h)⟩

theorem trim_infix (ws : Char → Bool) (t : Text) : trim ws t <:+: t := by
  have h1 : t.dropWhile ws <:+ t := List.dropWhile_suffix ws
  have h2 : trim ws t <+: t.dropWhile ws := by
    have := List.dropWhile_suffix ws (l := (t.dropWhile ws).reverse)
    simpa [trim] using List.reverse_prefix.2 this
  exact h2.isInfix.trans h1.isInfix

theorem no_mark_with_newline {c : Text} (h : ¬endMark <:+: c) : ¬endMark <:+: c ++ ['\n'] := by
  rw [List.infix_concat_iff]
  rintro (⟨t, ht⟩ | h')
  · have := congrArg List.getLast? ht
    simp [endMark] at this
  · exact h h'

/-! ### The messages can be read back -/

theorem same_name {ρ ρ' : Role} {x x' : Text}
    (h : ρ.name ++ ('\n' :: x) = ρ'.name ++ ('\n' :: x')) : ρ.name = ρ'.name ∧ x = x' := by
  cases ρ <;> cases ρ' <;> simp_all [Role.name]

theorem same_block {ws : Char → Bool} {m m' : Role × Text} {r r' : Text}
    (h : ¬endMark <:+: m.2) (h' : ¬endMark <:+: m'.2) (e : block ws m ++ r = block ws m' ++ r') :
    said ws m = said ws m' ∧ r = r' := by
  have cut : ∀ {c c' : Text}, ¬endMark <:+: c → ¬endMark <:+: c' →
      c ++ (endMark ++ ('\n' :: r)) = c' ++ (endMark ++ ('\n' :: r')) → c = c' ∧ r = r' := by
    intro c c' hc hc' he
    obtain ⟨h1, h2⟩ := split_at_mark (a := '<') (w := "|im_end|>".toList) (by decide) hc hc' he
    exact ⟨h1, by simpa using h2⟩
  have ht : ∀ c : Text, ¬endMark <:+: c → ¬endMark <:+: trim ws c :=
    fun c hc ht => hc (ht.trans (trim_infix ws c))
  obtain ⟨ρ, c⟩ := m
  obtain ⟨ρ', c'⟩ := m'
  simp only [block, List.append_assoc, List.cons_append, List.nil_append] at e
  obtain ⟨hn, hb⟩ := same_name (List.append_cancel_left e)
  have plain : body ws (ρ, c) = c → body ws (ρ', c') = c' → c = c' ∧ r = r' := by
    intro h1 h2
    rw [h1, h2] at hb
    exact cut h h' hb
  cases ρ <;> cases ρ' <;> try (simp [Role.name] at hn; done)
  · exact (plain rfl rfl).imp (fun h => by rw [h]) id
  · exact (plain rfl rfl).imp (fun h => by rw [h]; rfl) id
  · exact (plain rfl rfl).imp (fun h => by rw [h]; rfl) id
  · exact (plain rfl rfl).imp (fun h => by rw [h]) id
  · exact (plain rfl rfl).imp (fun h => by rw [h]) id
  · simp only [body, List.append_assoc] at hb
    exact (cut (ht c h) (ht c' h') (List.append_cancel_left hb)).imp
      (fun h => by simp only [said, h]) id
  · exact (cut (no_mark_with_newline h) (no_mark_with_newline h') hb).imp
      (fun h => congrArg (Prod.mk Role.tool) (List.append_cancel_right h)) id

/-- The open block at the end is no message -/
theorem closing_is_no_message {ws : Char → Bool} {thinking : Bool} {m : Role × Text} {r : Text} :
    closing thinking ≠ block ws m ++ r := by
  intro e
  obtain ⟨ρ, c⟩ := m
  have hc : closing thinking = startMark ++ (Role.assistant.name ++
      ('\n' :: ("<think>" ++ (if thinking then "" else "</think>")).toList)) := by
    cases thinking <;> rfl
  rw [hc] at e
  simp only [block, List.append_assoc, List.cons_append, List.nil_append] at e
  obtain ⟨hn, hb⟩ := same_name (List.append_cancel_left e)
  have hl := congrArg List.length hb
  cases ρ <;> first
    | (simp [Role.name] at hn; done)
    | (cases thinking <;> simp [body, endMark] at hl)

/-- Two conversations with the same prompt say the same, message by message: none is lost, added or
moved. Needed: no text holds the end mark. -/
theorem every_message_is_in_the_prompt {ws : Char → Bool} {thinking : Bool}
    {ms ms' : List (Role × Text)} (h : ∀ m ∈ ms, ¬endMark <:+: m.2)
    (h' : ∀ m ∈ ms', ¬endMark <:+: m.2) (e : prompt ws thinking ms = prompt ws thinking ms') :
    ms.map (said ws) = ms'.map (said ws) := by
  replace e := List.append_cancel_left e
  induction ms generalizing ms' with
  | nil =>
    cases ms' with
    | nil => rfl
    | cons m' ms' =>
      simp only [List.map_nil, List.flatten_nil, List.nil_append, List.map_cons,
        List.flatten_cons, List.append_assoc] at e
      exact absurd e closing_is_no_message
  | cons m ms ih =>
    cases ms' with
    | nil =>
      simp only [List.map_nil, List.flatten_nil, List.nil_append, List.map_cons,
        List.flatten_cons, List.append_assoc] at e
      exact absurd e.symm closing_is_no_message
    | cons m' ms' =>
      simp only [List.map_cons, List.flatten_cons, List.append_assoc] at e
      obtain ⟨h1, h2⟩ := same_block (h m (by simp)) (h' m' (by simp)) e
      rw [List.map_cons, List.map_cons, h1,
        ih (fun x hx => h x (by simp [hx])) (fun x hx => h' x (by simp [hx])) h2]

/-! ### The table of cases that the Rust test reads too -/

/-- A role by its name -/
def roleOf (name : String) : Role :=
  match name with
  | "system" => .system
  | "developer" => .developer
  | "user" => .user
  | "assistant" => .assistant
  | _ => .tool

/-- White space, as far as the table holds any -/
def blank (c : Char) : Bool := c ∈ [' ', '\n', '\t']

/-- Messages, thinking, and the prompt in pieces. The test of the program reads these rows out of
this file and renders the template for each. -/
def cases : List (List (String × String) × Bool × List String) :=
  [([], false,
    ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
     "<|im_start|>assistant\n<think></think>"]),
   ([], true,
    ["<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
     "<|im_start|>assistant\n<think>"]),
   ([("user", "Hi")], false,
    ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
     "<|im_start|>user\nHi<|im_end|>\n",
     "<|im_start|>assistant\n<think></think>"]),
   ([("user", "Hi")], true,
    ["<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
     "<|im_start|>user\nHi<|im_end|>\n",
     "<|im_start|>assistant\n<think>"]),
   ([("system", "Be brief."), ("user", "Hi"), ("assistant", " Hello! "), ("user", "Bye")], false,
    ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
     "<|im_start|>system\nBe brief.<|im_end|>\n",
     "<|im_start|>user\nHi<|im_end|>\n",
     "<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n",
     "<|im_start|>user\nBye<|im_end|>\n",
     "<|im_start|>assistant\n<think></think>"]),
   ([("developer", "Be brief."), ("tool", " 4 ")], true,
    ["<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
     "<|im_start|>system\nBe brief.<|im_end|>\n",
     "<|im_start|>tool\n 4 \n<|im_end|>\n",
     "<|im_start|>assistant\n<think>"]),
   ([("assistant", "\n a </think> b\t\n"), ("assistant", ""), ("tool", "")], true,
    ["<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
     "<|im_start|>assistant\n<think></think>a </think> b<|im_end|>\n",
     "<|im_start|>assistant\n<think></think><|im_end|>\n",
     "<|im_start|>tool\n\n<|im_end|>\n",
     "<|im_start|>assistant\n<think>"]),
   ([("user", "2"), ("user", "1"), ("user", "2")], false,
    ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
     "<|im_start|>user\n2<|im_end|>\n",
     "<|im_start|>user\n1<|im_end|>\n",
     "<|im_start|>user\n2<|im_end|>\n",
     "<|im_start|>assistant\n<think></think>"]),
   ([("tool", "x\n"), ("system", " s "), ("developer", " d "), ("user", " u ")], false,
    ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
     "<|im_start|>tool\nx\n\n<|im_end|>\n",
     "<|im_start|>system\n s <|im_end|>\n",
     "<|im_start|>system\n d <|im_end|>\n",
     "<|im_start|>user\n u <|im_end|>\n",
     "<|im_start|>assistant\n<think></think>"])]

theorem cases_hold : ∀ c ∈ cases,
    prompt blank c.2.1 (c.1.map fun m => (roleOf m.1, m.2.toList)) =
      (c.2.2.map String.toList).flatten := by
  decide +kernel

end ProvableContracts.Inference.Qwen4Messages
