import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# What a Qwen4 chat remembers

`Conversation` (`crates/apr-cli/src/commands/chat/chat_qwen4.rs`) keeps the messages of a chat. A
line the user types is a question, `/clear`, `/system` or something else. A question is sent with
the system text and all messages so far. The turn then gives an answer that is kept, or nothing:
the decode failed, or the reply ended inside its thinking.

`answer` stands for the model: what it makes of the messages it is sent. Nothing is assumed of it.

Proved here: the history is always the kept pairs of question and answer since the last `/clear`, in
order, and each answer was made from the pairs before it; a turn that is not kept changes nothing;
and `answer_part` hands back what follows the first end mark of the thinking.
-/

namespace ProvableContracts.ChatHistory

variable {T : Type*}

inductive Role where
  | system
  | user
  | assistant

inductive Line (T : Type*) where
  | question (text : T)
  | clear
  | setSystem (text : T)
  | other

structure Chat (T : Type*) where
  system : Option T
  history : List (Role × T)

/-- The messages of a turn: system text, history, question -/
def sent (c : Chat T) (q : T) : List (Role × T) :=
  c.system.toList.map (Role.system, ·) ++ c.history ++ [(Role.user, q)]

/-- `turn`: both sides are kept, or nothing is -/
def turn (answer : List (Role × T) → Option T) (c : Chat T) (q : T) : Chat T :=
  match answer (sent c q) with
  | some a => { c with history := c.history ++ [(Role.user, q), (Role.assistant, a)] }
  | none => c

/-- `repl`: one line -/
def step (answer : List (Role × T) → Option T) (c : Chat T) : Line T → Chat T
  | .question q => turn answer c q
  | .clear => { c with history := [] }
  | .setSystem s => { c with system := some s }
  | .other => c

/-- Pairs of question and answer as messages -/
def messages (pairs : List (T × T)) : List (Role × T) :=
  pairs.flatMap fun p => [(Role.user, p.1), (Role.assistant, p.2)]

/-- The pairs that count, read off the lines alone: `/clear` drops them, a question adds one if it
gets an answer to the system text of that moment, the pairs before it and itself -/
def pairsOf (answer : List (Role × T) → Option T) :
    Option T × List (T × T) → List (Line T) → Option T × List (T × T)
  | s, [] => s
  | (system, pairs), .question q :: lines =>
    match answer (system.toList.map (Role.system, ·) ++ messages pairs ++ [(Role.user, q)]) with
    | some a => pairsOf answer (system, pairs ++ [(q, a)]) lines
    | none => pairsOf answer (system, pairs) lines
  | (system, _), .clear :: lines => pairsOf answer (system, []) lines
  | (_, pairs), .setSystem s :: lines => pairsOf answer (some s, pairs) lines
  | s, .other :: lines => pairsOf answer s lines

/-- A turn that fails, or ends inside its thinking, leaves the chat as it was -/
theorem lost_turn_changes_nothing {answer : List (Role × T) → Option T} {c : Chat T} {q : T}
    (h : answer (sent c q) = none) : turn answer c q = c := by
  simp [turn, h]

/-- After any lines the history is the kept pairs since the last `/clear`, in order -/
theorem history_is_the_kept_pairs (answer : List (Role × T) → Option T) :
    ∀ (lines : List (Line T)) (system : Option T) (pairs : List (T × T)),
      lines.foldl (step answer) ⟨system, messages pairs⟩ =
        ⟨(pairsOf answer (system, pairs) lines).1,
          messages (pairsOf answer (system, pairs) lines).2⟩
  | [], _, _ => rfl
  | .question q :: lines, system, pairs => by
    simp only [List.foldl_cons, step, turn, sent, pairsOf]
    cases h : answer (system.toList.map (Role.system, ·) ++ messages pairs ++ [(Role.user, q)]) with
    | none => exact history_is_the_kept_pairs answer lines system pairs
    | some a =>
      have e : messages pairs ++ [(Role.user, q), (Role.assistant, a)] =
          messages (pairs ++ [(q, a)]) := by simp [messages]
      simp only [e]
      exact history_is_the_kept_pairs answer lines system (pairs ++ [(q, a)])
  | .clear :: lines, system, _ => history_is_the_kept_pairs answer lines system []
  | .setSystem s :: lines, _, pairs => history_is_the_kept_pairs answer lines (some s) pairs
  | .other :: lines, system, pairs => history_is_the_kept_pairs answer lines system pairs

/-- The text after the first place where `mark` stands -/
def afterMark [DecidableEq T] (mark : List T) : List T → Option (List T)
  | [] => if mark = [] then some [] else none
  | x :: l => if mark <+: x :: l then some ((x :: l).drop mark.length) else afterMark mark l

/-- `answer_part`: without thinking the whole reply, else what follows the first end mark, without
the line ends in front -/
def answerPart [DecidableEq T] (mark : List T) (newline : T) (thinking : Bool) (reply : List T) :
    Option (List T) :=
  if thinking then (afterMark mark reply).map (·.dropWhile (· = newline)) else some reply

theorem after_first_mark [DecidableEq T] {mark : List T} (hm : mark ≠ []) :
    ∀ {reply rest : List T}, afterMark mark reply = some rest →
      ∃ thought, reply = thought ++ mark ++ rest ∧
        ∀ i < thought.length, ¬mark <+: reply.drop i
  | [], _, h => by simp [afterMark, hm] at h
  | x :: l, rest, h => by
    unfold afterMark at h
    split_ifs at h with p
    · obtain ⟨r, hr⟩ := p
      refine ⟨[], ?_, by simp⟩
      simp only [← hr, List.drop_left, Option.some.injEq] at h
      simp [← hr, h]
    · obtain ⟨t, e, before⟩ := after_first_mark hm h
      refine ⟨x :: t, by simp [e], fun i hi => ?_⟩
      cases i with
      | zero => simpa using p
      | succ i => simpa using before i (by simpa using hi)

/-- A reply without the end mark is still thinking: there is no answer, and so no pair -/
theorem no_mark_no_answer [DecidableEq T] {mark : List T} (hm : mark ≠ []) (newline : T) :
    ∀ {reply : List T}, (∀ i, ¬mark <+: reply.drop i) →
      answerPart mark newline true reply = none
  | [], _ => by simp [answerPart, afterMark, hm]
  | x :: l, h => by
    have ih := no_mark_no_answer hm newline (reply := l) fun i => by simpa using h (i + 1)
    have h0 : ¬mark <+: x :: l := by simpa using h 0
    simp only [answerPart, if_true, afterMark, if_neg h0] at ih ⊢
    exact ih

/-- With thinking on, the kept answer is the end of the reply behind the first mark, and it does not
begin with a line end -/
theorem kept_answer [DecidableEq T] {mark : List T} (hm : mark ≠ []) {newline : T}
    {reply a : List T} (h : answerPart mark newline true reply = some a) :
    ∃ thought ends, reply = thought ++ mark ++ ends ++ a ∧ (∀ x ∈ ends, x = newline) ∧
      a.head? ≠ some newline ∧ ∀ i < thought.length, ¬mark <+: reply.drop i := by
  simp only [answerPart, if_true, Option.map_eq_some_iff] at h
  obtain ⟨rest, hr, rfl⟩ := h
  obtain ⟨thought, e, before⟩ := after_first_mark hm hr
  refine ⟨thought, rest.takeWhile (· = newline), ?_, ?_, ?_, before⟩
  · rw [List.append_assoc _ (rest.takeWhile _), List.takeWhile_append_dropWhile, e]
  · intro x hx
    simpa using List.all_eq_true.1 List.all_takeWhile x hx
  · intro hh
    have := List.head?_dropWhile_not (fun x => decide (x = newline)) rest
    rw [hh] at this
    simp at this

/-! ### The tables of cases that the Rust tests read too -/

/-- The end mark of the thinking -/
def endOfThinking : String := "</think>"

/-- Thinking on or not, the reply, and what is kept of it: nothing, or one text -/
def answerCases : List (Bool × String × List String) :=
  [(false, "Add.\n</think>\n\nFour.", ["Add.\n</think>\n\nFour."]),
   (false, "", [""]),
   (true, "Add.\n</think>\n\nFour.", ["Four."]),
   (true, "</think>Close it with </think>.", ["Close it with </think>."]),
   (true, "a</think>\n\n\n b\n", [" b\n"]),
   (true, "a</think>", [""]),
   (true, "a</think", []),
   (true, "", []),
   (true, "a <</think>b", ["b"])]

theorem answer_cases_hold : ∀ c ∈ answerCases,
    answerPart endOfThinking.toList (Char.ofNat 10) c.1 c.2.1.toList =
      c.2.2.head?.map String.toList := by
  decide +kernel

/-- A line as it is typed -/
def lineOf (typed : String × String) : Line String :=
  match typed.1 with
  | "ask" => .question typed.2
  | "/clear" => .clear
  | "/system" => .setSystem typed.2
  | _ => .other

/-- The model of the test: it answers `Z`, and the question `TOO LONG` fails -/
def madeUp (messages : List (Role × String)) : Option String :=
  if messages.any (·.2 = "TOO LONG") then none else some "Z"

def Role.word : Role → String
  | .system => "system"
  | .user => "user"
  | .assistant => "assistant"

/-- `--system` if it is given, the lines typed, and the messages the model is sent for one more
question, `Q` -/
def talkCases : List (List String × List (String × String) × List (String × String)) :=
  [([], [], [("user", "Q")]),
   (["Be brief."], [], [("system", "Be brief."), ("user", "Q")]),
   ([], [("ask", "Hi"), ("ask", "2+2?")],
    [("user", "Hi"), ("assistant", "Z"), ("user", "2+2?"), ("assistant", "Z"), ("user", "Q")]),
   ([], [("ask", "Hi"), ("ask", "TOO LONG")], [("user", "Hi"), ("assistant", "Z"), ("user", "Q")]),
   ([], [("ask", "TOO LONG"), ("ask", "Hi")], [("user", "Hi"), ("assistant", "Z"), ("user", "Q")]),
   (["S"], [("ask", "Hi"), ("/clear", ""), ("ask", "Again")],
    [("system", "S"), ("user", "Again"), ("assistant", "Z"), ("user", "Q")]),
   (["S"], [("ask", "Hi"), ("/clear", "")], [("system", "S"), ("user", "Q")]),
   (["S"], [("ask", "Hi"), ("/system", "Be long.")],
    [("system", "Be long."), ("user", "Hi"), ("assistant", "Z"), ("user", "Q")]),
   ([], [("/system", "T"), ("/help", ""), ("ask", "Hi"), ("/unknown", "")],
    [("system", "T"), ("user", "Hi"), ("assistant", "Z"), ("user", "Q")])]

/-- The one more question of the table -/
def lastQuestion : String := "Q"

theorem talk_cases_hold : ∀ c ∈ talkCases,
    (sent ((c.2.1.map lineOf).foldl (step madeUp) ⟨c.1.head?, []⟩) lastQuestion).map
      (fun m => (m.1.word, m.2)) = c.2.2 := by
  decide +kernel

end ProvableContracts.ChatHistory
