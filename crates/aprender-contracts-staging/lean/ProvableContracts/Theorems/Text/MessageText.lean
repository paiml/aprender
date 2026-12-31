import Mathlib.Data.List.Infix
import Mathlib.Data.Set.Basic
import Mathlib.Tactic

/-!
# Message text is encoded as text: the check and the reply

`refuse_control_marks` (`crates/aprender-serve/src/control_marks.rs`) reads the messages of a
request before the chat template writes them. `M` is the set of marks of the loaded model.

For each message the program looks at every field, at its fields joined (trimmed, and as they are),
and at the fields of all messages so far joined, without the role (trimmed, and as they are). Of the
last two texts it reads only the end, from `start` on.

- `passes_iff`: the messages pass exactly if none of these texts holds a mark, the whole of the
  joined texts included. So reading only their ends misses nothing.
- `first_message_is_named`: the number in the refusal is that of the first message at fault.
- `removal_ends`, `nothing_left`, `plain_reply_stays`: taking the marks out of the model's own
  reply, one after another, ends and leaves none, and a reply without a mark stays as it is.
- `bytes_pass_iff`: a read vocabulary, in bytes, where the end read is one byte shorter than the
  longest mark. A UTF-8 string stands in another in bytes exactly if it does in letters.

Not here: that a tokenizer makes a control token only out of a mark in `M`; a mark that the
template and a field spell together; a template that trims some fields and not others.
-/

namespace ProvableContracts.MessageText

variable {α : Type*}

def Holds (M : Set (List α)) (t : List α) : Prop := ∃ m ∈ M, m <:+: t

/-- The fields after the role, trimmed by `trim`, joined -/
def body (trim : List α → List α) (fields : List (List α)) : List α :=
  ((fields.drop 1).map trim).flatten

/-- What the loop asks about one message; `trimmed` and `written` are the joined texts of the
messages before it -/
def fault (spells : List α → Bool) (trim : List α → List α) (start : List α → ℕ)
    (trimmed written : List α) (fields : List (List α)) : Bool :=
  fields.any spells || spells (fields.map trim).flatten || spells fields.flatten ||
    spells ((trimmed ++ body trim fields).drop (start trimmed)) ||
    spells ((written ++ body id fields).drop (start written))

/-- The number of the message that is refused, if one is -/
def refused (spells : List α → Bool) (trim : List α → List α) (start : List α → ℕ) :
    ℕ → List α → List α → List (List (List α)) → Option ℕ
  | _, _, _, [] => none
  | n, trimmed, written, fields :: rest =>
    if fault spells trim start trimmed written fields then some n
    else refused spells trim start (n + 1) (trimmed ++ body trim fields)
      (written ++ body id fields) rest

inductive Verdict
  | message (number : ℕ)
  | tools
  | fine
  deriving DecidableEq

def verdict (spells : List α → Bool) (trim : List α → List α) (start : List α → ℕ)
    (messages : List (List (List α))) (tools : List α) : Verdict :=
  match refused spells trim start 1 [] [] messages with
  | some n => .message n
  | none => if spells tools then .tools else .fine

/-- A mark in two texts joined lies in the first, or in what is left from `s` on -/
theorem seen_from {m a b : List α} {s : ℕ} (h : m <:+: a ++ b)
    (hs : s ≤ a.length - (m.length - 1)) : m <:+: a ∨ m <:+: (a ++ b).drop s := by
  obtain ⟨u, v, e⟩ := h
  by_cases hu : s ≤ u.length
  · right
    refine ⟨u.drop s, v, ?_⟩
    rw [← e, List.append_assoc, List.append_assoc, List.drop_append_of_le_length hu]
  · left
    have hl : (u ++ m).length ≤ a.length := by
      rw [List.length_append]
      omega
    have hp : u ++ m <+: a :=
      List.prefix_of_prefix_length_le ⟨v, e⟩ (List.prefix_append a b) hl
    exact (List.suffix_append u m).isInfix.trans hp.isInfix

section Check

variable {M : Set (List α)} {spells : List α → Bool} {trim : List α → List α}
  {start : List α → ℕ}

theorem fault_iff (reads : ∀ t, spells t = true ↔ Holds M t)
    (far : ∀ joined, ∀ m ∈ M, start joined ≤ joined.length - (m.length - 1))
    {trimmed written : List α} (clean : ¬Holds M trimmed) (clean' : ¬Holds M written)
    (fields : List (List α)) :
    fault spells trim start trimmed written fields = false ↔
      (∀ f ∈ fields, ¬Holds M f) ∧ ¬Holds M (fields.map trim).flatten ∧
        ¬Holds M fields.flatten ∧ ¬Holds M (trimmed ++ body trim fields) ∧
        ¬Holds M (written ++ body id fields) := by
  have tail : ∀ joined added : List α, ¬Holds M joined →
      (Holds M ((joined ++ added).drop (start joined)) ↔ Holds M (joined ++ added)) := by
    intro joined added free
    constructor
    · rintro ⟨m, hm, h⟩
      exact ⟨m, hm, h.trans (List.drop_suffix _ _).isInfix⟩
    · rintro ⟨m, hm, h⟩
      rcases seen_from h (far joined m hm) with h | h
      · exact absurd ⟨m, hm, h⟩ free
      · exact ⟨m, hm, h⟩
  have no : ∀ t, spells t = false ↔ ¬Holds M t := fun t => by
    rw [← reads, Bool.not_eq_true]
  simp only [fault, Bool.or_eq_false_iff, no, tail trimmed (body trim fields) clean,
    tail written (body id fields) clean', List.any_eq_false, reads, and_assoc]

theorem passes_from (reads : ∀ t, spells t = true ↔ Holds M t)
    (far : ∀ joined, ∀ m ∈ M, start joined ≤ joined.length - (m.length - 1)) :
    ∀ (messages : List (List (List α))) (n : ℕ) (trimmed written : List α),
      ¬Holds M trimmed → ¬Holds M written →
      (refused spells trim start n trimmed written messages = none ↔
        (∀ fields ∈ messages, (∀ f ∈ fields, ¬Holds M f) ∧
          ¬Holds M (fields.map trim).flatten ∧ ¬Holds M fields.flatten) ∧
        ¬Holds M (trimmed ++ (messages.map (body trim)).flatten) ∧
        ¬Holds M (written ++ (messages.map (body id)).flatten))
  | [], _, trimmed, written, clean, clean' => by simp [refused, clean, clean']
  | fields :: rest, n, trimmed, written, clean, clean' => by
    have one := fault_iff (trim := trim) reads far clean clean' fields
    have more : ∀ a b c : List α, ¬Holds M (a ++ (b ++ c)) → ¬Holds M (a ++ b) := by
      rintro a b c h ⟨m, hm, i⟩
      refine h ⟨m, hm, i.trans ?_⟩
      rw [← List.append_assoc]
      exact (List.prefix_append _ _).isInfix
    rw [refused]
    cases hf : fault spells trim start trimmed written fields with
    | true =>
      simp only [if_true, reduceCtorEq, false_iff]
      rintro ⟨h, hl, hr⟩
      rw [List.map_cons, List.flatten_cons] at hl hr
      have clear := one.2 ⟨(h _ List.mem_cons_self).1, (h _ List.mem_cons_self).2.1,
        (h _ List.mem_cons_self).2.2, more _ _ _ hl, more _ _ _ hr⟩
      rw [hf] at clear
      cases clear
    | false =>
      obtain ⟨h1, h2, h3, h4, h5⟩ := one.1 hf
      simp only [Bool.false_eq_true, if_false]
      rw [passes_from reads far rest (n + 1) _ _ h4 h5]
      simp only [List.mem_cons, forall_eq_or_imp, List.map_cons, List.flatten_cons,
        List.append_assoc]
      exact ⟨fun h => ⟨⟨⟨h1, h2, h3⟩, h.1⟩, h.2⟩, fun h => ⟨h.1.2, h.2⟩⟩

/-- The request passes exactly if no field, no message with its fields joined (trimmed or not), not
the text of all messages joined (trimmed or not) and not the tool text holds a mark -/
theorem passes_iff (reads : ∀ t, spells t = true ↔ Holds M t)
    (far : ∀ joined, ∀ m ∈ M, start joined ≤ joined.length - (m.length - 1)) (letters : [] ∉ M)
    (messages : List (List (List α))) (tools : List α) :
    verdict spells trim start messages tools = .fine ↔
      (∀ fields ∈ messages, (∀ f ∈ fields, ¬Holds M f) ∧ ¬Holds M (fields.map trim).flatten ∧
          ¬Holds M fields.flatten) ∧
        ¬Holds M (messages.map (body trim)).flatten ∧
        ¬Holds M (messages.map (body id)).flatten ∧ ¬Holds M tools := by
  have clean : ¬Holds M [] := by
    rintro ⟨m, hm, h⟩
    exact letters (List.eq_nil_of_infix_nil h ▸ hm)
  have all := passes_from (trim := trim) reads far messages 1 [] [] clean clean
  simp only [List.nil_append] at all
  rw [verdict]
  cases hr : refused spells trim start 1 [] [] messages with
  | some n =>
    dsimp only
    refine iff_of_false (by simp) ?_
    rintro ⟨h1, h2, h3, _⟩
    have passed := all.2 ⟨h1, h2, h3⟩
    rw [hr] at passed
    cases passed
  | none =>
    dsimp only
    obtain ⟨h1, h2, h3⟩ := all.1 hr
    cases ht : spells tools with
    | true => exact iff_of_false (by simp) (fun h => h.2.2.2 ((reads tools).1 ht))
    | false =>
      refine iff_of_true (by simp) ⟨h1, h2, h3, fun h => ?_⟩
      rw [← reads, ht] at h
      cases h

theorem first_fault : ∀ (messages : List (List (List α))) (n k : ℕ) (trimmed written : List α),
    refused spells trim start n trimmed written messages = some k →
      ∃ i < messages.length, k = n + i ∧
        refused spells trim start n trimmed written (messages.take i) = none ∧
        refused spells trim start n trimmed written (messages.take (i + 1)) = some k
  | [], _, _, _, _, h => by simp [refused] at h
  | fields :: rest, n, k, trimmed, written, h => by
    rw [refused] at h
    cases hf : fault spells trim start trimmed written fields with
    | true =>
      simp only [hf, if_true, Option.some.injEq] at h
      exact ⟨0, by simp, by omega, by simp [refused], by simp [refused, hf, h]⟩
    | false =>
      simp only [hf, Bool.false_eq_true, if_false] at h
      obtain ⟨i, hi, e, h1, h2⟩ := first_fault rest (n + 1) k _ _ h
      refine ⟨i + 1, by simpa using hi, by omega, ?_, ?_⟩ <;>
        simpa [refused, hf] using by assumption

/-- The number in a refusal: the messages before that one pass by themselves, with it they do not -/
theorem first_message_is_named {messages : List (List (List α))} {tools : List α} {k : ℕ}
    (h : verdict spells trim start messages tools = .message k) :
    1 ≤ k ∧ k ≤ messages.length ∧
      refused spells trim start 1 [] [] (messages.take (k - 1)) = none ∧
      refused spells trim start 1 [] [] (messages.take k) = some k := by
  rw [verdict] at h
  cases hr : refused spells trim start 1 [] [] messages with
  | none =>
    rw [hr] at h
    split_ifs at h
  | some n =>
    rw [hr] at h
    obtain rfl : n = k := by simpa using h
    obtain ⟨i, hi, rfl, h1, h2⟩ := first_fault messages 1 n [] [] hr
    refine ⟨by omega, by omega, ?_, ?_⟩
    · simpa using h1
    · rwa [Nat.add_comm 1 i] at h2 ⊢

end Check

section Removal

variable [DecidableEq α]

/-- `str::replace` with the empty text: from the left, each place once -/
def without (m : List α) : List α → List α
  | [] => []
  | x :: t =>
    if m ≠ [] ∧ m <+: x :: t then without m (t.drop (m.length - 1)) else x :: without m t
  termination_by t => t.length
  decreasing_by all_goals simp [List.length_drop]; try omega

theorem without_length (m : List α) : ∀ (n : ℕ) (t : List α), t.length ≤ n →
    (without m t).length ≤ t.length ∧
      (m ≠ [] → m <:+: t → (without m t).length < t.length)
  | _, [], _ => by
    rw [without]
    exact ⟨le_rfl, fun h i => absurd (List.eq_nil_of_infix_nil i) h⟩
  | 0, _ :: _, h => by simp at h
  | n + 1, x :: t, h => by
    have ht : t.length ≤ n := by simpa using h
    rw [without]
    split_ifs with c
    · have hd : (t.drop (m.length - 1)).length ≤ t.length := by simp
      have := (without_length m n _ (hd.trans ht)).1
      constructor
      · simp only [List.length_cons]
        omega
      · intro _ _
        simp only [List.length_cons]
        omega
    · obtain ⟨h1, h2⟩ := without_length m n t ht
      refine ⟨by simpa using h1, fun hm i => ?_⟩
      rcases List.infix_cons_iff.1 i with i | i
      · exact absurd ⟨hm, i⟩ c
      · simpa using h2 hm i

/-- `without` written so that `decide` can run it: `k` letters are still to be left out -/
def skipping (m : List α) : ℕ → List α → List α
  | _, [] => []
  | k + 1, _ :: t => skipping m k t
  | 0, x :: t =>
    if m ≠ [] ∧ m <+: x :: t then skipping m (m.length - 1) t else x :: skipping m 0 t

theorem skipping_eq (m : List α) : ∀ (t : List α) (k : ℕ), skipping m k t = without m (t.drop k)
  | [], k => by simp [skipping, without]
  | _ :: t, k + 1 => by rw [skipping, skipping_eq m t k, List.drop_succ_cons]
  | x :: t, 0 => by
    rw [skipping, List.drop_zero, without, skipping_eq m t (m.length - 1), skipping_eq m t 0,
      List.drop_zero]

/-- `removed_from` as a relation: while a mark stands in the text, take out one of them -/
inductive Removal (M : Set (List α)) : List α → List α → Prop
  | done {t} (h : ¬Holds M t) : Removal M t t
  | cut {t m last} (hm : m ∈ M) (h : m <:+: t) (rest : Removal M (without m t) last) :
      Removal M t last

theorem removal_ends {M : Set (List α)} (letters : [] ∉ M) (t : List α) :
    ∃ last, Removal M t last := by
  induction hn : t.length using Nat.strong_induction_on generalizing t with
  | _ n ih =>
    by_cases h : Holds M t
    · obtain ⟨m, hm, i⟩ := h
      have ne : m ≠ [] := fun e => letters (e ▸ hm)
      obtain ⟨last, r⟩ := ih _ (hn ▸ (without_length m _ t le_rfl).2 ne i) (without m t) rfl
      exact ⟨last, .cut hm i r⟩
    · exact ⟨t, .done h⟩

theorem nothing_left {M : Set (List α)} {t last : List α} (h : Removal M t last) :
    ¬Holds M last := by
  induction h with
  | done h => exact h
  | cut _ _ _ ih => exact ih

theorem plain_reply_stays {M : Set (List α)} {t last : List α} (clean : ¬Holds M t)
    (h : Removal M t last) : last = t := by
  cases h with
  | done => rfl
  | cut hm i _ => exact absurd ⟨_, hm, i⟩ clean

end Removal

/-- The length of the longest listed mark -/
def longest (marks : List (List α)) : ℕ := (marks.map List.length).foldr max 0

theorem le_longest : ∀ (marks : List (List α)), ∀ m ∈ marks, m.length ≤ longest marks
  | [], _, h => by cases h
  | x :: r, m, h => by
    have step : longest (x :: r) = max x.length (longest r) := rfl
    rcases List.mem_cons.1 h with e | e
    · rw [step, e]
      exact le_max_left _ _
    · rw [step]
      exact le_trans (le_longest r m e) (le_max_right _ _)

/-- A read vocabulary, in bytes: the end that is read reaches back one byte less than the longest
mark -/
theorem bytes_pass_iff (marks : List (List UInt8)) (letters : [] ∉ marks)
    (trim : List UInt8 → List UInt8) (start : List UInt8 → ℕ)
    (window : ∀ j, start j ≤ j.length - (longest marks - 1))
    (messages : List (List (List UInt8))) (tools : List UInt8) :
    verdict (fun t => marks.any fun m => decide (m <:+: t)) trim start messages tools = .fine ↔
      (∀ fields ∈ messages, (∀ f ∈ fields, ¬Holds {m | m ∈ marks} f) ∧
          ¬Holds {m | m ∈ marks} (fields.map trim).flatten ∧
          ¬Holds {m | m ∈ marks} fields.flatten) ∧
        ¬Holds {m | m ∈ marks} (messages.map (body trim)).flatten ∧
        ¬Holds {m | m ∈ marks} (messages.map (body id)).flatten ∧
        ¬Holds {m | m ∈ marks} tools :=
  passes_iff (M := {m | m ∈ marks}) (fun t => by simp [Holds])
    (fun j m hm => by
      have := le_longest marks m hm
      have := window j
      omega)
    letters messages tools

/-- The end that is read must reach back far enough. The mark `1 2 3` lies over three messages:
reading from two letters before the seam finds it, from one letter before it does not. -/
example :
    verdict (fun t : List ℕ => decide ([1, 2, 3] <:+: t)) id (fun j => j.length - 2)
        [[[], [1]], [[], [2]], [[], [3]]] [] = .message 3 ∧
      verdict (fun t : List ℕ => decide ([1, 2, 3] <:+: t)) id (fun j => j.length - 1)
        [[[], [1]], [[], [2]], [[], [3]]] [] = .fine := by
  decide

end ProvableContracts.MessageText
