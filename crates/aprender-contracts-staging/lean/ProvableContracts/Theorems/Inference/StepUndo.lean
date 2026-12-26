import Mathlib.Logic.Function.Basic

/-!
# Taking back a failed decode step without a copy of the whole state

A decode step changes three kinds of request state: the position, the recurrent state of a
layer (replaced as a whole) and the key/value history of a layer (rows appended at its end).
A step can fail after any number of these changes, and then the state must be the one before
the step.

The step keeps an undo record instead of a copy of everything: the position, the length of
every history, and a journal with the old recurrent state of each layer it replaced, newest
first. `undo` puts the journal back, newest first, and cuts every history to its old length.

`undo_run` proves that this gives exactly the old state after any list of changes, so also
after a step that stopped in the middle, and whether a layer was replaced once or often.
`oldest_first_is_wrong` shows that the order of the journal matters.
-/

namespace ProvableContracts.Inference

variable {β α : Type*}

/-- Request state: position, recurrent state per layer, history buffers. -/
@[ext] structure StepState (β α : Type*) where
  pos : Nat
  gdn : Nat → β
  hist : Nat → List α

/-- One change a step makes. -/
inductive Change (β α : Type*) where
  | advance : Nat → Change β α
  | replace : Nat → β → Change β α
  | append : Nat → List α → Change β α

/-- Make one change; `replace` first writes the old recurrent state into the journal. -/
def change (s : StepState β α × List (Nat × β)) : Change β α → StepState β α × List (Nat × β)
  | .advance n => ({ s.1 with pos := s.1.pos + n }, s.2)
  | .replace l new =>
    ({ s.1 with gdn := Function.update s.1.gdn l new }, (l, s.1.gdn l) :: s.2)
  | .append b rows =>
    ({ s.1 with hist := Function.update s.1.hist b (s.1.hist b ++ rows) }, s.2)

/-- Put the old recurrent states back in the order of the list. -/
def putBack (journal : List (Nat × β)) (r : Nat → β) : Nat → β :=
  journal.foldl (fun r e => Function.update r e.1 e.2) r

/-- Undo: old position, journal newest first, histories cut to their old lengths. -/
def undo (pos : Nat) (len : Nat → Nat) (s : StepState β α × List (Nat × β)) : StepState β α where
  pos := pos
  gdn := putBack s.2 s.1.gdn
  hist := fun b => (s.1.hist b).take (len b)

/-- What every change keeps: the journal leads back to the old recurrent states, and every
history still starts with the old one. -/
def Undoable (s0 : StepState β α) (s : StepState β α × List (Nat × β)) : Prop :=
  putBack s.2 s.1.gdn = s0.gdn ∧ ∀ b, ∃ t, s.1.hist b = s0.hist b ++ t

theorem undoable_change (s0 : StepState β α) (s : StepState β α × List (Nat × β))
    (h : Undoable s0 s) (c : Change β α) : Undoable s0 (change s c) := by
  obtain ⟨hr, hh⟩ := h
  cases c with
  | advance n => exact ⟨hr, hh⟩
  | replace l new =>
    refine ⟨?_, hh⟩
    simp only [change, putBack, List.foldl_cons, Function.update_idem, Function.update_eq_self]
    exact hr
  | append b rows =>
    refine ⟨hr, fun b' => ?_⟩
    obtain ⟨t, ht⟩ := hh b'
    by_cases hb : b' = b
    · subst hb
      exact ⟨t ++ rows, by simp [change, ht]⟩
    · exact ⟨t, by simp [change, Function.update_of_ne hb, ht]⟩

/-- After any list of changes, `undo` gives back the state before the step. -/
theorem undo_run (s0 : StepState β α) (cs : List (Change β α)) :
    undo s0.pos (fun b => (s0.hist b).length) (cs.foldl change (s0, [])) = s0 := by
  have key : ∀ (cs : List (Change β α)) (s : StepState β α × List (Nat × β)),
      Undoable s0 s → Undoable s0 (cs.foldl change s) := by
    intro cs
    induction cs with
    | nil => exact fun _ h => h
    | cons c cs ih => exact fun s h => ih _ (undoable_change s0 s h c)
  obtain ⟨hr, hh⟩ := key cs (s0, []) ⟨rfl, fun b => ⟨[], by simp⟩⟩
  refine StepState.ext rfl hr (funext fun b => ?_)
  obtain ⟨t, ht⟩ := hh b
  simp [undo, ht]

/-- A layer replaced twice and the journal put back oldest first ends with the state between
the two, not with the first one. -/
theorem oldest_first_is_wrong :
    let s0 : StepState Nat Nat := ⟨0, fun _ => 1, fun _ => []⟩
    let s := [Change.replace 0 2, Change.replace 0 3].foldl change (s0, [])
    putBack s.2.reverse s.1.gdn 0 = 2 ∧ putBack s.2 s.1.gdn 0 = 1 := by
  simp [change, putBack]

end ProvableContracts.Inference
