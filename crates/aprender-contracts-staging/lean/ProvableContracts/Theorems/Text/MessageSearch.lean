import ProvableContracts.Theorems.Text.MessageText

/-!
# Message text is encoded as text: the search for a mark

`spelled_in` and `removed_from` of `crates/aprender-serve/src/control_marks.rs`. The marks are the
listed ones and, where no vocabulary was read, every `<|name|>` whose name is not empty and has no
whitespace.

- `reads_program`: the search of the program finds a mark exactly if one stands in the text. It is
  proved, not assumed.
- `removed_from_leaves_nothing`: the loop of `removed_from` ends and leaves no mark.
- `letters_pass_iff`: no vocabulary, in letters, where the whole of the joined texts is read. The
  whitespace of the program is a property of a letter.
-/

namespace ProvableContracts.MessageText

variable {α : Type*}

section Search

/-- The pieces between the letters of whitespace: the first one, and the others -/
def runs (ws : α → Bool) : List α → List α × List (List α)
  | [] => ([], [])
  | x :: t =>
    if ws x then ([], (runs ws t).1 :: (runs ws t).2)
    else (x :: (runs ws t).1, (runs ws t).2)

theorem runs_clean (ws : α → Bool) : ∀ (t : List α),
    ∀ r ∈ (runs ws t).1 :: (runs ws t).2, ∀ x ∈ r, ws x = false
  | [] => by simp [runs]
  | y :: t => by
    have ih := runs_clean ws t
    rw [runs]
    split_ifs with h
    · intro r hr
      rcases List.mem_cons.1 hr with e | hr
      · simp [e]
      · exact ih r hr
    · intro r hr x hx
      rcases List.mem_cons.1 hr with e | hr
      · rw [e] at hx
        rcases List.mem_cons.1 hx with e' | hx
        · rw [e']
          simpa using h
        · exact ih _ List.mem_cons_self x hx
      · exact ih r (List.mem_cons_of_mem _ hr) x hx

theorem runs_inside (ws : α → Bool) : ∀ (t : List α),
    (runs ws t).1 <+: t ∧ ∀ r ∈ (runs ws t).2, r <:+: t
  | [] => by simp [runs]
  | y :: t => by
    obtain ⟨h1, h2⟩ := runs_inside ws t
    rw [runs]
    split_ifs
    · refine ⟨List.nil_prefix, fun r hr => ?_⟩
      rcases List.mem_cons.1 hr with e | hr
      · rw [e]
        exact List.infix_cons h1.isInfix
      · exact List.infix_cons (h2 r hr)
    · exact ⟨List.cons_prefix_cons.2 ⟨rfl, h1⟩, fun r hr => List.infix_cons (h2 r hr)⟩

theorem prefix_in_first {ws : α → Bool} : ∀ (t m : List α), (∀ x ∈ m, ws x = false) →
    m <+: t → m <+: (runs ws t).1
  | [], m, _, h => by simp [List.prefix_nil.1 h]
  | _ :: _, [], _, _ => List.nil_prefix
  | y :: t, z :: m, free, h => by
    obtain ⟨e, h⟩ := List.cons_prefix_cons.1 h
    have hy : ws y = false := by
      rw [← e]
      exact free z List.mem_cons_self
    rw [runs, hy]
    simp only [Bool.false_eq_true, if_false]
    exact List.cons_prefix_cons.2
      ⟨e, prefix_in_first t m (fun x hx => free x (List.mem_cons_of_mem _ hx)) h⟩

theorem inside_a_run {ws : α → Bool} (m : List α) (free : ∀ x ∈ m, ws x = false) :
    ∀ (t : List α), m <:+: t → ∃ r ∈ (runs ws t).1 :: (runs ws t).2, m <:+: r
  | [], h => ⟨_, List.mem_cons_self, by simp [List.eq_nil_of_infix_nil h]⟩
  | y :: t, h => by
    rcases List.infix_cons_iff.1 h with h | h
    · exact ⟨_, List.mem_cons_self, (prefix_in_first (y :: t) m free h).isInfix⟩
    · obtain ⟨r, hr, i⟩ := inside_a_run m free t h
      rw [runs]
      split_ifs
      · exact ⟨r, List.mem_cons_of_mem _ hr, i⟩
      · rcases List.mem_cons.1 hr with e | hr
        · rw [e] at i
          exact ⟨_, List.mem_cons_self, List.infix_cons i⟩
        · exact ⟨r, List.mem_cons_of_mem _ hr, i⟩

variable [DecidableEq α]

/-- What follows the first `o p` -/
def after (o p : α) : List α → Option (List α)
  | [] => none
  | [_] => none
  | x :: y :: t => if x = o ∧ y = p then some t else after o p (y :: t)

/-- The letters up to the first `p c`, these two included -/
def upTo (p c : α) : List α → Option (List α)
  | [] => none
  | [_] => none
  | x :: y :: t => if x = p ∧ y = c then some [p, c] else (upTo p c (y :: t)).map (x :: ·)

/-- One piece: the first `o p`, one letter, and what follows up to the first `p c` -/
def nameIn (o p c : α) (run : List α) : Option (List α) :=
  match after o p run with
  | some (x :: rest) => (upTo p c rest).map (fun u => o :: p :: x :: u)
  | _ => none

/-- `a_name_in` -/
def firstName (ws : α → Bool) (o p c : α) (t : List α) : Option (List α) :=
  ((runs ws t).1 :: (runs ws t).2).findSome? (nameIn o p c)

/-- `o p name p c`, the name not empty and without whitespace: `<|name|>` -/
def Named (ws : α → Bool) (o p c : α) : Set (List α) :=
  {m | ∃ name, name ≠ [] ∧ (∀ x ∈ name, ws x = false) ∧ m = o :: p :: (name ++ [p, c])}

theorem after_is {o p : α} : ∀ (run rest : List α), after o p run = some rest →
    ∃ pre, run = pre ++ o :: p :: rest
  | [], _, h => by simp [after] at h
  | [_], _, h => by simp [after] at h
  | x :: y :: t, rest, h => by
    rw [after] at h
    split_ifs at h with c
    · have e : t = rest := by simpa using h
      exact ⟨[], by simp [c.1, c.2, e]⟩
    · obtain ⟨pre, e⟩ := after_is (y :: t) rest h
      exact ⟨x :: pre, by rw [e, List.cons_append]⟩

theorem after_finds {o p : α} (w : List α) : ∀ (u : List α),
    ∃ k, after o p (u ++ o :: p :: w) = some (k ++ w)
  | [] => ⟨[], by simp [after]⟩
  | [x] => by
    rw [List.singleton_append, after]
    split_ifs
    · exact ⟨[p], rfl⟩
    · exact ⟨[], by simp [after]⟩
  | x :: y :: u => by
    rw [List.cons_append, List.cons_append, after]
    split_ifs
    · exact ⟨u ++ [o, p], by simp⟩
    · exact after_finds w (y :: u)

theorem upTo_is {p c : α} : ∀ (r u : List α), upTo p c r = some u →
    (∃ a, u = a ++ [p, c]) ∧ u <+: r
  | [], _, h => by simp [upTo] at h
  | [_], _, h => by simp [upTo] at h
  | x :: y :: t, u, h => by
    rw [upTo] at h
    split_ifs at h with e
    · have hu : [p, c] = u := by simpa using h
      subst hu
      exact ⟨⟨[], rfl⟩, ⟨t, by simp [e.1, e.2]⟩⟩
    · obtain ⟨v, hv, hu⟩ := Option.map_eq_some_iff.1 h
      obtain ⟨⟨a, e1⟩, e2⟩ := upTo_is (y :: t) v hv
      subst hu
      exact ⟨⟨x :: a, by rw [e1, List.cons_append]⟩, List.cons_prefix_cons.2 ⟨rfl, e2⟩⟩

theorem upTo_finds {p c : α} (w : List α) : ∀ (u : List α),
    (upTo p c (u ++ p :: c :: w)).isSome = true
  | [] => by simp [upTo]
  | [x] => by
    rw [List.singleton_append, upTo]
    split_ifs
    · rfl
    · simp [upTo]
  | x :: y :: u => by
    rw [List.cons_append, List.cons_append, upTo]
    split_ifs
    · rfl
    · rw [Option.isSome_map]
      exact upTo_finds w (y :: u)

theorem nameIn_is {ws : α → Bool} {o p c : α} {run m : List α} (free : ∀ x ∈ run, ws x = false)
    (h : nameIn o p c run = some m) : m ∈ Named ws o p c ∧ m <:+: run := by
  rw [nameIn] at h
  split at h
  next x rest found =>
    obtain ⟨u, hu, e⟩ := Option.map_eq_some_iff.1 h
    obtain ⟨⟨a, ea⟩, ⟨v, ev⟩⟩ := upTo_is rest u hu
    obtain ⟨pre, er⟩ := after_is run (x :: rest) found
    have inside : o :: p :: x :: u <:+: run := by
      refine ⟨pre, v, ?_⟩
      rw [er, ← ev]
      simp
    subst e
    refine ⟨⟨x :: a, List.cons_ne_nil _ _, fun y hy => free y (inside.subset ?_), ?_⟩, inside⟩
    · rw [ea]
      rcases List.mem_cons.1 hy with k | k
      · simp [k]
      · simp [k]
    · rw [ea, List.cons_append]
  next => cases h

theorem nameIn_finds {o p c z : α} (a u v : List α) :
    (nameIn o p c (u ++ o :: p :: (z :: a ++ p :: c :: v))).isSome = true := by
  obtain ⟨k, e⟩ := after_finds (o := o) (p := p) (z :: a ++ p :: c :: v) u
  rw [nameIn, e]
  cases k with
  | nil =>
    show ((upTo p c (a ++ p :: c :: v)).map (fun w => o :: p :: z :: w)).isSome = true
    rw [Option.isSome_map]
    exact upTo_finds v a
  | cons x k =>
    show ((upTo p c (k ++ (z :: a ++ p :: c :: v))).map (fun w => o :: p :: x :: w)).isSome = true
    rw [Option.isSome_map]
    have := upTo_finds (p := p) (c := c) v (k ++ z :: a)
    rwa [List.append_assoc] at this

/-- What the search gives back is a name, and it stands in the text -/
theorem firstName_is {ws : α → Bool} {o p c : α} {t m : List α}
    (h : firstName ws o p c t = some m) : m ∈ Named ws o p c ∧ m <:+: t := by
  obtain ⟨r, hr, e⟩ := List.exists_of_findSome?_eq_some h
  obtain ⟨h1, h2⟩ := nameIn_is (runs_clean ws t r hr) e
  refine ⟨h1, h2.trans ?_⟩
  rcases List.mem_cons.1 hr with k | k
  · rw [k]
    exact (runs_inside ws t).1.isInfix
  · exact (runs_inside ws t).2 r k

/-- The search finds something exactly if a name stands in the text -/
theorem names_are_read {ws : α → Bool} {o p c : α} (ho : ws o = false) (hp : ws p = false)
    (hc : ws c = false) (t : List α) :
    (firstName ws o p c t).isSome = true ↔ Holds (Named ws o p c) t := by
  constructor
  · intro h
    obtain ⟨m, hm⟩ := Option.isSome_iff_exists.1 h
    exact ⟨m, firstName_is hm⟩
  · rintro ⟨m, ⟨name, ne, free, rfl⟩, i⟩
    have all : ∀ x ∈ o :: p :: (name ++ [p, c]), ws x = false := by
      intro x hx
      simp only [List.mem_cons, List.mem_append, List.not_mem_nil, or_false] at hx
      rcases hx with e | e | e | e | e
      · rw [e]; exact ho
      · rw [e]; exact hp
      · exact free x e
      · rw [e]; exact hp
      · rw [e]; exact hc
    obtain ⟨r, hr, u, v, e⟩ := inside_a_run _ all t i
    rw [firstName, List.findSome?_isSome_iff]
    refine ⟨r, hr, ?_⟩
    obtain ⟨z, a, k⟩ := List.exists_cons_of_ne_nil ne
    have shape : r = u ++ o :: p :: (z :: a ++ p :: c :: v) := by
      rw [← e, k]
      simp
    rw [shape]
    exact nameIn_finds a u v

/-- The marks of the program: the listed ones, and every name where no vocabulary was read -/
def Marks (ws : α → Bool) (o p c : α) (marks : List (List α)) (unread : Bool) : Set (List α) :=
  {m | m ∈ marks ∨ (unread = true ∧ m ∈ Named ws o p c)}

/-- `spelled_in` -/
def spelledIn (ws : α → Bool) (o p c : α) (marks : List (List α)) (unread : Bool)
    (t : List α) : Bool :=
  marks.any (fun m => decide (m <:+: t)) || (unread && (firstName ws o p c t).isSome)

/-- The program's search is true exactly if a mark stands in the text -/
theorem reads_program {ws : α → Bool} {o p c : α} (ho : ws o = false) (hp : ws p = false)
    (hc : ws c = false) {marks : List (List α)} {unread : Bool} (t : List α) :
    spelledIn ws o p c marks unread t = true ↔ Holds (Marks ws o p c marks unread) t := by
  simp only [spelledIn, Bool.or_eq_true, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq,
    names_are_read ho hp hc]
  constructor
  · rintro (⟨m, hm, i⟩ | ⟨u, m, hm, i⟩)
    · exact ⟨m, Or.inl hm, i⟩
    · exact ⟨m, Or.inr ⟨u, hm⟩, i⟩
  · rintro ⟨m, hm | ⟨u, hm⟩, i⟩
    · exact Or.inl ⟨m, hm, i⟩
    · exact Or.inr ⟨u, m, hm, i⟩

omit [DecidableEq α] in
theorem no_empty_mark {ws : α → Bool} {o p c : α} {marks : List (List α)} {unread : Bool}
    (letters : [] ∉ marks) : [] ∉ Marks ws o p c marks unread := by
  rintro (h | ⟨_, name, _, _, h⟩)
  · exact letters h
  · cases h

/-- `one_in`: the first listed mark that stands in the text, else a name where none was read -/
def oneIn (ws : α → Bool) (o p c : α) (marks : List (List α)) (unread : Bool) (t : List α) :
    Option (List α) :=
  match marks.find? (fun m => decide (m <:+: t)) with
  | some m => some m
  | none => if unread then firstName ws o p c t else none

/-- `removed_from`, with a counter that ends the loop -/
def removedFrom (ws : α → Bool) (o p c : α) (marks : List (List α)) (unread : Bool) :
    ℕ → List α → List α
  | 0, t => t
  | fuel + 1, t =>
    match oneIn ws o p c marks unread t with
    | none => t
    | some m => removedFrom ws o p c marks unread fuel (skipping m 0 t)

theorem oneIn_some {ws : α → Bool} {o p c : α} {marks : List (List α)} {unread : Bool}
    {t m : List α} (h : oneIn ws o p c marks unread t = some m) :
    m ∈ Marks ws o p c marks unread ∧ m <:+: t := by
  rw [oneIn] at h
  cases hf : marks.find? (fun m => decide (m <:+: t)) with
  | some k =>
    rw [hf] at h
    have e : k = m := by simpa using h
    rw [e] at hf
    exact ⟨Or.inl (List.mem_of_find?_eq_some hf), by simpa using List.find?_some hf⟩
  | none =>
    rw [hf] at h
    cases unread with
    | false => simp at h
    | true =>
      simp only [if_true] at h
      obtain ⟨h1, h2⟩ := firstName_is h
      exact ⟨Or.inr ⟨rfl, h1⟩, h2⟩

theorem oneIn_none {ws : α → Bool} {o p c : α} (ho : ws o = false) (hp : ws p = false)
    (hc : ws c = false) {marks : List (List α)} {unread : Bool} {t : List α}
    (h : oneIn ws o p c marks unread t = none) : ¬Holds (Marks ws o p c marks unread) t := by
  rw [← reads_program ho hp hc, Bool.not_eq_true]
  rw [oneIn] at h
  cases hf : marks.find? (fun m => decide (m <:+: t)) with
  | some k =>
    rw [hf] at h
    cases h
  | none =>
    rw [hf] at h
    rw [spelledIn, Bool.or_eq_false_iff]
    refine ⟨List.any_eq_false.2 (List.find?_eq_none.1 hf), ?_⟩
    cases unread with
    | false => rfl
    | true =>
      simp only [if_true] at h
      simp [h]

/-- The loop of `removed_from` is such a removal, and as many rounds as letters are enough -/
theorem removed_from_is_a_removal {ws : α → Bool} {o p c : α} (ho : ws o = false)
    (hp : ws p = false) (hc : ws c = false) {marks : List (List α)} (letters : [] ∉ marks)
    {unread : Bool} : ∀ (fuel : ℕ) (t : List α), t.length ≤ fuel →
      Removal (Marks ws o p c marks unread) t (removedFrom ws o p c marks unread fuel t)
  | 0, t, h => by
    have e : t = [] := List.eq_nil_of_length_eq_zero (Nat.le_zero.1 h)
    rw [removedFrom]
    refine .done ?_
    rintro ⟨m, hm, i⟩
    rw [e] at i
    exact no_empty_mark letters (List.eq_nil_of_infix_nil i ▸ hm)
  | fuel + 1, t, h => by
    rw [removedFrom]
    cases hm : oneIn ws o p c marks unread t with
    | none => exact .done (oneIn_none ho hp hc hm)
    | some m =>
      obtain ⟨h1, h2⟩ := oneIn_some hm
      have ne : m ≠ [] := fun e => no_empty_mark letters (e ▸ h1)
      have shorter := (without_length m _ t le_rfl).2 ne h2
      dsimp only
      rw [skipping_eq, List.drop_zero]
      exact .cut h1 h2
        (removed_from_is_a_removal ho hp hc letters fuel (without m t) (by omega))

theorem removed_from_leaves_nothing {ws : α → Bool} {o p c : α} (ho : ws o = false)
    (hp : ws p = false) (hc : ws c = false) {marks : List (List α)} (letters : [] ∉ marks)
    {unread : Bool} (t : List α) :
    ¬Holds (Marks ws o p c marks unread) (removedFrom ws o p c marks unread t.length t) :=
  nothing_left (removed_from_is_a_removal ho hp hc letters t.length t le_rfl)

/-- No vocabulary, in letters: the whole of the joined texts is read, and the program's own search
finds every name -/
theorem letters_pass_iff (ws : Char → Bool) (o p c : Char) (ho : ws o = false)
    (hp : ws p = false) (hc : ws c = false) (marks : List (List Char)) (letters : [] ∉ marks)
    (trim : List Char → List Char) (messages : List (List (List Char))) (tools : List Char) :
    verdict (spelledIn ws o p c marks true) trim (fun _ => 0) messages tools = .fine ↔
      (∀ fields ∈ messages, (∀ f ∈ fields, ¬Holds (Marks ws o p c marks true) f) ∧
          ¬Holds (Marks ws o p c marks true) (fields.map trim).flatten ∧
          ¬Holds (Marks ws o p c marks true) fields.flatten) ∧
        ¬Holds (Marks ws o p c marks true) (messages.map (body trim)).flatten ∧
        ¬Holds (Marks ws o p c marks true) (messages.map (body id)).flatten ∧
        ¬Holds (Marks ws o p c marks true) tools :=
  passes_iff (reads_program ho hp hc) (fun _ _ _ => Nat.zero_le _) (no_empty_mark letters)
    messages tools

/-- `NameTail`: 5-state streaming automaton (+ absorbing `matched`) for `<|name|>` across seams. -/
inductive NameState
  | idle
  | lt
  | open_
  | name
  | namePipe
  | matched
  deriving DecidableEq

def nameStep (ws : α → Bool) (o p c : α) (s : NameState) (x : α) : NameState :=
  match s with
  | .matched => .matched
  | .idle => if ws x then .idle else if x = o then .lt else .idle
  | .lt => if ws x then .idle else if x = p then .open_ else if x = o then .lt else .idle
  | .open_ => if ws x then .idle else .name
  | .name => if ws x then .idle else if x = p then .namePipe else .name
  | .namePipe => if ws x then .idle else if x = c then .matched else if x = p then .namePipe else .name

def nameRun (ws : α → Bool) (o p c : α) : NameState → List α → NameState
  | s, [] => s
  | s, x :: t => nameRun ws o p c (nameStep ws o p c s x) t

theorem nameRun_append (ws : α → Bool) (o p c : α) :
    ∀ (s : NameState) (a b : List α),
      nameRun ws o p c s (a ++ b) = nameRun ws o p c (nameRun ws o p c s a) b
  | _, [], _ => rfl
  | s, x :: a, b => nameRun_append ws o p c (nameStep ws o p c s x) a b

private theorem nameRun_matched_stay (ws : α → Bool) (o p c : α) :
    ∀ (t : List α), nameRun ws o p c .matched t = .matched
  | [] => rfl
  | _ :: t => nameRun_matched_stay ws o p c t

private def NameInv (ws : α → Bool) (o p c : α) (acc : List α) : NameState → Prop
  | .idle => True
  | .lt => ∃ u, acc = u ++ [o]
  | .open_ => ∃ u, acc = u ++ [o, p]
  | .name => ∃ u nm, nm ≠ [] ∧ (∀ x ∈ nm, ws x = false) ∧ acc = u ++ o :: p :: nm
  | .namePipe => ∃ u nm, nm ≠ [] ∧ (∀ x ∈ nm, ws x = false) ∧ acc = u ++ o :: p :: (nm ++ [p])
  | .matched => Holds (Named ws o p c) acc

private theorem nameStep_inv {ws : α → Bool} {o p c : α} (hp : ws p = false)
    {s : NameState} {acc : List α} (h : NameInv ws o p c acc s) (x : α) :
    NameInv ws o p c (acc ++ [x]) (nameStep ws o p c s x) := by
  cases s with
  | matched =>
    obtain ⟨m, hm, hi⟩ := h
    exact ⟨m, hm, hi.trans (List.prefix_append acc [x]).isInfix⟩
  | idle =>
    simp only [nameStep]
    split_ifs with hws ho
    · trivial
    · rw [ho]; exact ⟨acc, rfl⟩
    · trivial
  | lt =>
    simp only [nameStep]
    split_ifs with hws hxp hxo
    · trivial
    · rw [hxp]; obtain ⟨u, rfl⟩ := h; exact ⟨u, by simp⟩
    · rw [hxo]; exact ⟨acc, rfl⟩
    · trivial
  | open_ =>
    simp only [nameStep]
    split_ifs with hws
    · trivial
    · obtain ⟨u, rfl⟩ := h
      exact ⟨u, [x], List.cons_ne_nil _ _, fun y hy => by
        rw [List.mem_singleton.1 hy]; exact Bool.eq_false_iff.2 hws, by simp⟩
  | name =>
    simp only [nameStep]
    split_ifs with hws hxp
    · trivial
    · rw [hxp]; obtain ⟨u, nm, hne, hfree, rfl⟩ := h
      exact ⟨u, nm, hne, hfree, by simp⟩
    · obtain ⟨u, nm, hne, hfree, rfl⟩ := h
      refine ⟨u, nm ++ [x], by simp, fun y hy => ?_, by simp⟩
      rcases List.mem_append.1 hy with hy | hy
      · exact hfree y hy
      · rw [List.mem_singleton.1 hy]; exact Bool.eq_false_iff.2 hws
  | namePipe =>
    simp only [nameStep]
    split_ifs with hws hxc hxp
    · trivial
    · rw [hxc]; obtain ⟨u, nm, hne, hfree, rfl⟩ := h
      refine ⟨o :: p :: (nm ++ [p, c]), ⟨nm, hne, hfree, rfl⟩, ⟨u, [], ?_⟩⟩
      simp
    · rw [hxp]; obtain ⟨u, nm, hne, hfree, rfl⟩ := h
      refine ⟨u, nm ++ [p], by simp, fun y hy => ?_, by simp⟩
      rcases List.mem_append.1 hy with hy | hy
      · exact hfree y hy
      · rw [List.mem_singleton.1 hy]; exact hp
    · obtain ⟨u, nm, hne, hfree, rfl⟩ := h
      refine ⟨u, nm ++ [p, x], by simp, fun y hy => ?_, by simp⟩
      rcases List.mem_append.1 hy with hy | hy
      · exact hfree y hy
      · rcases List.mem_cons.1 hy with rfl | hy
        · exact hp
        · rw [List.mem_singleton.1 hy]; exact Bool.eq_false_iff.2 hws

private theorem nameRun_inv {ws : α → Bool} {o p c : α} (hp : ws p = false) :
    ∀ (t : List α) (s : NameState) (acc : List α),
      NameInv ws o p c acc s → NameInv ws o p c (acc ++ t) (nameRun ws o p c s t)
  | [], _, _, h => by simpa [nameRun] using h
  | x :: t, s, acc, h => by
    have h1 := nameStep_inv hp h x
    have h2 := nameRun_inv hp t (nameStep ws o p c s x) (acc ++ [x]) h1
    simpa [nameRun, List.append_assoc] using h2

private def inName (s : NameState) : Prop :=
  s = .name ∨ s = .namePipe ∨ s = .matched

private theorem nameStep_inName {ws : α → Bool} {o p c : α} {s : NameState} {x : α}
    (hs : inName s) (hx : ws x = false) : inName (nameStep ws o p c s x) := by
  rcases hs with rfl | rfl | rfl
  · simp only [nameStep, hx, Bool.false_eq_true, if_false]
    split_ifs <;> simp [inName]
  · simp only [nameStep, hx, Bool.false_eq_true, if_false]
    split_ifs <;> simp [inName]
  · simp [nameStep, inName]

private theorem nameRun_inName {ws : α → Bool} {o p c : α} :
    ∀ (a : List α) (s : NameState), inName s → (∀ x ∈ a, ws x = false) →
      inName (nameRun ws o p c s a)
  | [], _, hs, _ => hs
  | x :: a, _, hs, ha =>
    nameRun_inName a _ (nameStep_inName hs (ha x List.mem_cons_self))
      (fun y hy => ha y (List.mem_cons_of_mem _ hy))

private theorem nameStep_opz {ws : α → Bool} {o p c : α} (ho : ws o = false)
    (hp : ws p = false) {z : α} (hz : ws z = false) (s : NameState) :
    inName (nameRun ws o p c s [o, p, z]) := by
  cases s <;>
    simp only [nameRun, nameStep, ho, hp, hz, Bool.false_eq_true, if_false, ite_true] <;>
    (try split_ifs) <;>
    simp [inName]

/-- The 5-state streaming automaton matches `t` exactly if `<|name|>` stands in `t`. -/
theorem nameRun_matched_iff {ws : α → Bool} {o p c : α} (ho : ws o = false)
    (hp : ws p = false) (hc : ws c = false) (t : List α) :
    nameRun ws o p c .idle t = .matched ↔ Holds (Named ws o p c) t := by
  constructor
  · intro h
    have hi := nameRun_inv (ws := ws) (o := o) (p := p) (c := c) hp t .idle [] trivial
    rw [List.nil_append, h] at hi
    exact hi
  · rintro ⟨m, ⟨nm, hne, hfree, rfl⟩, u, v, rfl⟩
    obtain ⟨z, a, rfl⟩ := List.exists_cons_of_ne_nil hne
    have hz : ws z = false := hfree z List.mem_cons_self
    have ha : ∀ x ∈ a, ws x = false := fun x hx => hfree x (List.mem_cons_of_mem _ hx)
    have hsplit : u ++ (o :: p :: ((z :: a) ++ [p, c])) ++ v =
        u ++ ([o, p, z] ++ a ++ [p, c]) ++ v := by simp
    rw [hsplit, nameRun_append, nameRun_append, nameRun_append, nameRun_append]
    let s1 := nameRun ws o p c (nameRun ws o p c .idle u) [o, p, z]
    have h1 : inName s1 := nameStep_opz ho hp hz _
    let s2 := nameRun ws o p c s1 a
    have h2 : inName s2 := nameRun_inName a s1 h1 ha
    have h3 : nameRun ws o p c s2 [p, c] = .matched := by
      rcases h2 with h | h | h <;> by_cases hpc : p = c <;>
        simp [h, hpc, nameRun, nameStep, hp, hc]
    change nameRun ws o p c (nameRun ws o p c s2 [p, c]) v = .matched
    rw [h3, nameRun_matched_stay]

end Search

/-- The loop runs: with 60 as `<`, 124 as `|`, 62 as `>` and no vocabulary, `<<|x|>|y|>` is
emptied -/
example :
    removedFrom (fun x => x == 32) 60 124 62 [] true 11
      [60, 60, 124, 120, 124, 62, 124, 121, 124, 62] = ([] : List ℕ) := by
  decide

end ProvableContracts.MessageText
