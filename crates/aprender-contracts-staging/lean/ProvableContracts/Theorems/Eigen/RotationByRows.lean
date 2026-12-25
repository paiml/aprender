import Mathlib.Logic.Function.Basic
import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# A Jacobi sweep that turns rows instead of columns

`jacobi_sweep` (`crates/aprender-compute/src/eigen/mod.rs`) turned two columns of the matrix and
copied them to the two rows. For a matrix that is symmetric bit for bit it now turns the two rows,
which lie in one piece in memory, copies row `q` to column `q`, and copies row `p` to column `p`
only after the last turn with this `p`. Until then column `p` holds old values.

`first` and `second` stand for `c * x - s * y` and `s * x + c * y`, `look` for the test against the
tolerance and the formulas for the turn, `note` for all that is done beside the matrix: the
eigenvectors and the flag that says whether the sweep changed anything. All are any functions, so
the theorem holds with all roundings.
-/

namespace ProvableContracts.RotationByRows

variable {ι V E : Type*} [DecidableEq ι]

structure Turn (V : Type*) where
  first : V → V → V
  second : V → V → V
  app : V
  aqq : V

/-- `set_crossings` -/
def crossings (zero : V) (t : Turn V) (p q : ι) (a : ι → ι → V) : ι → ι → V := fun r c =>
  if r = p ∧ c = p then t.app else if r = q ∧ c = q then t.aqq
  else if r = p ∧ c = q ∨ r = q ∧ c = p then zero else a r c

/-- `copy_row_to_column` -/
def copyRow (i : ι) (a : ι → ι → V) : ι → ι → V := fun r c => if c = i then a i r else a r c

/-- `apply_by_rows` -/
def byRows (zero : V) (t : Turn V) (p q : ι) (a : ι → ι → V) : ι → ι → V :=
  copyRow q (crossings zero t p q fun r c =>
    if r = p then t.first (a p c) (a q c) else if r = q then t.second (a p c) (a q c) else a r c)

/-- `apply_by_columns` -/
def byColumns (zero : V) (t : Turn V) (p q : ι) (a : ι → ι → V) : ι → ι → V :=
  crossings zero t p q fun r c =>
    if r = p then t.first (a c p) (a c q) else if r = q then t.second (a c p) (a c q)
    else if c = p then t.first (a r p) (a r q) else if c = q then t.second (a r p) (a r q)
    else a r c

def Mirrored (a : ι → ι → V) : Prop := ∀ r c, a r c = a c r

/-- Equal but for column `i`, which is right only where it crosses row `i` -/
def Near (i : ι) (a b : ι → ι → V) : Prop := ∀ r c, c ≠ i ∨ r = i → a r c = b r c

omit [DecidableEq ι] in
theorem near_self (i : ι) (a : ι → ι → V) : Near i a a := fun _ _ _ => rfl

theorem copy_symmetric {i : ι} {a b : ι → ι → V} (h : Near i a b) (s : Mirrored b) :
    copyRow i a = b := by
  funext r c
  rw [copyRow]
  split_ifs with e
  · rw [h i r (.inr rfl), s, e]
  · exact h r c (.inl e)

theorem columns_symmetric (zero : V) (t : Turn V) {p q : ι} (hpq : p ≠ q) {a : ι → ι → V}
    (s : Mirrored a) : Mirrored (byColumns zero t p q a) := by
  intro r c
  have := s r c
  by_cases h1 : r = p <;> by_cases h2 : r = q <;> by_cases h3 : c = p <;> by_cases h4 : c = q <;>
    simp_all [byColumns, crossings]

theorem rows_near_columns (zero : V) (t : Turn V) {p q : ι} (hpq : p ≠ q) {a b : ι → ι → V}
    (s : Mirrored b) (h : Near p a b) : Near p (byRows zero t p q a) (byColumns zero t p q b) := by
  have row_p : ∀ c, a p c = b c p := fun c => (h p c (.inr rfl)).trans (s p c)
  have row_q : ∀ c, c ≠ p → a q c = b c q := fun c hc => (h q c (.inl hc)).trans (s q c)
  have hqp : q ≠ p := hpq.symm
  intro r c hrc
  by_cases h1 : r = p
  · subst h1
    by_cases h3 : c = r <;> by_cases h4 : c = q <;>
      simp_all [byRows, byColumns, crossings, copyRow]
  · have hc : c ≠ p := hrc.resolve_right h1
    have hr := h r c (.inl hc)
    by_cases h2 : r = q <;> by_cases h4 : c = q <;>
      simp_all [byRows, byColumns, crossings, copyRow]

section Sweep

variable (zero : V) (look : V → V → V → Option (Turn V)) (note : ι → ι → V → V → V → E → E)

/-- One step of the old loop -/
def oldStep (i : ι) (s : (ι → ι → V) × E) (j : ι) : (ι → ι → V) × E :=
  (match look (s.1 i i) (s.1 j j) (s.1 i j) with
    | none => s.1
    | some t => byColumns zero t i j s.1,
   note i j (s.1 i i) (s.1 j j) (s.1 i j) s.2)

/-- One step of the new loop; the flag is `column_i_is_stale` -/
def newStep (i : ι) (s : (ι → ι → V) × Bool × E) (j : ι) : (ι → ι → V) × Bool × E :=
  match look (s.1 i i) (s.1 j j) (s.1 i j) with
  | none => (s.1, s.2.1, note i j (s.1 i i) (s.1 j j) (s.1 i j) s.2.2)
  | some t => (byRows zero t i j s.1, true, note i j (s.1 i i) (s.1 j j) (s.1 i j) s.2.2)

/-- All pairs with one `i`, then the late copy -/
def newRow (js : ι → List ι) (s : (ι → ι → V) × E) (i : ι) : (ι → ι → V) × E :=
  let e := (js i).foldl (newStep zero look note i) (s.1, false, s.2)
  (if e.2.1 then copyRow i e.1 else e.1, e.2.2)

def oldRow (js : ι → List ι) (s : (ι → ι → V) × E) (i : ι) : (ι → ι → V) × E :=
  (js i).foldl (oldStep zero look note i) s

theorem inner_loop (i : ι) : ∀ (js : List ι), i ∉ js →
    ∀ {a b : ι → ι → V} {stale : Bool} {e : E},
    Mirrored b → Near i a b → (stale = false → a = b) →
    let new := js.foldl (newStep zero look note i) (a, stale, e)
    let old := js.foldl (oldStep zero look note i) (b, e)
    Mirrored old.1 ∧ Near i new.1 old.1 ∧ (new.2.1 = false → new.1 = old.1) ∧ new.2.2 = old.2
  | [], _, _, _, _, _, s, h, f => ⟨s, h, f, rfl⟩
  | j :: js, hi, a, b, stale, e, s, h, f => by
    rw [List.mem_cons, not_or] at hi
    have h1 : a i i = b i i := h i i (.inr rfl)
    have h2 : a j j = b j j := h j j (.inl (Ne.symm hi.1))
    have h3 : a i j = b i j := h i j (.inr rfl)
    simp only [List.foldl_cons, newStep, oldStep, h1, h2, h3]
    cases look (b i i) (b j j) (b i j) with
    | none => exact inner_loop i js hi.2 s h f
    | some t =>
      exact inner_loop i js hi.2 (columns_symmetric zero t hi.1 s)
        (rows_near_columns zero t hi.1 s h) (by simp)

/-- For a symmetric matrix the new sweep gives the matrix of the old one, bit for bit, and all
that is kept beside it, and the matrix is symmetric again. `js i` are the `j` for `i`, never `i`
itself. -/
theorem same_sweep (js : ι → List ι) (other : ∀ i, i ∉ js i) :
    ∀ (rows : List ι) (a : ι → ι → V) (e : E), Mirrored a →
      rows.foldl (newRow zero look note js) (a, e) = rows.foldl (oldRow zero look note js) (a, e) ∧
        Mirrored (rows.foldl (oldRow zero look note js) (a, e)).1
  | [], _, _, s => ⟨rfl, s⟩
  | i :: rows, a, e, s => by
    obtain ⟨h1, h2, h3, h4⟩ := inner_loop zero look note i (js i) (other i) (e := e)
      (stale := false) s (near_self i a) fun _ => rfl
    have row : newRow zero look note js (a, e) i = oldRow zero look note js (a, e) i := by
      refine Prod.ext ?_ h4
      simp only [newRow, oldRow]
      split_ifs with g
      · exact copy_symmetric h2 h1
      · exact h3 (by simpa using g)
    simp only [List.foldl_cons, row]
    exact same_sweep js other rows _ _ h1

end Sweep

/-! ## Cases for a sweep over whole numbers

The test `jacobi_sweep_gives_the_proved_cases` reads the same lines and runs `jacobi_sweep`. All
numbers here are the program's times `2 ^ 21`. The one pair that is turned has `app = 0`, `apq = 4`
and `aqq = 2 ^ 23`, so the program gets `c = 1` and `s = 2 ^ -21`, both exact, and the `f32` sum for
the new `aqq` rounds back to `aqq`. A case is: the size of the matrix, the two numbers `x` and `y`
that stand in the rest of the first two rows, and what those two become. -/

def unit : ℤ := 2 ^ 21

/-- The test against the tolerance 2 and the turn of the program, on these numbers -/
def wholeLook (app aqq apq : ℤ) : Option (Turn ℤ) :=
  if apq.natAbs < 2 * unit.natAbs then none
  else some ⟨fun x y => x - y / unit, fun x y => x / unit + y, app - apq / unit, aqq⟩

/-- Rows and columns 0 and 1 hold `x` and `y`; the other values are those where they cross -/
def frame (pp pq qq x y : ℤ) : ℕ → ℕ → ℤ := fun r c =>
  if min r c = 0 then if max r c = 0 then pp else if max r c = 1 then pq else x
  else if min r c = 1 then if max r c = 1 then qq else y
  else 0

/-- The new sweep over a matrix of size `n` -/
def swept (n : ℕ) (x y : ℤ) : (ℕ → ℕ → ℤ) × Unit :=
  (List.range n).foldl
    (newRow 0 wholeLook (fun _ _ _ _ _ e => e) fun i => List.range' (i + 1) (n - (i + 1)))
    (frame 0 (4 * unit) (2 ^ 23 * unit) (x * unit) (y * unit), ())

def cases : List (ℕ × ℤ × ℤ × ℤ × ℤ) :=
  [
  (3, 1, 1, 2097151, 2097153),
  (4, 1, -1, 2097153, -2097151),
  (8, 1, 1, 2097151, 2097153),
  (8, 1, -1, 2097153, -2097151),
  (8, -1, 1, -2097153, 2097151),
  (8, 0, 1, -1, 2097152)]

theorem cases_hold : ∀ c ∈ cases, ∀ r < c.1, ∀ k < c.1,
    (swept c.1 c.2.1 c.2.2.1).1 r k =
      frame (-4) 0 (2 ^ 23 * unit) c.2.2.2.1 c.2.2.2.2 r k := by
  decide +kernel

end ProvableContracts.RotationByRows
