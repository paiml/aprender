import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# A test made at the first use gives what a test at the start gave

`jacobi_sweep` (`crates/aprender-compute/src/eigen/mod.rs`) asked at its start whether the matrix is
symmetric bit for bit. It now asks when the first rotation comes, so a sweep without a rotation does
not pay for it. Nothing is written before the first rotation.

`turn x a` is what the step for one pair does with the matrix `a`: `none` if it writes nothing, else
the write, which depends on the answer of the test. `test` and `turn` are any functions.
-/

namespace ProvableContracts.LazyTest

variable {X A : Type*}

/-- Before: the answer `d` was there from the start -/
def eagerStep (turn : X → A → Option (Bool → A)) (d : Bool) (a : A) (x : X) : A :=
  match turn x a with
  | none => a
  | some write => write d

/-- Now: the test is made at the first write and its answer is kept -/
def lazyStep (test : A → Bool) (turn : X → A → Option (Bool → A)) (s : A × Option Bool) (x : X) :
    A × Option Bool :=
  match turn x s.1 with
  | none => s
  | some write => (write (s.2.getD (test s.1)), some (s.2.getD (test s.1)))

theorem after_the_first_write (test : A → Bool) (turn : X → A → Option (Bool → A)) (d : Bool) :
    ∀ (pairs : List X) (a : A),
      (pairs.foldl (lazyStep test turn) (a, some d)).1 = pairs.foldl (eagerStep turn d) a
  | [], _ => rfl
  | x :: pairs, a => by
    simp only [List.foldl_cons, lazyStep, eagerStep]
    cases turn x a with
    | none => exact after_the_first_write test turn d pairs a
    | some write => exact after_the_first_write test turn d pairs (write d)

/-- The whole sweep gives the same matrix -/
theorem same_sweep (test : A → Bool) (turn : X → A → Option (Bool → A)) :
    ∀ (pairs : List X) (a : A),
      (pairs.foldl (lazyStep test turn) (a, none)).1 = pairs.foldl (eagerStep turn (test a)) a
  | [], _ => rfl
  | x :: pairs, a => by
    simp only [List.foldl_cons, lazyStep, eagerStep]
    cases turn x a with
    | none => exact same_sweep test turn pairs a
    | some write => exact after_the_first_write test turn _ pairs _

end ProvableContracts.LazyTest
