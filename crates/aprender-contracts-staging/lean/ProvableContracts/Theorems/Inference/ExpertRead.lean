import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# Reading only the experts a token is routed to

A tensor of experts holds `n` matrices of `size` bytes, one behind the other, from place `start` of
the file. The CPU step for Qwen4 read all of it and cut out the experts the router chose. For large
tensors it now reads each chosen expert from the file (`ExpertStack::expert` in
`crates/aprender-serve/src/qwen4_cpu_runner.rs`).
-/

namespace ProvableContracts.ExpertRead

variable {B S : Type*}

/-- `len` bytes of the file from place `start` -/
def read (file : List B) (start len : ℕ) : List B := (file.drop start).take len

/-- As it was: read the whole tensor, then cut out the expert -/
def cutOut (file : List B) (start size n id : ℕ) : List B :=
  read (read file start (n * size)) (id * size) size

/-- As it is: read the expert alone -/
def readAlone (file : List B) (start size id : ℕ) : List B := read file (start + id * size) size

/-- The step adds up the chosen experts one after the other. `take_in` stands for all it does with
the matrix of one expert, `bytes` for the way it gets them. -/
def step (take_in : S → ℕ → List B → S) (bytes : ℕ → List B) (chosen : List ℕ) (out : S) : S :=
  chosen.foldl (fun s id => take_in s id (bytes id)) out

/-- The bytes of expert `id`, read alone, are those cut out of the whole tensor. The file may be too
short: then both are short in the same way. -/
theorem expert_alone (file : List B) (start size n id : ℕ) (h : id < n) :
    readAlone file start size id = cutOut file start size n id := by
  have fits : size ≤ n * size - id * size := by
    rw [← Nat.sub_mul]
    exact Nat.le_mul_of_pos_left size (by omega)
  simp only [readAlone, cutOut, read]
  rw [List.drop_take, List.take_take, List.drop_drop, Nat.min_eq_left fits]

/-- Byte `i` of the expert is byte `start + id * size + i` of the file -/
theorem right_bytes (file : List B) (start size id i : ℕ) (h : i < size) :
    (readAlone file start size id)[i]? = file[start + id * size + i]? := by
  simp [readAlone, read, h, List.getElem?_drop]

/-- If the file holds the tensor, the expert has all its bytes -/
theorem whole_expert (file : List B) (start size n id : ℕ) (h : id < n)
    (long : start + n * size ≤ file.length) : (readAlone file start size id).length = size := by
  have : (id + 1) * size ≤ n * size := Nat.mul_le_mul_right size h
  rw [Nat.add_mul] at this
  simp only [readAlone, read, List.length_take, List.length_drop]
  omega

/-- The step gives the same result either way -/
theorem same_step (file : List B) (start size n : ℕ) (take_in : S → ℕ → List B → S) (out : S)
    (chosen : List ℕ) (h : ∀ id ∈ chosen, id < n) :
    step take_in (readAlone file start size) chosen out =
      step take_in (cutOut file start size n) chosen out := by
  induction chosen generalizing out with
  | nil => rfl
  | cons id rest ih =>
    simp only [step, List.foldl_cons]
    rw [expert_alone file start size n id (h id (by simp))]
    exact ih _ fun j hj => h j (by simp [hj])

/-- An expert past the end would read the bytes of the next tensor: `h` is needed -/
example : readAlone [1, 2, 3] 0 1 2 ≠ cutOut [1, 2, 3] 0 1 2 2 := by decide

/-! ## Cases

The test `an_expert_read_alone_gives_the_proved_cases` reads the same lines. A case is: the number
of experts, how many values one has, which expert, and its values. The tensor of a case holds the
numbers 0, 1, 2, … -/

/-- Two values that are not the tensor's, then the tensor -/
def fileOf (len : ℕ) : List ℕ := [250, 251] ++ List.range len

def cases : List (ℕ × ℕ × ℕ × List ℕ) :=
  [
  (3, 8, 0, [0, 1, 2, 3, 4, 5, 6, 7]),
  (3, 8, 1, [8, 9, 10, 11, 12, 13, 14, 15]),
  (3, 8, 2, [16, 17, 18, 19, 20, 21, 22, 23]),
  (9, 4, 8, [32, 33, 34, 35]),
  (1, 6, 0, [0, 1, 2, 3, 4, 5])]

theorem cases_hold : ∀ c ∈ cases,
    readAlone (fileOf (c.1 * c.2.1)) 2 c.2.1 c.2.2.1 = c.2.2.2 ∧
      cutOut (fileOf (c.1 * c.2.1)) 2 c.2.1 c.1 c.2.2.1 = c.2.2.2 := by
  decide

end ProvableContracts.ExpertRead
