import Mathlib.Data.List.Basic
import Mathlib.Logic.Function.Basic
import Mathlib.Tactic

/-!
# Threads that write only their own part

The cached attention step (`compute_attention_with_cache`, `attention_with_cache_gqa_into` in
`crates/aprender-serve`) runs its query heads on several threads. Every head reads the cache, which
nobody writes meanwhile, and writes only its own part of the output.

A run is the list of all writes in the order in which they happened; a write names its head and
changes the part of that head. Nothing is assumed about what a write computes, so the theorems hold
for the function with all its roundings.
-/

namespace ProvableContracts.OwnPart

variable {ι β : Type*} [DecidableEq ι]

/-- The output after the writes, one after the other -/
def run (writes : List (ι × (β → β))) (out : ι → β) : ι → β :=
  writes.foldl (fun out w => Function.update out w.1 (w.2 (out w.1))) out

/-- The part of a head is what its own writes make of it; the others do not matter -/
theorem own_writes_only (h : ι) : ∀ (writes : List (ι × (β → β))) (out : ι → β),
    run writes out h = (writes.filter (·.1 = h)).foldl (fun x w => w.2 x) (out h)
  | [], _ => rfl
  | w :: ws, out => by
    have ih := own_writes_only h ws (Function.update out w.1 (w.2 (out w.1)))
    simp only [run, List.foldl_cons] at ih ⊢
    rw [ih]
    by_cases e : w.1 = h
    · subst e
      simp
    · simp [e, Function.update_of_ne (Ne.symm e)]

/-- Two runs in which every head does its own writes in its own order give the same output, however
the threads take turns -/
theorem turns_do_not_matter {a b : List (ι × (β → β))}
    (h : ∀ i, a.filter (·.1 = i) = b.filter (·.1 = i)) (out : ι → β) : run a out = run b out := by
  funext i
  rw [own_writes_only, own_writes_only, h i]

/-- Query head `i` of the group of key-value head `kv`, with `q` heads in a group -/
def headOf (q kv i : ℕ) : ℕ := kv * q + i

/-- Split into threads, a group is still counted right: every query head below `n * q` has one group
and one place in it. -/
theorem one_place_for_every_head {q : ℕ} (hq : 0 < q) (n h : ℕ) (hh : h < n * q) :
    ∃! at_ : ℕ × ℕ, at_.1 < n ∧ at_.2 < q ∧ headOf q at_.1 at_.2 = h := by
  simp only [headOf]
  refine ⟨(h / q, h % q), ⟨Nat.div_lt_of_lt_mul (by rwa [mul_comm]), Nat.mod_lt _ hq,
    by rw [mul_comm]; exact Nat.div_add_mod h q⟩, ?_⟩
  rintro ⟨a, b⟩ ⟨-, hb, rfl⟩
  have hb : b < q := hb
  ext
  · simp [mul_comm a q, Nat.mul_add_div hq, Nat.div_eq_of_lt hb]
  · simp [mul_comm a q, Nat.mod_eq_of_lt hb]

/-- The write of step `k` to the cell `c` of a matrix product: one more product is added -/
def product {K V : Type*} (add : V → V → V) (term : ι → K → V) (c : ι) (k : K) : ι × (V → V) :=
  (c, fun v => add v (term c k))

/-- All writes of a tile: strip by strip, and inside a strip step by step -/
def tileWrites {K V : Type*} (add : V → V → V) (term : ι → K → V) (steps : List K)
    (strips : List (List ι)) : List (ι × (V → V)) :=
  strips.flatMap fun s => steps.flatMap fun k => s.map (product add term · k)

/-- The plain loop: step by step, and inside a step every cell -/
def plainWrites {K V : Type*} (add : V → V → V) (term : ι → K → V) (steps : List K)
    (cells : List ι) : List (ι × (V → V)) :=
  steps.flatMap fun k => cells.map (product add term · k)

/-- A tile, written strip by strip and inside a strip step by step: every cell of the tile gets
its products in the order of the steps, and no other cell changes. The strips of the edge kernels in
`crates/aprender-compute/src/blis/microkernels/edge.rs` are the vectors of a row; with one strip
for the whole tile this is the plain loop. `add` is any function, so the roundings are included. -/
theorem tile {K V : Type*} (add : V → V → V) (term : ι → K → V) (steps : List K) (out : ι → V)
    (c : ι) : ∀ strips : List (List ι), strips.flatten.Nodup →
      run (tileWrites add term steps strips) out c =
        if c ∈ strips.flatten then steps.foldl (fun v k => add v (term c k)) (out c)
        else out c := by
  simp only [tileWrites]
  have one : ∀ (k : K) (s : List ι), s.Nodup →
      (s.map (product add term · k)).filter (·.1 = c) =
        if c ∈ s then [product add term c k] else [] := by
    intro k s
    induction s with
    | nil => simp
    | cons x s ih =>
      intro h
      obtain ⟨hx, hs⟩ := List.nodup_cons.1 h
      by_cases e : x = c
      · subst e
        simp only [product, List.map_cons, List.filter_cons, decide_true, if_true,
          List.mem_cons, true_or, List.cons.injEq, true_and]
        simp only [List.filter_eq_nil_iff, List.mem_map]
        rintro _ ⟨a, ha, rfl⟩
        simpa using fun e : a = x => hx (e ▸ ha)
      · rw [List.map_cons, List.filter_cons_of_neg (by simpa [product] using e), ih hs]
        simp [Ne.symm e]
  intro strips
  induction strips generalizing out with
  | nil => simp [run]
  | cons s strips ih =>
    intro h
    rw [List.flatten_cons, List.nodup_append] at h
    obtain ⟨hs, hr, apart⟩ := h
    rw [List.flatMap_cons, run, List.foldl_append]
    change run _ (run _ out) c = _
    rw [ih _ hr, own_writes_only, List.filter_flatMap]
    simp only [one _ s hs, List.flatten_cons, List.mem_append]
    by_cases hc : c ∈ s
    · have : c ∉ strips.flatten := fun g => apart c hc c g rfl
      simp [hc, this, product, List.foldl_flatMap]
    · have none_ : ∀ l : List K, l.flatMap (fun _ => ([] : List (ι × (V → V)))) = [] := by
        intro l
        induction l <;> simp_all
      simp [hc, none_]

/-- So the vector kernel and the plain loop give the same tile -/
theorem same_tile {K V : Type*} (add : V → V → V) (term : ι → K → V) (steps : List K)
    (out : ι → V) (strips : List (List ι)) (h : strips.flatten.Nodup) :
    run (tileWrites add term steps strips) out =
      run (plainWrites add term steps strips.flatten) out := by
  funext c
  have plain := tile add term steps out c [strips.flatten] (by simpa using h)
  rw [tile add term steps out c strips h]
  simpa [tileWrites, plainWrites] using plain.symm

/-- The same when the steps come in blocks and every block does all strips before the next one
starts: a cell gets the products of all blocks in order -/
theorem tile_in_blocks {K V : Type*} (add : V → V → V) (term : ι → K → V) (c : ι)
    (strips : List (List ι)) (h : strips.flatten.Nodup) : ∀ (blocks : List (List K)) (out : ι → V),
    run (blocks.flatMap fun steps => tileWrites add term steps strips) out c =
      if c ∈ strips.flatten then blocks.flatten.foldl (fun v k => add v (term c k)) (out c)
      else out c
  | [], out => by simp [run]
  | b :: blocks, out => by
    rw [List.flatMap_cons, run, List.foldl_append]
    change run _ (run _ out) c = _
    rw [tile_in_blocks add term c strips h blocks, tile add term b out c strips h]
    split_ifs <;> simp [List.foldl_append]

/-! ## Cases for the covariance

The test `covariance_gives_the_proved_cases` reads the same lines and runs `covariance`, which
`PCA::fit` calls. A case is: the samples, the columns, the centered data row by row, and the
covariance row by row. Nine columns make the program sum eight at a time and one alone. -/

/-- The cells of the upper triangle, one strip for each row -/
def upper (d : ℕ) : List (List (ℕ × ℕ)) :=
  (List.range d).map fun i => (List.range' i (d - i)).map fun j => (i, j)

/-- What sample `k` adds to cell `c` -/
def cross (d : ℕ) (data : List ℤ) (c : ℕ × ℕ) (k : ℕ) : ℤ :=
  data.getD (k * d + c.1) 0 * data.getD (k * d + c.2) 0

def cases : List (ℕ × ℕ × List ℤ × List ℤ) :=
  [
  (2, 2, [1, 2, -1, -2], [2, 4, 4, 8]),
  (3, 2, [2, 0, -1, 3, -1, -3], [3, 0, 0, 9]),
  (5, 1, [2, 2, 0, -2, -2], [4]),
  (2, 9, [1, 2, 3, 4, 5, 6, 7, 8, 9, -1, -2, -3, -4, -5, -6, -7, -8, -9], [
    2, 4, 6, 8, 10, 12, 14, 16, 18,
    4, 8, 12, 16, 20, 24, 28, 32, 36,
    6, 12, 18, 24, 30, 36, 42, 48, 54,
    8, 16, 24, 32, 40, 48, 56, 64, 72,
    10, 20, 30, 40, 50, 60, 70, 80, 90,
    12, 24, 36, 48, 60, 72, 84, 96, 108,
    14, 28, 42, 56, 70, 84, 98, 112, 126,
    16, 32, 48, 64, 80, 96, 112, 128, 144,
    18, 36, 54, 72, 90, 108, 126, 144, 162])]

theorem cases_hold : ∀ c ∈ cases, ∀ i < c.2.1, ∀ j < c.2.1,
    run (tileWrites (· + ·) (cross c.2.1 c.2.2.1) (List.range c.1) (upper c.2.1)) (fun _ => 0)
      (min i j, max i j) = c.2.2.2.getD (i * c.2.1 + j) 0 * ((c.1 - 1 : ℕ) : ℤ) := by
  decide +kernel

end ProvableContracts.OwnPart
