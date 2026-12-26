/-!
# `cpu_vector_matmul`: `axpy` for the indexed loop, on the chunked and on the sequential path

Models `realizar::cpu_matvec::cpu_vector_matmul` and `cpu_vector_matmul_seq`
(`crates/aprender-serve/src/cpu_matvec.rs`). The change replaced the inner loop
`for (j, &b) in row.iter().enumerate() { c[j] += a * b }` by `axpy`, which zips the two slices.
`new_eq_old` compares the whole functions. `new_eq_sums` adds that both paths, chunks of 1024
outputs or all outputs at once, give the sum per output, so the switch at 2048 outputs is not seen.

`add` and `mul` are arbitrary: no algebraic law is assumed, so the equality covers `f32` as it is
rounded, infinities and NaN included (Rust does not fix the payload of a NaN, in either version).

NOT covered: the rayon scheduler (`collect` keeps the order of the chunks), the GPU path, and
`cpu_matmul_transposed_simd` and `optimized_lm_head_argmax_transposed`, whose dot product is the same
expression moved into `dot_ordered`.
-/

namespace ProvableContracts.Refinement.CpuVectorMatmul

variable {α : Type _}

/-- `&l[a..a + n]`. -/
def slice (l : List α) (a n : Nat) : List α := (l.drop a).take n

/-- `y[j] += a * x[j]` for every `j` (`axpy_loop`; `zip` stops at the shorter slice). -/
def axpy (add mul : α → α → α) (y : List α) (a : α) (x : List α) : List α :=
  List.zipWith (fun o v => add o (mul a v)) y x

/-- The old inner loop: `c[j] += a * b` for each `(j, b)` of `row.iter().enumerate()`. -/
def indexed (add mul : α → α → α) (c : List α) (a : α) (row : List α) : List α :=
  row.zipIdx.foldl (fun c p => c.modify p.2 fun o => add o (mul a p.1)) c

/-- `cpu_vector_matmul_seq` with the inner loop `step`. -/
def seqPath (step : List α → α → List α → List α) (zero : α) (a b : List α) (n : Nat) : List α :=
  a.zipIdx.foldl (fun c p => step c p.1 (slice b (p.2 * n) n)) (List.replicate n zero)

/-- The chunked path with the inner loop `step`: chunk `i` holds the outputs from `i * size` to
`min (i * size + size) n`, and the chunks are flattened in order. -/
def chunkPath (step : List α → α → List α → List α) (zero : α) (size : Nat) (a b : List α)
    (n : Nat) : List α :=
  ((List.range ((n + size - 1) / size)).map fun i =>
    let start := i * size
    let len := min (start + size) n - start
    a.zipIdx.foldl (fun c p => step c p.1 (slice b (p.2 * n + start) len))
      (List.replicate len zero)).flatten

/-- `cpu_vector_matmul` before the change. -/
def oldMatmul (add mul : α → α → α) (zero : α) (a b : List α) (n : Nat) : List α :=
  if n < 2048 then seqPath (indexed add mul) zero a b n
  else chunkPath (indexed add mul) zero 1024 a b n

/-- `cpu_vector_matmul` after the change. -/
def newMatmul (add mul : α → α → α) (zero : α) (a b : List α) (n : Nat) : List α :=
  if n < 2048 then seqPath (axpy add mul) zero a b n
  else chunkPath (axpy add mul) zero 1024 a b n

/-- One sum per output: `c[j]` starts at `zero` and adds `a[p] * b[p * n + j]` in ascending `p`. -/
def sums (add mul : α → α → α) (zero dflt : α) (a b : List α) (n : Nat) : List α :=
  (List.range n).map fun j =>
    (List.range a.length).foldl
      (fun s p => add s (mul (a.getD p dflt) (b.getD (p * n + j) dflt))) zero

-- Status: proved
/-- A slice inside the bounds holds the values that indexing reads. -/
theorem slice_eq_map (dflt : α) (l : List α) (a n : Nat) (h : a + n ≤ l.length) :
    slice l a n = (List.range n).map fun k => l.getD (a + k) dflt := by
  apply List.ext_getElem
  · simp only [slice, List.length_take, List.length_drop, List.length_map, List.length_range]
    omega
  · intro i h₁ h₂
    have hi : i < n := by simpa using h₂
    have hb : a + i < l.length := by omega
    simp [slice, hb]

-- Status: proved
/-- `iter().enumerate()` visits the indices in order and reads the value at each. -/
theorem zipIdx_eq_map (dflt : α) (l : List α) :
    l.zipIdx = (List.range l.length).map fun i => (l.getD i dflt, i) := by
  apply List.ext_getElem
  · simp
  · intro i h₁ h₂
    have hi : i < l.length := by simpa using h₁
    simp [hi]

-- Status: proved
/-- `modify` at the end of a prefix changes the element that follows the prefix. -/
theorem modify_after (f : α → α) (done : List α) (o : α) (c : List α) :
    (done ++ o :: c).modify done.length f = done ++ f o :: c := by
  induction done with
  | nil => rfl
  | cons d rest ih => simp [ih]

-- Status: proved
/-- Every chunk starts inside the outputs, so `end - start` does not wrap around. -/
theorem chunk_start_lt (size n i : Nat) (h : i < (n + size - 1) / size) : i * size < n := by
  have h₁ := Nat.mul_le_mul_right size (Nat.succ_le_of_lt h)
  have h₂ := Nat.div_mul_le_self (n + size - 1) size
  have h₃ : 0 < size := by
    cases size with
    | zero => simp at h
    | succ s => omega
  rw [Nat.succ_mul] at h₁
  omega

-- Status: proved
/-- The indexed loop updates each output once, as the zipped one does, when the lengths agree. -/
theorem indexed_eq_axpy (add mul : α → α → α) (c : List α) (a : α) (row : List α)
    (h : row.length = c.length) : indexed add mul c a row = axpy add mul c a row := by
  have key : ∀ (row c done : List α), row.length = c.length →
      (row.zipIdx done.length).foldl (fun c p => c.modify p.2 fun o => add o (mul a p.1))
        (done ++ c) = done ++ axpy add mul c a row := by
    intro row
    induction row with
    | nil =>
      intro c done h
      have : c = [] := List.eq_nil_of_length_eq_zero h.symm
      simp [this, axpy]
    | cons v rest ih =>
      intro c done h
      cases c with
      | nil => simp at h
      | cons o c =>
        have h' : rest.length = c.length := by simpa using h
        have := ih c (done ++ [add o (mul a v)]) h'
        simp only [List.length_append, List.length_singleton, List.append_assoc,
          List.singleton_append] at this
        rw [List.zipIdx_cons, List.foldl_cons]
        rw [modify_after, this]
        simp [axpy]
  exact key row c [] h

-- Status: proved
/-- `n` weight rows of `y.length` values, row `i` read from `off i`, added one after the other,
leave in output `j` the sum over `i` alone. -/
theorem axpy_rows (add mul : α → α → α) (dflt : α) (x : Nat → α) (off : Nat → Nat)
    (y w : List α) (n : Nat) (hw : ∀ i, i < n → off i + y.length ≤ w.length) :
    (List.range n).foldl (fun out i => axpy add mul out (x i) (slice w (off i) y.length)) y =
      (List.range y.length).map fun j =>
        (List.range n).foldl (fun s i => add s (mul (x i) (w.getD (off i + j) dflt)))
          (y.getD j dflt) := by
  induction n with
  | zero =>
    have h := slice_eq_map dflt y 0 y.length (by omega)
    simpa [slice] using h
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, ih fun i hi => hw i (by omega)]
    simp only [List.foldl_cons, List.foldl_nil, List.foldl_append]
    rw [slice_eq_map dflt w _ _ (hw n (by omega)), axpy, List.zipWith_map, List.zipWith_self]

-- Status: proved
/-- The indexed loop and `axpy` agree over all rows, for outputs `start .. start + len`. -/
theorem rows_indexed_eq_axpy (add mul : α → α → α) (b : List α) (n start len m : Nat)
    (x : Nat → α) (c : List α) (hc : c.length = len) (hb : m * n ≤ b.length)
    (hs : start + len ≤ n) :
    (List.range m).foldl
        (fun c i => indexed add mul c (x i) (slice b (i * n + start) len)) c =
      (List.range m).foldl
        (fun c i => axpy add mul c (x i) (slice b (i * n + start) len)) c := by
  have len_axpy : ∀ k, k ≤ m → ((List.range k).foldl
      (fun c i => axpy add mul c (x i) (slice b (i * n + start) len)) c).length = len ∧
      ∀ i, i < k → (slice b (i * n + start) len).length = len := by
    intro k
    induction k with
    | zero => intro _; exact ⟨hc, by omega⟩
    | succ k ih =>
      intro hk
      obtain ⟨h₁, h₂⟩ := ih (by omega)
      have hrow : (slice b (k * n + start) len).length = len := by
        have := Nat.mul_le_mul_right n hk
        rw [Nat.succ_mul] at this
        simp only [slice, List.length_take, List.length_drop]; omega
      refine ⟨?_, ?_⟩
      · rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, axpy,
          List.length_zipWith, h₁, hrow, Nat.min_self]
      · intro i hi
        by_cases h : i < k
        · exact h₂ i h
        · have : i = k := by omega
          exact this ▸ hrow
  have key : ∀ k, k ≤ m →
      (List.range k).foldl (fun c i => indexed add mul c (x i) (slice b (i * n + start) len)) c =
      (List.range k).foldl (fun c i => axpy add mul c (x i) (slice b (i * n + start) len)) c := by
    intro k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
      intro hk
      simp only [List.range_succ, List.foldl_append, ih (by omega), List.foldl_cons,
        List.foldl_nil]
      apply indexed_eq_axpy
      rw [(len_axpy k (by omega)).1, (len_axpy (k + 1) hk).2 k (by omega)]
  exact key m (Nat.le_refl m)

-- Status: proved
/-- The change: the new function is the old one. `hb` is the length of a `[k, n]` matrix. -/
theorem new_eq_old (add mul : α → α → α) (zero : α) (a b : List α) (n : Nat)
    (hb : a.length * n ≤ b.length) :
    newMatmul add mul zero a b n = oldMatmul add mul zero a b n := by
  have seq : seqPath (axpy add mul) zero a b n = seqPath (indexed add mul) zero a b n := by
    simp only [seqPath, zipIdx_eq_map zero a, List.foldl_map]
    exact (rows_indexed_eq_axpy add mul b n 0 n a.length _ _ (by simp) hb (by omega)).symm
  have chunk : ∀ size, chunkPath (axpy add mul) zero size a b n =
      chunkPath (indexed add mul) zero size a b n := by
    intro size
    simp only [chunkPath, zipIdx_eq_map zero a, List.foldl_map]
    congr 1
    apply List.map_congr_left
    intro i hi
    have hlt := chunk_start_lt size n i (by simpa using hi)
    exact (rows_indexed_eq_axpy add mul b n (i * size) _ a.length _ _ (by simp) hb
      (by omega)).symm
  simp only [newMatmul, oldMatmul, seq, chunk]

-- Status: proved
/-- Chunks of `size` outputs, flattened, are the outputs `0 .. n` in order. -/
theorem flatten_chunks {β : Type _} (F : Nat → β) (size n : Nat) (hsize : 0 < size) :
    ((List.range ((n + size - 1) / size)).map fun i =>
      (List.range (min (i * size + size) n - i * size)).map fun j => F (i * size + j)).flatten =
      (List.range n).map F := by
  have key : ∀ m, ((List.range m).map fun i =>
      (List.range (min (i * size + size) n - i * size)).map fun j => F (i * size + j)).flatten =
      (List.range (min (m * size) n)).map F := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.flatten_append, ih, Nat.succ_mul]
      by_cases h : m * size ≤ n
      · have : min (m * size + size) n = m * size + (min (m * size + size) n - m * size) := by
          omega
        rw [this, List.range_add, Nat.min_eq_left h]
        simp [Function.comp_def]
      · have h₁ : min (m * size + size) n - m * size = 0 := by omega
        have h₂ : min (m * size + size) n = min (m * size) n := by omega
        rw [h₂] at h₁ ⊢
        simp [h₁, h₂]
  have hcover : n ≤ (n + size - 1) / size * size := by
    have h₁ := Nat.div_add_mod (n + size - 1) size
    have h₂ := Nat.mod_lt (n + size - 1) hsize
    rw [Nat.mul_comm] at h₁
    omega
  rw [key, Nat.min_eq_right hcover]

-- Status: proved
/-- Both paths give the sum per output, so the chunked path equals the sequential one. -/
theorem new_eq_sums (add mul : α → α → α) (zero dflt : α) (a b : List α) (n : Nat)
    (hb : a.length * n ≤ b.length) :
    newMatmul add mul zero a b n = sums add mul zero dflt a b n := by
  have hrow : ∀ i, i < a.length → i * n + n ≤ b.length := by
    intro i hi
    have := Nat.mul_le_mul_right n (Nat.succ_le_of_lt hi)
    rw [Nat.succ_mul] at this
    omega
  have hzero : ∀ len j, j ∈ List.range len → (List.replicate len zero).getD j dflt = zero := by
    intro len j hj
    have : j < len := by simpa using hj
    simp [this]
  have part : ∀ start len, start + len ≤ n →
      a.zipIdx.foldl (fun c p => axpy add mul c p.1 (slice b (p.2 * n + start) len))
        (List.replicate len zero) =
      (List.range len).map fun j => (List.range a.length).foldl
        (fun s p => add s (mul (a.getD p dflt) (b.getD (p * n + (start + j)) dflt))) zero := by
    intro start len hs
    have h := axpy_rows add mul dflt (fun i => a.getD i dflt) (fun i => i * n + start)
      (List.replicate len zero) b a.length (by
        intro i hi
        have := hrow i hi
        simp only [List.length_replicate]; omega)
    rw [zipIdx_eq_map dflt a, List.foldl_map]
    simp only [List.length_replicate] at h
    rw [h]
    apply List.map_congr_left
    intro j hj
    rw [hzero len j hj]
    simp only [Nat.add_assoc]
  have chunks : ∀ size, 0 < size →
      chunkPath (axpy add mul) zero size a b n = sums add mul zero dflt a b n := by
    intro size hsize
    rw [sums, ← flatten_chunks _ size n hsize, chunkPath]
    congr 1
    apply List.map_congr_left
    intro i hi
    have hlt := chunk_start_lt size n i (by simpa using hi)
    exact part (i * size) _ (by omega)
  rw [newMatmul]
  split
  · have h := part 0 n (by omega)
    simpa [seqPath, sums] using h
  · exact chunks 1024 (by decide)

#check @new_eq_old
-- Status: proved
/-- REF-11: the new product is the old one, and both are the ordered sum per output. -/
theorem new_old_and_sums (add mul : α → α → α) (zero dflt : α) (a b : List α) (n : Nat)
    (hb : a.length * n ≤ b.length) :
    newMatmul add mul zero a b n = oldMatmul add mul zero a b n ∧
    newMatmul add mul zero a b n = sums add mul zero dflt a b n :=
  ⟨new_eq_old add mul zero a b n hb, new_eq_sums add mul zero dflt a b n hb⟩

#check @new_eq_sums

end ProvableContracts.Refinement.CpuVectorMatmul
