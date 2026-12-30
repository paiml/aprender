/-!
# `f32s_to_le_bytes` gives the bytes of `flat_map(to_le_bytes)`

Models `apr_format::f32s_to_le_bytes` and `apr_format::f32s_to_f16_le_bytes`. Both allocate
`len * N` zero bytes, split them with `as_chunks_mut::<N>()`, and overwrite the slots in a `zip`
with the values. `N` is 4 and `le` is `f32::to_le_bytes` for the first; `N` is 2 and `le` is
`f32_to_f16` followed by `to_le_bytes` for the second. The old code was
`data.iter().flat_map(le).collect()`, or in `add_tensor_f32_owned` an `extend_from_slice` loop.

`le` is any function to `N` bytes, so NaN payloads and the sign of zero are covered.

Not covered: overflow of `len * N` and allocation failure, what `to_le_bytes` and `f32_to_f16`
compute (the change does not touch them), and the callers.
-/

namespace ProvableContracts.Refinement.F32Bytes

variable {α β : Type _}

/-- Old rule: one iterator over all bytes. -/
def flatMapBytes (le : α → List β) (data : List α) : List β := data.flatMap le

/-- Old rule of `add_tensor_f32_owned`: append the bytes of each value to the output so far. -/
def extendBytes (le : α → List β) (out : List β) : List α → List β
  | [] => out
  | v :: rest => extendBytes le (out ++ le v) rest

/-- The first `k` slots of `n` bytes in a buffer. -/
def slots (n : Nat) : Nat → List β → List (List β)
  | 0, _ => []
  | k + 1, buf => buf.take n :: slots n k (buf.drop n)

/-- `as_chunks_mut::<N>()`: `len / N` slots, and the bytes that do not fill one. -/
def asChunks (n : Nat) (buf : List β) : List (List β) × List β :=
  (slots n (buf.length / n) buf, buf.drop (buf.length / n * n))

/-- The `zip` loop: `*slot = le(value)`. A slot without a value keeps its content. -/
def fill (le : α → List β) : List (List β) → List α → List (List β)
  | _ :: ss, v :: vs => le v :: fill le ss vs
  | ss, [] => ss
  | [], _ => []

/-- New rule: the buffer after the loop. -/
def bulkBytes (zero : β) (n : Nat) (le : α → List β) (data : List α) : List β :=
  let chunks := asChunks n (List.replicate (data.length * n) zero)
  (fill le chunks.1 data).flatten ++ chunks.2

theorem slots_length (n k : Nat) (buf : List β) : (slots n k buf).length = k := by
  induction k generalizing buf with
  | zero => rfl
  | succ k ih => simp [slots, ih]

/-- With one slot for each value, every slot is overwritten and none is left over. -/
theorem fill_eq_map (le : α → List β) (ss : List (List β)) (data : List α)
    (h : ss.length = data.length) : fill le ss data = data.map le := by
  induction data generalizing ss with
  | nil => cases ss with
    | nil => rfl
    | cons s ss => simp at h
  | cons v vs ih => cases ss with
    | nil => simp at h
    | cons s ss => simp [fill, ih ss (by simpa using h)]

-- Status: proved
/-- The filled buffer is the concatenation of the bytes of each value, for every `N > 0`:
no zero byte of the allocation is left and no value is dropped. -/
theorem bulk_eq_flatMap (zero : β) (n : Nat) (hn : 0 < n) (le : α → List β) (data : List α) :
    bulkBytes zero n le data = flatMapBytes le data := by
  have hk : data.length * n / n = data.length := Nat.mul_div_cancel _ hn
  simp [bulkBytes, asChunks, flatMapBytes, List.flatMap, hk, fill_eq_map, slots_length]

theorem extend_eq_append (le : α → List β) (out : List β) (data : List α) :
    extendBytes le out data = out ++ data.flatMap le := by
  induction data generalizing out with
  | nil => simp [extendBytes]
  | cons v vs ih => simp [extendBytes, ih]

-- Status: proved
/-- The filled buffer is also what the old `extend_from_slice` loop gives from an empty `Vec`. -/
theorem bulk_eq_extend (zero : β) (n : Nat) (hn : 0 < n) (le : α → List β) (data : List α) :
    bulkBytes zero n le data = extendBytes le [] data := by
  rw [bulk_eq_flatMap zero n hn, extend_eq_append, flatMapBytes, List.nil_append]

-- Status: proved
/-- The buffer has `len * N` bytes: the loop does not change the allocated size, given that `le`
returns `N` bytes, as its Rust type `[u8; N]` says. -/
theorem bulk_length (zero : β) (n : Nat) (hn : 0 < n) (le : α → List β)
    (hle : ∀ v, (le v).length = n) (data : List α) :
    (bulkBytes zero n le data).length = data.length * n := by
  rw [bulk_eq_flatMap zero n hn, flatMapBytes]
  induction data with
  | nil => simp
  | cons v vs ih => simp [ih, hle, Nat.succ_mul, Nat.add_comm]

#check @bulk_eq_flatMap
#check @bulk_eq_extend
-- Status: proved
/-- REF-21: the filled buffer, `flat_map`, and the old loop. -/
theorem bulk_eq_both (zero : β) (n : Nat) (hn : 0 < n) (le : α → List β) (data : List α) :
    bulkBytes zero n le data = flatMapBytes le data ∧ bulkBytes zero n le data = extendBytes le [] data :=
  ⟨bulk_eq_flatMap zero n hn le data, bulk_eq_extend zero n hn le data⟩

#check @bulk_length

end ProvableContracts.Refinement.F32Bytes
