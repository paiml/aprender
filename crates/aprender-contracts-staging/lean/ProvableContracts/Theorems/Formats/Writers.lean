import ProvableContracts.Theorems.Formats.SuperBlockWriter
import ProvableContracts.Theorems.Formats.HalfWriter

/-!
# Model files hold what the command said

Contract: `model-file-writers-v1`. The writers behind `apr quantize`, `apr convert`,
`apr export` and `apr rosetta convert`:

* the stored bytes are as many as the declared type and the shape need;
* a request that a file cannot hold is refused, and what is not refused is met;
* what the source says about the model is carried over or refused;
* the same format again is a copy only when nothing was asked to change.

What the numbers read back as stands in `BlockWriters.lean`, `SuperBlockWriter.lean` and
`HalfWriter.lean`. Rust: `crates/aprender-core/src/format/converter/{mod, f16_convert,
infer_q4k_config, inferred_q4k_config, export_include, gguf_export_config}.rs`,
`format/rosetta/sharded.rs`, `crates/apr-format/src/v2/writer.rs`, `crates/aprender-quant/src`.
-/

namespace ProvableContracts.Formats

/-! ## Lengths -/

abbrev Byte := Fin 256

/-- `n.div_ceil(b)`: blocks of `b`, a last short one counts. -/
def blocks (n b : ℕ) : ℕ := n / b + if n % b = 0 then 0 else 1

/-- The types that the writers declare. -/
inductive DType | f32 | f16 | i8 | u8 | aprQ8 | aprQ4 | q4k | q6k
  deriving DecidableEq, Repr

/-- The bytes that a reader needs for `n` numbers of a type, from `decode_tensor_bytes` in
`dequant_ext.rs` and `dequantize_q4_k`, `dequantize_q6_k` in `gguf/dequant.rs`. -/
def need : DType → ℕ → ℕ
  | .f32, n => 4 * n
  | .f16, n => 2 * n
  | .i8, n => n
  | .u8, n => blocks n 2
  | .aprQ8, n => 4 + n
  | .aprQ4, n => 18 * blocks n 32
  | .q4k, n => 144 * blocks n 256
  | .q6k, n => 210 * blocks n 256

variable {α : Type*}

/-- `data.iter().flat_map(|v| enc(v))`, `k` bytes for each number. -/
def writeEach (k : ℕ) (enc : α → Fin k → Byte) (data : List α) : List Byte :=
  data.flatMap fun v => List.ofFn (enc v)

/-- `add_q8_tensor`: the scale, then one byte for each number; nothing at all for no numbers. -/
def writeQ8 (scale : List α → Fin 4 → Byte) (enc : List α → α → Byte) (data : List α) : List Byte :=
  if data.isEmpty then [] else List.ofFn (scale data) ++ data.map (enc data)

/-- The loop over blocks of `add_q4_tensor` (32 numbers, 18 bytes) and `quantize_q4_k` (256, 144):
a last short block is written whole. -/
def writeBlocks (b k : ℕ) (enc : List α → Fin k → Byte) (data : List α) : List Byte :=
  (List.range (blocks data.length b)).flatMap fun i => List.ofFn (enc ((data.drop (i * b)).take b))

/-- `quantize_q4_k_matrix`: every row on its own, filled up to whole blocks; a row that the data
does not fill is written as zeros. -/
def writeRows (zero : α) (enc : List α → Fin 144 → Byte) (rows cols : ℕ) (data : List α) :
    List Byte :=
  (List.range rows).flatMap fun r =>
    let row := if (r + 1) * cols ≤ data.length then (data.drop (r * cols)).take cols else []
    writeBlocks 256 144 enc (row ++ List.replicate (blocks cols 256 * 256 - row.length) zero)

theorem each_length (k : ℕ) (enc : α → Fin k → Byte) (data : List α) :
    (writeEach k enc data).length = k * data.length := by
  unfold writeEach
  induction data with
  | nil => simp
  | cons v l ih => rw [List.flatMap_cons, List.length_append, ih, List.length_ofFn]; simp; ring

theorem flatMap_range_length (n k : ℕ) (f : ℕ → List Byte) (h : ∀ i < n, (f i).length = k) :
    ((List.range n).flatMap f).length = k * n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, List.length_append,
      ih fun i hi => h i (Nat.lt_succ_of_lt hi)]
    simp [h n (Nat.lt_succ_self n)]; ring

theorem block_bytes_length (b k : ℕ) (enc : List α → Fin k → Byte) (data : List α) :
    (writeBlocks b k enc data).length = k * blocks data.length b :=
  flatMap_range_length _ _ _ fun _ _ => List.length_ofFn

/-- How each type is written; the encoders stay open, only their width is fixed. -/
structure Encoders (α : Type*) where
  f32 : α → Fin 4 → Byte
  f16 : α → Fin 2 → Byte
  q8Scale : List α → Fin 4 → Byte
  q8 : List α → α → Byte
  q4 : List α → Fin 18 → Byte
  q4k : List α → Fin 144 → Byte

/-- The bytes stored under a declared type. Left out are the two bare whole-number types, which no
writer declares any more, and `q6k`, which is only copied from a GGUF file. -/
def stored (e : Encoders α) (data : List α) : DType → Option (List Byte)
  | .f32 => some (writeEach 4 e.f32 data)
  | .f16 => some (writeEach 2 e.f16 data)
  | .aprQ8 => some (writeQ8 e.q8Scale e.q8 data)
  | .aprQ4 => some (writeBlocks 32 18 e.q4 data)
  | .q4k => some (writeBlocks 256 144 e.q4k data)
  | _ => none

/-- **The bytes fit the declared type**: for every type and every number of numbers but none, also
with a last short block. -/
theorem stored_length (e : Encoders α) {data : List α} (hd : data ≠ []) {t : DType}
    {bytes : List Byte} (h : stored e data t = some bytes) : bytes.length = need t data.length := by
  cases t <;> simp only [stored, Option.some.injEq, reduceCtorEq] at h <;> subst h
  · exact each_length 4 e.f32 data
  · exact each_length 2 e.f16 data
  · unfold writeQ8
    rw [if_neg (by simpa using hd), List.length_append, List.length_ofFn, List.length_map]; rfl
  · exact block_bytes_length 32 18 e.q4 data
  · exact block_bytes_length 256 144 e.q4k data

/-- 1300 numbers: 41 blocks of 32 and 6 of 256, the last ones short. -/
example : need .aprQ4 1300 = 738 ∧ need .q4k 1300 = 864 ∧ need .aprQ8 1300 = 1304 := by decide

theorem blocks_mul (n b : ℕ) (hb : 0 < b) : blocks (n * b) b = n := by
  unfold blocks; rw [Nat.mul_div_cancel _ hb, if_pos (Nat.mul_mod_left n b)]; rfl

theorem le_blocks_mul (n b : ℕ) (hb : 0 < b) : n ≤ blocks n b * b := by
  have h1 := Nat.div_add_mod n b
  have h2 := Nat.mod_lt n hb
  unfold blocks; split <;> nlinarith

/-- A matrix stored as `Q4_K` has whole blocks in every row. -/
theorem matrix_length (zero : α) (enc : List α → Fin 144 → Byte) (rows cols : ℕ)
    (data : List α) :
    (writeRows zero enc rows cols data).length = 144 * blocks cols 256 * rows := by
  unfold writeRows
  apply flatMap_range_length
  intro r _
  have h1 : (if (r + 1) * cols ≤ data.length then (data.drop (r * cols)).take cols else []).length
      ≤ blocks cols 256 * 256 := by
    split
    · exact (List.length_take_le _ _).trans (le_blocks_mul cols 256 (by norm_num))
    · simp
  simp only [block_bytes_length, List.length_append, List.length_replicate]
  rw [Nat.add_sub_cancel' h1, blocks_mul _ _ (by norm_num)]

/-- For rows of whole blocks, the only ones that the GGUF export stores as `Q4_K`
(`encode_gguf_data`), that is what the type and the shape need. -/
theorem matrix_length_whole (zero : α) (enc : List α → Fin 144 → Byte) (rows k : ℕ)
    (data : List α) :
    (writeRows zero enc rows (k * 256) data).length = need .q4k (rows * (k * 256)) := by
  rw [matrix_length, blocks_mul _ _ (by norm_num)]
  change _ = 144 * blocks (rows * (k * 256)) 256
  rw [← mul_assoc, blocks_mul _ _ (by norm_num)]; ring

/-- The number that `writeRows` puts at place `s` (blocks unpacked): row `s / width`, and zero where
the row is filled up. -/
def slot (zero : α) (cols : ℕ) (data : ℕ → α) (s : ℕ) : α :=
  if s % (blocks cols 256 * 256) < cols
  then data (s / (blocks cols 256 * 256) * cols + s % (blocks cols 256 * 256)) else zero

/-- A reader that goes by rows finds number `(r, c)` where the writer put it. -/
theorem slot_by_rows (zero : α) {cols : ℕ} (data : ℕ → α) (r : ℕ) {c : ℕ} (hc : c < cols) :
    slot zero cols data (r * (blocks cols 256 * 256) + c) = data (r * cols + c) := by
  have h := lt_of_lt_of_le hc (le_blocks_mul cols 256 (by norm_num))
  have hp : 0 < blocks cols 256 * 256 := by omega
  unfold slot
  rw [Nat.mul_comm r, Nat.mul_add_mod, Nat.mod_eq_of_lt h, Nat.mul_add_div hp,
    Nat.div_eq_of_lt h, add_zero, if_pos hc]

/-- **What `get_tensor_as_f32` does with a `Q4_K` matrix.** It takes the numbers one after the
other, as if no row were filled up. That gives back the matrix, for every content, exactly when a
row is a whole number of blocks. -/
theorem flat_reader_right_iff [Nontrivial α] (zero : α) {rows cols : ℕ} (hr : 2 ≤ rows)
    (hc : 0 < cols) : (∀ data : ℕ → α, ∀ r < rows, ∀ c < cols,
      slot zero cols data (r * cols + c) = data (r * cols + c)) ↔ 256 ∣ cols := by
  constructor
  · intro h
    by_contra hd
    obtain ⟨a, ha⟩ := exists_ne zero
    have hlt : cols < blocks cols 256 * 256 := lt_of_le_of_ne (le_blocks_mul _ _ (by norm_num))
      fun he => hd ⟨blocks cols 256, by omega⟩
    have := h (fun _ => a) 1 (by omega) 0 hc
    unfold slot at this
    rw [one_mul, add_zero, Nat.mod_eq_of_lt hlt, if_neg (lt_irrefl _)] at this
    exact ha this.symm
  · rintro ⟨k, rfl⟩ data r _ c hlt
    have := slot_by_rows zero data r hlt
    rw [mul_comm 256 k] at this ⊢
    rwa [blocks_mul _ _ (by norm_num)] at this

/-- With numbers: in a matrix of 4 rows of 300, number `(1, 0)` is read from the filling of row 0
and number `(2, 0)` from row 1. There are more bytes than the reader asks for, so nothing
complains. -/
theorem flat_reader_300 (data : ℕ → ℝ) :
    slot 0 300 data 300 = 0 ∧ slot 0 300 data 600 = data 388 ∧
      need .q4k (4 * 300) = 720 ∧ 144 * blocks 300 256 * 4 = 1152 := by
  refine ⟨by norm_num [slot, blocks], by norm_num [slot, blocks], by decide, by decide⟩

/-! ## The header of a `Q4_K` block -/

/-- One byte of the header: the number at place `i` and the two high bits of that at `i + 4`. -/
def lowByte (a b : Fin 64) : ℕ := (a.val &&& 0x3F) ||| ((b.val &&& 0x30) <<< 2)

/-- Another: the four low bits of the scale and of the offset at `i + 4`. -/
def highByte (s o : Fin 64) : ℕ := (s.val &&& 0x0F) ||| ((o.val &&& 0x0F) <<< 4)

/-- `write_kquant_header` and `unpack_q4k_scales`: scales and offsets of six bits come out of the
twelve bytes as they went in (`a` stands at `i`, `s` and `o` at `i + 4`). -/
theorem six_bits_unpack :
    (∀ a b, lowByte a b < 256 ∧ lowByte a b &&& 0x3F = a.val) ∧ (∀ s o, highByte s o < 256) ∧
    ∀ a s o, (highByte s o &&& 0x0F) ||| ((lowByte a s >>> 6) <<< 4) = s.val ∧
      (highByte s o >>> 4) ||| ((lowByte a o >>> 6) <<< 4) = o.val := by
  decide +kernel

/-! ## Refused, or written as asked -/

inductive Quant | fp16 | int8 | int4 | q4k
  deriving DecidableEq, Repr
/-- The ending of the output name, for `apr convert` and `apr quantize`. -/
inductive Ending | apr | safetensors | gguf | other
  deriving DecidableEq, Repr
/-- The format of the bytes in a file. -/
inductive Format | apr | safetensors | mlx | gguf
  deriving DecidableEq, Repr

/-- `check_output_can_hold`. -/
def convertRefuses (e : Ending) (q : Option Quant) (compress : Bool) : Bool :=
  compress || e == .gguf || match q with
    | some .int8 | some .int4 => e != .apr
    | some .q4k => e == .safetensors
    | _ => false

/-- The format that `apr_convert` writes: APR for `q4k` and for a name `.apr`, else SafeTensors. -/
def convertFormat (e : Ending) (q : Option Quant) : Format :=
  if q = some .q4k ∨ e = .apr then .apr else .safetensors

/-- The type a tensor gets there. `big` is false for the tensors that the code keeps whole (norms,
biases, small ones): `add_tensor_with_quantization`, `write_q4k_apr`, `quantize_for_safetensors`. -/
def convertType (f : Format) (q : Option Quant) (big : Bool) : DType :=
  match f, q, big with
  | _, none, _ => .f32
  | .apr, some .fp16, _ => .f16
  | _, some .fp16, true => .f16
  | .apr, some .int8, true => .aprQ8
  | .apr, some .int4, true => .aprQ4
  | .apr, some .q4k, true => .q4k
  | _, some .int8, true => .i8
  | _, some .q4k, true => .i8
  | _, some .int4, true => .u8
  | _, _, false => .f32

/-- The type that a request stands for; its reader has all it needs, a scale above all. -/
def asked : Option Quant → DType
  | none => .f32
  | some .fp16 => .f16
  | some .int8 => .aprQ8
  | some .int4 => .aprQ4
  | some .q4k => .q4k

/-- **`apr convert` and `apr quantize`: refused, or done.** What is not refused is written in the
format that the name says, uncompressed because no compression was asked, and every tensor that can
be quantized has the type that was asked for. -/
theorem convert_refuses_or_does (e : Ending) (q : Option Quant) (compress : Bool)
    (h : convertRefuses e q compress = false) :
    compress = false ∧ convertType (convertFormat e q) q true = asked q ∧
      (e = .apr → convertFormat e q = .apr) ∧
      (e = .safetensors → convertFormat e q = .safetensors) ∧ e ≠ .gguf := by
  rcases q with _ | q <;> cases e <;> (try cases q) <;> cases compress <;> revert h <;> decide

/-- The types of a GGUF source that `try_gguf_q4k_passthrough` takes (12, 13, 14). -/
inductive KType | q4k | q5k | q6k

/-- What `apr_convert` makes of such a tensor when `q4k` is asked: `map_gguf_dtype` lets the bytes
through under their own type and refuses `Q5_K`. -/
def passThrough : KType → Option DType
  | .q4k => some .q4k
  | .q5k => none
  | .q6k => some .q6k

/-- **The request that is neither refused nor met**: `q4k` for tensors that are `Q6_K` already. They
stay `Q6_K`, and the report says q4k. For the other two types the rule holds. -/
theorem pass_through_met_iff (k : KType) :
    (∀ t, passThrough k = some t → t = asked (some .q4k)) ↔ k ≠ .q6k := by
  cases k <;> simp [passThrough, asked]

/-- Without the check, as it was before #6532: `q4k` put APR bytes into a `.safetensors` file,
`int8` SafeTensors bytes into a `.gguf` file, and `int8` into SafeTensors lost its scales. -/
theorem convert_old_wrong : convertFormat .safetensors (some .q4k) = .apr ∧
    convertFormat .gguf (some .int8) = .safetensors ∧
    convertType (convertFormat .safetensors (some .int8)) (some .int8) true = .i8 := by decide

/-- The whole numbers that the old SafeTensors writer stored, and nothing beside them
(`symmetric_quantize_i8`: `(v * (127 / max)).round()`). -/
noncomputable def bareI8 (data : List ℝ) : List ℤ :=
  data.map fun v => level (v * (if maxAbs data = 0 then 1 else 127 / maxAbs data)) (-128) 127

/-- That file cannot be read back by anyone: two different tensors give the same bytes. -/
theorem bareI8_forgets_scale : bareI8 [1, -1] = bareI8 [2, -2] ∧ ([1, -1] : List ℝ) ≠ [2, -2] := by
  have h1 : maxAbs [1, -1] = 1 := by unfold maxAbs; norm_num
  have h2 : maxAbs [2, -2] = 2 := by unfold maxAbs; norm_num
  refine ⟨?_, by norm_num⟩
  unfold bareI8
  rw [h1, h2]
  simp only [List.map_cons, List.map_nil]
  rw [show (1 : ℝ) * (if (1 : ℝ) = 0 then 1 else 127 / 1) = 127 by norm_num; rfl,
    show (-1 : ℝ) * (if (1 : ℝ) = 0 then 1 else 127 / 1) = -127 by norm_num; rfl,
    show (2 : ℝ) * (if (2 : ℝ) = 0 then 1 else 127 / 2) = 127 by norm_num; rfl,
    show (-2 : ℝ) * (if (2 : ℝ) = 0 then 1 else 127 / 2) = -127 by norm_num]

/-- `ExportFormat::check_quantization` of the repaired `apr export`. -/
def exportRefuses (f : Format) (q : Option Quant) : Bool :=
  match f, q with
  | .gguf, some .int8 | .gguf, some .fp16 => true
  | .safetensors, some _ | .mlx, some _ => true
  | .apr, _ => true
  | _, _ => false

/-- The type a tensor gets in an export: `encode_gguf_data`, where `fits` says that the tensor is a
matrix, no table and no output layer, with rows of whole blocks; numbers as they are elsewhere. -/
def exportType (f : Format) (q : Option Quant) (fits : Bool) : DType :=
  if f = .gguf ∧ (q = some .q4k ∨ q = some .int4) ∧ fits = true then .q4k else .f32

/-- **`apr export`: refused, or done.** An accepted request for fewer bits is a GGUF file whose
fitting tensors are `Q4_K`, and only `q4k` and `int4` are accepted. -/
theorem export_refuses_or_does (f : Format) (q : Option Quant) (h : exportRefuses f q = false) :
    (q = none ∧ ∀ fits, exportType f q fits = .f32) ∨
      (f = .gguf ∧ (q = some .q4k ∨ q = some .int4) ∧ exportType f q true = .q4k) := by
  rcases q with _ | q <;> cases f <;> (try cases q) <;> revert h <;> decide

/-- Before the check, `int8` and `fp16` were accepted for GGUF, and every request for SafeTensors:
the file held f32 numbers. -/
theorem export_old_wrong : exportType .gguf (some .int8) true = .f32 ∧
    exportType .gguf (some .fp16) true = .f32 ∧
    ∀ q fits, exportType .safetensors q fits = .f32 := by
  refine ⟨by decide, by decide, fun q fits => by simp [exportType]⟩

/-! ## The same format again (`apr rosetta convert`) -/

inductive Outcome | copy | refused | written (t : DType)
  deriving DecidableEq, Repr

/-- `convert_internal` for equal formats, with `apr_convert` behind it. -/
def sameFormat (f : Format) (q : Option Quant) : Outcome :=
  match q with
  | none => .copy
  | some q =>
    if f = .gguf then .refused
    else
      let e := if f = .apr then Ending.apr else .safetensors
      if convertRefuses e (some q) false then .refused
      else .written (convertType (convertFormat e (some q)) (some q) true)

/-- **A copy is a copy only when nothing was asked to change**; else the request is refused or the
tensors have the type that was asked for. -/
theorem copy_only_if_nothing_asked (f : Format) (q : Option Quant) :
    (sameFormat f q = .copy ↔ q = none) ∧
      ∀ t, sameFormat f q = .written t → t = asked q := by
  rcases q with _ | q <;> cases f <;> (try cases q) <;>
    refine ⟨by decide, fun t h => ?_⟩ <;> simp [sameFormat, convertRefuses] at h <;>
    exact h ▸ rfl

/-- The old branch copied whatever was asked. -/
theorem copy_old_wrong : ¬ ∀ q : Option Quant, (Outcome.copy = .copy ↔ q = none) :=
  fun h => absurd ((h (some .int8)).1 rfl) (by decide)

end ProvableContracts.Formats
