/-!
# CRC32 eight bytes at a time equals CRC32 one byte at a time

Models `apr_format::crc32` (`build_tables`, `Crc32::update`, `crc32`) and the read loop of
`streaming_crc32_file` in `apr-format/src/v2/streaming_writer.rs`. The old code folded one byte at a
time through one table. A `u32` is a `BitVec 32` and a `u8` is a `BitVec 8`, so every equality is
bit for bit. No hypothesis is made on the data: any bytes, any length, any split into reads.

One bit step of the CRC is linear over xor. So the state after eight bytes is the xor of what each
byte contributes alone, and table `k` holds the contribution of a byte with `k` bytes after it.
-/

namespace ProvableContracts.Refinement.Crc32Slicing

/-- The inner loop body of `build_tables`: `crc & 1 != 0`, then shift and xor, else shift. -/
def bit (c : BitVec 32) : BitVec 32 :=
  if c &&& 1#32 ≠ 0#32 then (c >>> 1) ^^^ 0xEDB88320#32 else c >>> 1

/-- The inner loop: `n` bit steps. -/
def bits : Nat → BitVec 32 → BitVec 32
  | 0, c => c
  | n + 1, c => bits n (bit c)

/-- `(x & 0xFF) as usize`, which is always a valid index of a 256-entry table. -/
def low (x : BitVec 32) : Fin 256 :=
  ⟨(x &&& 0xFF#32).toNat, by
    rw [BitVec.toNat_and]; exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩

/-- `TABLES[0]`, and the one table of the old code: eight bit steps from each byte. -/
def table0 : Vector (BitVec 32) 256 := Vector.ofFn fun i => bits 8 (BitVec.ofNat 32 i.val)

/-- `TABLES[k]`: each entry is `(prev >> 8) ^ TABLES[0][prev & 0xFF]`, `prev` from `TABLES[k-1]`. -/
def table : Nat → Vector (BitVec 32) 256
  | 0 => table0
  | k + 1 => (table k).map fun (prev : BitVec 32) => (prev >>> 8) ^^^ table0[low prev]

/-- `TABLES[k][usize::from(b)]`. -/
def look (k : Nat) (b : BitVec 8) : BitVec 32 := (table k)[b.toFin]

/-- One byte of the old fold, and of the new code's tail loop. -/
def oldByte (crc : BitVec 32) (b : BitVec 8) : BitVec 32 :=
  (crc >>> 8) ^^^ table0[low (crc ^^^ b.setWidth 32)]

/-- One `[u8; 8]` of `as_chunks::<8>()`. -/
structure Block where
  (b0 b1 b2 b3 b4 b5 b6 b7 : BitVec 8)

/-- The bytes of a block, in order. -/
def Block.bytes (b : Block) : List (BitVec 8) := [b.b0, b.b1, b.b2, b.b3, b.b4, b.b5, b.b6, b.b7]

/-- `data.as_chunks::<8>()`: the whole blocks from the front, and the fewer than 8 bytes left. -/
def asChunks : List (BitVec 8) → List Block × List (BitVec 8)
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest =>
    let r := asChunks rest
    (⟨b0, b1, b2, b3, b4, b5, b6, b7⟩ :: r.1, r.2)
  | tail => ([], tail)

/-- `u32::from_le_bytes`: the first byte is the lowest. -/
def fromLe (b0 b1 b2 b3 : BitVec 8) : BitVec 32 := b3 ++ b2 ++ b1 ++ b0

/-- Byte `i` of `u32::to_le_bytes`. -/
def leByte (x : BitVec 32) (i : Nat) : BitVec 8 := x.extractLsb' (8 * i) 8

/-- The block loop body of `Crc32::update`. -/
def newBlock (crc : BitVec 32) (b : Block) : BitVec 32 :=
  let x := crc ^^^ fromLe b.b0 b.b1 b.b2 b.b3
  look 7 (leByte x 0) ^^^ look 6 (leByte x 1) ^^^ look 5 (leByte x 2) ^^^ look 4 (leByte x 3)
    ^^^ look 3 b.b4 ^^^ look 2 b.b5 ^^^ look 1 b.b6 ^^^ look 0 b.b7

/-- `Crc32::update`: the blocks, then the tail. -/
def newUpdate (crc : BitVec 32) (data : List (BitVec 8)) : BitVec 32 :=
  let c := asChunks data
  c.2.foldl oldByte (c.1.foldl newBlock crc)

/-- The old loop over a slice. -/
def oldUpdate (crc : BitVec 32) (data : List (BitVec 8)) : BitVec 32 := data.foldl oldByte crc

/-- The old `crc32`. -/
def oldCrc32 (data : List (BitVec 8)) : BitVec 32 := ~~~(oldUpdate 0xFFFFFFFF#32 data)

/-- The new `crc32`. -/
def newCrc32 (data : List (BitVec 8)) : BitVec 32 := ~~~(newUpdate 0xFFFFFFFF#32 data)

/-- The read loop of `streaming_crc32_file` over what each `read` returned; an empty read ends it. -/
def readLoop (update : BitVec 32 → List (BitVec 8) → BitVec 32) (crc : BitVec 32) :
    List (List (BitVec 8)) → BitVec 32
  | [] => crc
  | [] :: _ => crc
  | (b :: bs) :: rest => readLoop update (update crc (b :: bs)) rest

/-- The old `streaming_crc32_file`. -/
def oldStream (reads : List (List (BitVec 8))) : BitVec 32 :=
  ~~~(readLoop oldUpdate 0xFFFFFFFF#32 reads)

/-- The new `streaming_crc32_file`. -/
def newStream (reads : List (List (BitVec 8))) : BitVec 32 :=
  ~~~(readLoop newUpdate 0xFFFFFFFF#32 reads)

theorem and_one_ne (c : BitVec 32) : (c &&& 1#32 ≠ 0#32) ↔ c.getLsbD 0 = true := by
  rw [BitVec.and_one_eq_setWidth_ofBool_getLsbD]
  cases c.getLsbD 0 <;> decide

-- Status: proved
/-- One bit step is linear over xor. -/
theorem bit_xor (a b : BitVec 32) : bit (a ^^^ b) = bit a ^^^ bit b := by
  simp only [bit, and_one_ne, BitVec.getLsbD_xor, BitVec.ushiftRight_xor_distrib]
  generalize a >>> 1 = x
  generalize b >>> 1 = y
  cases a.getLsbD 0 <;> cases b.getLsbD 0 <;> simp
  · ac_rfl
  · ac_rfl
  · rw [show x ^^^ 0xEDB88320#32 ^^^ (y ^^^ 0xEDB88320#32)
        = x ^^^ y ^^^ (0xEDB88320#32 ^^^ 0xEDB88320#32) by ac_rfl]
    simp

theorem bits_xor (n : Nat) (a b : BitVec 32) : bits n (a ^^^ b) = bits n a ^^^ bits n b := by
  induction n generalizing a b with
  | zero => rfl
  | succ n ih => rw [bits, bit_xor, ih]; rfl

/-- While the low bits are zero, the bit steps only shift. -/
theorem bits_zero_low (n : Nat) (c : BitVec 32) (h : ∀ i, i < n → c.getLsbD i = false) :
    bits n c = c >>> n := by
  induction n generalizing c with
  | zero => simp [bits]
  | succ n ih =>
    have h0 : bit c = c >>> 1 := by
      rw [bit, if_neg (by rw [and_one_ne, h 0 (by omega)]; decide)]
    rw [bits, h0, ih _ (fun i hi => by
      rw [BitVec.getLsbD_ushiftRight]; exact h _ (by omega)), ← BitVec.shiftRight_add,
      Nat.add_comm]

theorem low_ff (i : Nat) : (0xFF#32).getLsbD i = decide (i < 8) := by
  by_cases h : i < 32
  · revert i; decide
  · rw [BitVec.getLsbD_of_ge _ _ (by omega)]; simp; omega

theorem table0_low (x : BitVec 32) : table0[low x] = bits 8 (x &&& 0xFF#32) := by
  simp [table0, low]

/-- The table step is eight bit steps. -/
theorem table_step (c : BitVec 32) : (c >>> 8) ^^^ table0[low c] = bits 8 c := by
  have hs : c = (c &&& ~~~0xFF#32) ^^^ (c &&& 0xFF#32) := by
    ext i hi
    simp only [BitVec.getElem_xor, BitVec.getElem_and, BitVec.getElem_not]
    cases c[i] <;> cases (0xFF#32)[i] <;> rfl
  have hh : bits 8 (c &&& ~~~0xFF#32) = c >>> 8 := by
    rw [bits_zero_low]
    · apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_and, BitVec.getLsbD_not, low_ff]
      by_cases h : 8 + i < 32
      · simp [h]
      · rw [BitVec.getLsbD_of_ge c _ (by omega)]; rfl
    · intro i hi
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_not, low_ff]
      simp [hi]
  rw [table0_low]
  conv => rhs; rw [hs, bits_xor, hh]

/-- `k` times eight bit steps. -/
def bytes : Nat → BitVec 32 → BitVec 32
  | 0, c => c
  | k + 1, c => bits 8 (bytes k c)

theorem bytes_xor (k : Nat) (a b : BitVec 32) : bytes k (a ^^^ b) = bytes k a ^^^ bytes k b := by
  induction k with
  | zero => rfl
  | succ k ih => rw [bytes, ih, bits_xor]; rfl

theorem bytes_succ' (k : Nat) (c : BitVec 32) : bytes (k + 1) c = bytes k (bits 8 c) := by
  induction k with
  | zero => rfl
  | succ k ih => rw [bytes, ih]; rfl

-- Status: proved
/-- `TABLES[k][b]` is the state after byte `b` and then `k` zero bytes. -/
theorem look_eq (k : Nat) (b : BitVec 8) : look k b = bytes (k + 1) (b.setWidth 32) := by
  induction k with
  | zero => simp [look, table, table0, bytes]
  | succ k ih =>
    rw [bytes, ← ih, ← table_step]
    simp [look, table]

-- Status: proved
/-- One byte of the old fold is xor, then eight bit steps. -/
theorem oldByte_eq (crc : BitVec 32) (b : BitVec 8) :
    oldByte crc b = bits 8 (crc ^^^ b.setWidth 32) := by
  rw [← table_step, oldByte, BitVec.ushiftRight_xor_distrib]
  have : b.setWidth 32 >>> 8 = 0#32 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp
  rw [this, BitVec.xor_zero]

/-- A byte `8 (k + 1)` bits up moves to `8 k` bits up in eight bit steps. -/
theorem bits_shift (b : BitVec 8) (k : Nat) (hk : k < 3) :
    bits 8 (b.setWidth 32 <<< (8 * (k + 1))) = b.setWidth 32 <<< (8 * k) := by
  rw [bits_zero_low]
  · apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth]
    by_cases h : 8 + i < 32
    · by_cases h2 : i < 8 * k
      · simp [h2, show 8 + i < 8 * (k + 1) by omega]
      · simp [h2, show ¬ 8 + i < 8 * (k + 1) by omega, h, hi,
          show 8 + i - 8 * (k + 1) = i - 8 * k by omega, show i - 8 * k < 32 by omega]
    · rw [BitVec.getLsbD_of_ge b (i - 8 * k) (by omega)]; simp [h]
  · intro i hi
    simp [show i < 8 * (k + 1) by omega]

/-- A word is the xor of its little-endian bytes in place. -/
theorem word_split (x : BitVec 32) :
    x = (leByte x 0).setWidth 32 ^^^ (leByte x 1).setWidth 32 <<< 8
      ^^^ (leByte x 2).setWidth 32 <<< 16 ^^^ (leByte x 3).setWidth 32 <<< 24 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [leByte, BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth,
    BitVec.getLsbD_extractLsb']
  have : i < 8 ∨ (8 ≤ i ∧ i < 16) ∨ (16 ≤ i ∧ i < 24) ∨ (24 ≤ i ∧ i < 32) := by omega
  rcases this with h | h | h | h
  · simp [h, hi, show i < 16 by omega, show i < 24 by omega]
  · simp [hi, show ¬ i < 8 by omega, show i < 16 by omega, show i < 24 by omega,
      show i - 8 < 32 by omega, show i - 8 < 8 by omega, show 8 + (i - 8) = i by omega]
  · simp [hi, show ¬ i < 8 by omega, show ¬ i < 16 by omega, show i < 24 by omega,
      show ¬ i - 8 < 8 by omega,
      show i - 16 < 32 by omega, show i - 16 < 8 by omega, show 16 + (i - 16) = i by omega]
  · simp [hi, show ¬ i < 8 by omega, show ¬ i < 16 by omega, show ¬ i < 24 by omega,
      show ¬ i - 8 < 8 by omega, show ¬ i - 16 < 8 by omega,
      show i - 24 < 32 by omega, show i - 24 < 8 by omega, show 24 + (i - 24) = i by omega]

theorem leByte_fromLe (b0 b1 b2 b3 : BitVec 8) :
    leByte (fromLe b0 b1 b2 b3) 0 = b0 ∧ leByte (fromLe b0 b1 b2 b3) 1 = b1
      ∧ leByte (fromLe b0 b1 b2 b3) 2 = b2 ∧ leByte (fromLe b0 b1 b2 b3) 3 = b3 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> apply BitVec.eq_of_getLsbD_eq <;> intro i hi <;>
    simp only [leByte, fromLe, BitVec.getLsbD_extractLsb', BitVec.getLsbD_append, hi]
  · simp [hi]
  · simp [show ¬ 8 + i < 8 by omega, show 8 + i - 8 = i by omega, hi]
  · simp [show ¬ 16 + i < 8 by omega, show ¬ 16 + i - 8 < 8 by omega,
      show 16 + i - 8 - 8 = i by omega, hi]
  · simp [show ¬ 24 + i < 8 by omega, show ¬ 24 + i - 8 < 8 by omega,
      show ¬ 24 + i - 8 - 8 < 8 by omega, show 24 + i - 8 - 8 - 8 = i by omega, hi]

/-- Eight byte steps on a word: the xor of the four high tables at its bytes. -/
theorem bytes_word (x : BitVec 32) :
    bytes 8 x = look 7 (leByte x 0) ^^^ look 6 (leByte x 1) ^^^ look 5 (leByte x 2)
      ^^^ look 4 (leByte x 3) := by
  have s1 := fun b => bits_shift b 0 (by decide)
  have s2 := fun b => bits_shift b 1 (by decide)
  have s3 := fun b => bits_shift b 2 (by decide)
  simp only [Nat.zero_add, Nat.reduceAdd, Nat.reduceMul, Nat.mul_zero, Nat.mul_one,
    BitVec.shiftLeft_zero] at s1 s2 s3
  have h1 : ∀ b : BitVec 8, bytes 8 (b.setWidth 32 <<< 8) = bytes 7 (b.setWidth 32) := fun b => by
    rw [bytes_succ' 7, s1]
  have h2 : ∀ b : BitVec 8, bytes 8 (b.setWidth 32 <<< 16) = bytes 6 (b.setWidth 32) := fun b => by
    rw [bytes_succ' 7, s2, bytes_succ' 6, s1]
  have h3 : ∀ b : BitVec 8, bytes 8 (b.setWidth 32 <<< 24) = bytes 5 (b.setWidth 32) := fun b => by
    rw [bytes_succ' 7, s3, bytes_succ' 6, s2, bytes_succ' 5, s1]
  conv => lhs; rw [word_split x]
  rw [bytes_xor, bytes_xor, bytes_xor, h1, h2, h3, look_eq, look_eq, look_eq, look_eq]

-- Status: proved
/-- The eight-table formula is eight steps of the old byte loop. -/
theorem newBlock_eq_bytes (crc : BitVec 32) (b : Block) :
    newBlock crc b = b.bytes.foldl oldByte crc := by
  have hw : fromLe b.b0 b.b1 b.b2 b.b3 = b.b0.setWidth 32 ^^^ b.b1.setWidth 32 <<< 8
      ^^^ b.b2.setWidth 32 <<< 16 ^^^ b.b3.setWidth 32 <<< 24 := by
    have h := leByte_fromLe b.b0 b.b1 b.b2 b.b3
    have := word_split (fromLe b.b0 b.b1 b.b2 b.b3)
    rwa [h.1, h.2.1, h.2.2.1, h.2.2.2] at this
  have hb : bytes 8 (fromLe b.b0 b.b1 b.b2 b.b3)
      = look 7 b.b0 ^^^ look 6 b.b1 ^^^ look 5 b.b2 ^^^ look 4 b.b3 := by
    have h := leByte_fromLe b.b0 b.b1 b.b2 b.b3
    rw [bytes_word, h.1, h.2.1, h.2.2.1, h.2.2.2]
  simp only [newBlock]
  rw [← bytes_word, bytes_xor, hb]
  simp only [look_eq, Block.bytes, List.foldl, oldByte_eq, bits_xor, bytes]
  ac_rfl

/-- `as_chunks` drops, adds and moves no byte. -/
theorem asChunks_bytes (data : List (BitVec 8)) :
    ((asChunks data).1.map Block.bytes).flatten ++ (asChunks data).2 = data := by
  fun_induction asChunks data with
  | case1 b0 b1 b2 b3 b4 b5 b6 b7 rest r ih => simpa [Block.bytes] using ih
  | case2 => rfl

theorem blocks_eq (blocks : List Block) (crc : BitVec 32) :
    blocks.foldl newBlock crc = ((blocks.map Block.bytes).flatten).foldl oldByte crc := by
  induction blocks generalizing crc with
  | nil => rfl
  | cons b rest ih =>
    rw [List.foldl_cons, ih, newBlock_eq_bytes, List.map_cons, List.flatten_cons, List.foldl_append]

-- Status: proved
/-- `Crc32::update` is the old byte loop, from any state and for any bytes. -/
theorem newUpdate_eq_old (crc : BitVec 32) (data : List (BitVec 8)) :
    newUpdate crc data = oldUpdate crc data := by
  simp only [newUpdate, blocks_eq]
  rw [← List.foldl_append, asChunks_bytes]; rfl

-- Status: proved
/-- The new `crc32` is the old `crc32`. -/
theorem newCrc32_eq_old (data : List (BitVec 8)) : newCrc32 data = oldCrc32 data := by
  rw [newCrc32, newUpdate_eq_old, oldCrc32]

-- Status: proved
/-- The new `streaming_crc32_file` is the old one, whatever each read returned. -/
theorem newStream_eq_old (reads : List (List (BitVec 8))) : newStream reads = oldStream reads := by
  rw [newStream, oldStream, show newUpdate = oldUpdate from
    funext fun c => funext fun d => newUpdate_eq_old c d]

-- Status: proved
/-- Feeding the pieces one after another is feeding the whole, for any split, empty pieces too. -/
theorem newUpdate_pieces (crc : BitVec 32) (pieces : List (List (BitVec 8))) :
    pieces.foldl newUpdate crc = oldUpdate crc pieces.flatten := by
  induction pieces generalizing crc with
  | nil => rfl
  | cons p rest ih =>
    rw [List.foldl_cons, ih, newUpdate_eq_old, List.flatten_cons, oldUpdate, oldUpdate, oldUpdate,
      List.foldl_append]

/-- When only the end of the file reads empty, the loop is the fold over the reads. -/
theorem loop_over_reads_eq_foldl (update : BitVec 32 → List (BitVec 8) → BitVec 32) (crc : BitVec 32)
    (reads : List (List (BitVec 8))) (h : ∀ r ∈ reads, r ≠ []) :
    readLoop update crc reads = reads.foldl update crc := by
  induction reads generalizing crc with
  | nil => rfl
  | cons r rest ih =>
    match r, h r (by simp) with
    | b :: bs, _ => exact ih _ fun q hq => h q (by simp [hq])

-- Status: proved
/-- The file checksum is the old `crc32` of the file's bytes when no read before its end is empty. -/
theorem newStream_eq_crc32 (reads : List (List (BitVec 8))) (h : ∀ r ∈ reads, r ≠ []) :
    newStream reads = oldCrc32 reads.flatten := by
  rw [newStream, loop_over_reads_eq_foldl _ _ _ h, newUpdate_pieces, oldCrc32]

/-- The model gives the check values that the Rust tests assert: `"123456789"` (a block and a tail),
no bytes, and one byte. -/
example : newCrc32 [0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39] = 0xCBF43926#32
    ∧ newCrc32 [] = 0#32 ∧ newCrc32 [0x00] = 0xD202EF8D#32 ∧ newCrc32 [0xFF] = 0xFF000000#32 := by
  decide +kernel

#check @newBlock_eq_bytes
#check @newUpdate_eq_old
#check @newCrc32_eq_old
#check @newStream_eq_old
#check @newUpdate_pieces
#check @newStream_eq_crc32

end ProvableContracts.Refinement.Crc32Slicing
