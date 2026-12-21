namespace ProvableContractsCore.QuantBlockGeometry

/-- Q8_0 block geometry: 2 bytes f16 scale + 32 bytes int8 weights = 34 bytes per 32 elements. -/
def q8_0BlockBytes : Nat := 34
def q8_0BlockElems : Nat := 32

/-- Q4_K superblock geometry: 2+2 d/dmin + 12 scales + 128 quants = 144 bytes per 256 elements. -/
def q4kSuperblockBytes : Nat := 144
def q4kSuperblockElems : Nat := 256

/-- Q6_K superblock geometry: 128 ql + 64 qh + 16 scales + 2 d = 210 bytes per 256 elements. -/
def q6kSuperblockBytes : Nat := 210
def q6kSuperblockElems : Nat := 256

theorem q8_0_total_bytes_exact (k : Nat) :
    (k * q8_0BlockElems) / q8_0BlockElems * q8_0BlockBytes = k * q8_0BlockBytes := by
  simp [q8_0BlockElems]

theorem q4k_total_bytes_exact (k : Nat) :
    (k * q4kSuperblockElems) / q4kSuperblockElems * q4kSuperblockBytes = k * q4kSuperblockBytes := by
  simp [q4kSuperblockElems]

theorem q6k_total_bytes_exact (k : Nat) :
    (k * q6kSuperblockElems) / q6kSuperblockElems * q6kSuperblockBytes = k * q6kSuperblockBytes := by
  simp [q6kSuperblockElems]

/-- Exact SIMD lane-width tail partition conservation: `w * (n / w) + n % w = n`. -/
theorem simd_tail_partition_exact (n w : Nat) :
    w * (n / w) + n % w = n :=
  Nat.div_add_mod n w

end ProvableContractsCore.QuantBlockGeometry
