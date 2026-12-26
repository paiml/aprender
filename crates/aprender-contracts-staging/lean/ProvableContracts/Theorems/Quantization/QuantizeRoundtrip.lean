/-!
# Quantization Roundtrip: NF4 Codebook Bijectivity

Proves `QDR-INV-004` (`Theorems.Nf4CodebookBijectivity`) from
`contracts/trueno/quantize-dequant-roundtrip-v1.yaml`:
the 16-entry NF4 lookup table `NF4_LUT` in
`crates/aprender-compute/src/brick/quant_ops/nf4.rs` is strictly increasing,
injective (all entries distinct), and exact under the 15-threshold binary
search quantizer `quantize_nf4`:

  `∀ i : Fin 16, quantizeNf4 (nf4Lut i) = i`

Every IEEE-754 binary32 literal in `NF4_LUT` and every threshold in
`quantize_nf4` is an exact integer multiple of `2⁻²⁸` (`1 / 268435456`), so
scaling by `2²⁸` models the Rust `f32` comparisons without rounding error.
-/

namespace ProvableContracts.QuantizeRoundtrip

/-- Exact IEEE-754 `f32` values of `NF4_LUT` scaled by `2^28 = 268435456`,
    matching `crates/aprender-compute/src/brick/quant_ops/nf4.rs`. -/
def nf4Lut : Fin 16 → Int
  | ⟨0, _⟩  => -268435456  -- -1.0
  | ⟨1, _⟩  => -186882832  -- -0.6961928009986877
  | ⟨2, _⟩  => -140948224  -- -0.5250730514526367
  | ⟨3, _⟩  => -106009856  -- -0.39491748809814453
  | ⟨4, _⟩  =>  -76354152  -- -0.28444138169288635
  | ⟨5, _⟩  =>  -49599740  -- -0.18477343022823334
  | ⟨6, _⟩  =>  -24441058  -- -0.09105003625154495
  | ⟨7, _⟩  =>          0  --  0.0
  | ⟨8, _⟩  =>   21362174  --  0.07958029955625534
  | ⟨9, _⟩  =>   43199372  --  0.16093020141124725
  | ⟨10, _⟩ =>   66065268  --  0.24611230194568634
  | ⟨11, _⟩ =>   90708432  --  0.33791524171829224
  | ⟨12, _⟩ =>  118302144  --  0.44070982933044434
  | ⟨13, _⟩ =>  151026352  --  0.5626170039176941
  | ⟨14, _⟩ =>  194067248  --  0.7229568362236023
  | ⟨15, _⟩ =>  268435456  --  1.0
  | ⟨_ + 16, h⟩ => absurd h (by omega)

/-- Exact binary search tree for `quantize_nf4` scaled by `2^28`,
    matching the 15 `f32` thresholds in
    `crates/aprender-compute/src/brick/quant_ops/nf4.rs`. -/
def quantizeNf4 (x : Int) : Fin 16 :=
  if x > 10681087 then             --  0.039_790_15
    if x > 104505288 then          --  0.389_312_54
      if x > 172546800 then        --  0.642_786_9
        if x > 231251344 then      --  0.861_478_4
          ⟨15, by decide⟩
        else
          ⟨14, by decide⟩
      else if x > 134664240 then   --  0.501_663_4
        ⟨13, by decide⟩
      else
        ⟨12, by decide⟩
    else if x > 54632320 then      --  0.203_521_25
      if x > 78386848 then         --  0.292_013_77
        ⟨11, by decide⟩
      else
        ⟨10, by decide⟩
    else if x > 32280772 then      --  0.120_255_25
      ⟨9, by decide⟩
    else
      ⟨8, by decide⟩
  else if x > -91182000 then       -- -0.339_679_43
    if x > -37020400 then          -- -0.137_911_73
      if x > -12220529 then        -- -0.045_525_018
        ⟨7, by decide⟩
      else
        ⟨6, by decide⟩
    else if x > -62976948 then     -- -0.234_607_41
      ⟨5, by decide⟩
    else
      ⟨4, by decide⟩
  else if x > -163915536 then      -- -0.610_632_93
    if x > -123479040 then         -- -0.459_995_27
      ⟨3, by decide⟩
    else
      ⟨2, by decide⟩
  else if x > -227659136 then      -- -0.848_096_4
    ⟨1, by decide⟩
  else
    ⟨0, by decide⟩

-- Status: proved
/-- `QDR-INV-004` (`Theorems.Nf4CodebookBijectivity`):
    quantizing any NF4 codebook entry recovers its exact 4-bit index. -/
theorem nf4_codebook_bijectivity :
    ∀ i : Fin 16, quantizeNf4 (nf4Lut i) = i := by
  decide

-- Status: proved
/-- The 16 NF4 codebook entries are strictly monotonically increasing. -/
theorem nf4_lut_strictly_increasing :
    ∀ i j : Fin 16, i < j → nf4Lut i < nf4Lut j := by
  decide

-- Status: proved
/-- Distinct codebook indices map to distinct NF4 values. -/
theorem nf4_lut_distinct :
    ∀ i j : Fin 16, i ≠ j → nf4Lut i ≠ nf4Lut j := by
  decide

-- Status: proved
/-- NF4 codebook boundary anchors: `LUT[0] = -1`, `LUT[7] = 0`, `LUT[15] = 1`
    (scaled by `2^28`). -/
theorem nf4_lut_boundaries :
    nf4Lut ⟨0, by decide⟩ = -268435456 ∧
    nf4Lut ⟨7, by decide⟩ = 0 ∧
    nf4Lut ⟨15, by decide⟩ = 268435456 := by
  decide

end ProvableContracts.QuantizeRoundtrip
