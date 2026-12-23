import Lake
open Lake DSL

package provableContracts where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib ProvableContracts where
  srcDir := "."

@[default_target, test_driver]
lean_exe test where
  root := `Test
  srcDir := "test"

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "58f6e1abecd1dd1ec62c854c5c1d0aa266502bcf"
