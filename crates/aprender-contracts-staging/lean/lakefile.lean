import Lake
open Lake DSL

package provableContracts where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib ProvableContracts where
  srcDir := "."

/- A library, not an executable: a native link of it would compile every Mathlib module it imports to an object
file, and elaborating it checks the same thing. -/
@[default_target, test_driver]
lean_lib Test where
  srcDir := "test"

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "1d042d3e1e93904b24c4fe209c75d2adbb22ee24"
