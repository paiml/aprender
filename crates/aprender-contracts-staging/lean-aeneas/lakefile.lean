import Lake
open Lake DSL

-- The second Lean tree: theorems about Rust that Aeneas translated. It has Aeneas' own Lean version (README.md).
package provableContractsAeneas where
  leanOptions := #[⟨`autoImplicit, false⟩]

@[default_target]
lean_lib ProvableContracts where
  srcDir := "."

require aeneas from git
  "https://github.com/AeneasVerif/aeneas" @ "6aaefc2be07fd1dc53a4074c383c29b33ff369fb" / "backends" / "lean"
