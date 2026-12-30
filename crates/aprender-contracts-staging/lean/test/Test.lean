import ProvableContracts

/-! `lake test`: the root's import cone elaborates, and it holds theorems. The counts are measured here, on every
build, from the environment the import gives. -/

open Lean Elab Command in
run_cmd do
  let env ← getEnv
  let mods := env.header.moduleNames
  let ours := mods.filter (`ProvableContracts).isPrefixOf
  let mut theorems := 0
  for (m, data) in mods.zip env.header.moduleData do
    if (`ProvableContracts).isPrefixOf m then
      theorems := theorems + (data.constants.filter fun c => (c matches .thmInfo _) && !c.name.isInternalDetail).size
  if theorems == 0 then
    throwError "no theorem in the import cone of ProvableContracts"
  logInfo m!"{theorems} theorems elaborated in {ours.size} modules of ProvableContracts"
