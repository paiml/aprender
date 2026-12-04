---
name: contracts-gate-on-remote-no-git
description: how to run scripts/contracts_gate.sh when cargo only exists on the build host and the rsynced copy has no .git
metadata:
  type: project
---

pv/pv-sat built on the remote host need a newer glibc than the dev box: scp'd binaries do not run locally. The gate's `diff` step needs git, but the rsync excludes `.git`. Pattern: `pv extract contracts` remotely and scp contracts.nt back; commit; then in a throwaway remote copy do `git init; git add -A; git commit` and run `CONTRACTS_GATE_PV=<target>/debug/pv bash scripts/contracts_gate.sh`.

- Adding a contract moves `contracts/witness/811c78...json` (`census_id_set_sha256`); the `consistency` step demands it be committed. pv-sat writes it.
- The `shapes` step FAILs on the unmodified base too in that environment (violations 0, unarmed_violations 573); check by deleting the new contract in a copy before blaming a change.
- bin-*--pv-v1.yaml's command pin list tracks `evidence/binary/snapshot.jsonl` (release snapshot), not clap; `binary-pv-surface` is not armed. Do not edit the pin for a new verb without regenerating the snapshot.
- Planted-defect harness: one shell script on the remote, `d name 'sed-expr'` per defect, cp .orig back each time, record `test result:` line; survivors showed `rc=0`.
