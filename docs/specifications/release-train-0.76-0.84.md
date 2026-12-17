# Release train 0.76.1 to 0.84.0

Plan table for the next ten releases after v0.76.0, with the maps and bio releases.
Dates are not fixed here. Each release is cut when its exit gate is met.

## Gate rule (every release)

- Every release gate is main CI, downstream CI and clean-room-p1, green on the release commit.
- The gate set is closed: no CRUX certification is a gate.
- Speed work is not a release gate. A speed cell below its bar stays open on its issue, with a receipt that names the gap, committed under evidence/.
- Patch and minor releases use the same three gates (operator rulings R111 and R122).

The exit gate column of each row states exactly the three gates. Non-speed bars go in the bars column, which is not a gate. Speed bars are never exit gates; they go in the open-at-ship column with a receipt (R123).

## Plan

| Release | Theme | Issues | Exit gate | Bars (not gates) | Open at ship |
|---|---|---|---|---|---|
| 0.76.1 | main green, RustSec | #8014 #7949 #7976 #7939 | main CI, downstream CI, clean-room-p1 | audit reports 0 | none |
| 0.76.2 | PR throughput, test gate | #7843 #7827 #7983 #7933 | main CI, downstream CI, clean-room-p1 | workspace-test stays a required check (existing gate, no new GATE) | #7933 |
| 0.76.3 | heavy tier, runners | #7001 #7442 #7850 #7882 #7887 #7990 #8002 | main CI, downstream CI, clean-room-p1 | heavy tier as a GATE before merge: proposed GATE, pending operator ruling (C324 item 7) | #7990 #8002 |
| 0.76.4 | nightly, hygiene | #7995 #8000 #8010 #8011 #7496 #7559 #7912 #7789 | main CI, downstream CI, clean-room-p1 | build-streak promotion | #7789 #7912 #7496 #7559 |
| 0.77.0 | serve parity, first run | #7285 #7478 #7484 #7569 #7667 | main CI, downstream CI, clean-room-p1 | #7285 cosine at or above 0.99 | #7667 |
| 0.78.0 | ANY-MODEL Qwen CUDA receipts | #8025 #8026 #8027 #8028 | main CI, downstream CI, clean-room-p1 | a receipt per post-3.5 Qwen model, 0 refused, cosine at or above 0.99 | none |
| 0.79.0 | fine-tuning baseline | #8016 #8017 #8018 | main CI, downstream CI, clean-room-p1 | baseline receipt before any optimisation; G3 green | G1 G2 C3 as baseline |
| 0.79.1 | shipped (`a36e42231b`, 83/83 crates on crates.io) | — | — | — | — |
| 0.80.0 | MAIN-TRUST and WIRED-OR-GONE | #8989 | green main CI, clean-room PASS, check_reconcile.sh PASS, 83/83 cascade-publish.sh, crates.io read-back | budget 18 kept rows (cap <=30 rows/release) | — |
| 0.81.0 | AGENT-GATEWAY | #8991 | green main CI, clean-room PASS, check_reconcile.sh PASS, 83/83 cascade-publish.sh, crates.io read-back | cap <=30 rows/release | — |
| 0.82.0 | QUANT-AND-EVAL | #8990 | green main CI, clean-room PASS, check_reconcile.sh PASS, 83/83 cascade-publish.sh, crates.io read-back | cap <=30 rows/release | — |
| 0.83.0 | SPEED-CLOSE | #8992 | green main CI, clean-room PASS, check_reconcile.sh PASS, 83/83 cascade-publish.sh, crates.io read-back | cap <=30 rows/release | — |
| 0.84.0 | MODEL-LIFECYCLE | #8993 | green main CI, clean-room PASS, check_reconcile.sh PASS, 83/83 cascade-publish.sh, crates.io read-back | cap <=30 rows/release | — |

## Shipped Baseline

- `0.76.x`, `0.77.0`, `0.78.0`, `0.79.0`, `0.79.1` (`a36e42231b`, 83/83 crates on crates.io).

## Standing Release Gates

- Green main CI
- Clean-room PASS
- `check_reconcile.sh` PASS
- 83/83 `cascade-publish.sh`
- crates.io read-back
