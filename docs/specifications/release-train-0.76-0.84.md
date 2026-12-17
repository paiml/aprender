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
| 0.76.1 | main green, RustSec (shipped) | #8014 #7949 #7976 #7939 | main CI, downstream CI, clean-room-p1 | audit reports 0 | none |
| 0.76.2 | PR throughput, test gate (shipped) | #7843 #7827 #7983 #7933 | main CI, downstream CI, clean-room-p1 | workspace-test stays a required check (existing gate, no new GATE) | #7933 |
| 0.76.3 | heavy tier, runners (shipped) | #7001 #7442 #7850 #7882 #7887 #7990 #8002 | main CI, downstream CI, clean-room-p1 | heavy tier as a GATE before merge: proposed GATE, pending operator ruling (C324 item 7) | #7990 #8002 |
| 0.76.4 | nightly, hygiene (shipped) | #7995 #8000 #8010 #8011 #7496 #7559 #7912 #7789 | main CI, downstream CI, clean-room-p1 | build-streak promotion | #7789 #7912 #7496 #7559 |
| 0.77.0 | serve parity, first run (shipped) | #7285 #7478 #7484 #7569 #7667 | main CI, downstream CI, clean-room-p1 | #7285 cosine at or above 0.99 | #7667 |
| 0.78.0 | ANY-MODEL Qwen CUDA receipts (shipped) | #8025 #8026 #8027 #8028 | main CI, downstream CI, clean-room-p1 | a receipt per post-3.5 Qwen model, 0 refused, cosine at or above 0.99 | none |
| 0.79.0 | fine-tuning baseline (shipped) | #8016 #8017 #8018 | main CI, downstream CI, clean-room-p1 | baseline receipt before any optimisation; G3 green | G1 G2 C3 as baseline |
| 0.79.1 | shipped (`a36e42231b`, 83/83 crates on crates.io) | — | main CI, downstream CI, clean-room-p1 | — | — |
| 0.80.0 | speed optimisation 1 / MAIN-TRUST and WIRED-OR-GONE | #8989 #8019 #8020 #8021 | main CI, downstream CI, clean-room-p1 | budget 18 kept rows (cap <=30 rows/release) | G1 at 0.75x to 0.99x, open on its issue with receipt; G2 and C3 bars with receipt under evidence/ |
| 0.81.0 | speed parity / AGENT-GATEWAY | #8991 #8022 #8023 | main CI, downstream CI, clean-room-p1 | cap <=30 rows/release | G1 speed bar at or above 1.0x in every cell; if not reached, ships red with interleaved receipt (R123) |
| 0.82.0 | presentar, probar accessibility / QUANT-AND-EVAL | #8990 #7888 #7889 #7556 #7558 | main CI, downstream CI, clean-room-p1 | cap <=30 rows/release | #7558 |
| 0.83.0 | maps runtime, lenses / SPEED-CLOSE | #8992 #7513 #7514 #7515 | main CI, downstream CI, clean-room-p1 | cap <=30 rows/release | #7515 |
| 0.84.0 | maps realtime, bio seed / MODEL-LIFECYCLE | #8993 #7516 #7917 #7988 | main CI, downstream CI, clean-room-p1 | cap <=30 rows/release | #7917 rows, #7516, #7988 |

Epic #6532 stays open until the 0.81.0 receipt lands.

## Shipped Baseline

- `0.76.x`, `0.77.0`, `0.78.0`, `0.79.0`, `0.79.1` (`a36e42231b`, 83/83 crates on crates.io).

## Standing Release Gates

- Green main CI
- Clean-room PASS
- `check_reconcile.sh` PASS
- 83/83 `cascade-publish.sh`
- crates.io read-back
