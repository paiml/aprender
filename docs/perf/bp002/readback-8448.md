# BP-32: Read-back of `pr-fast` package-parity change (`#8448`)

Ticket: `#8493` (tracking: `paiml/infra#6895`, `BUILD-PERF-002` lever B).
Subject: `#8448` (`ci(pr-fast): nextest names the same packages as every compile call`, merged `2026-12-10T18:15:42Z` at `696e1234e73430e478b6a99048d4ce6dd625b8e1`).

**Verdict: KEEP `#8448` — median `pr-fast` wall dropped from `47.4 min` to `36.025 min` (`36m 01.5s`), required check names are unchanged, and executed test count did not drop (`81,454` vs `81,395` baseline).**

## 1. Sample selection (first 10 post-`#8448` merged Rust-crate PRs)

Selection rule from `#8448` and `#8493`: first 10 merged PRs after `#8448` (`2026-12-10T18:15:42Z`) that touch Rust crates (`src/` / `.rs` / `Cargo.toml`) and whose green `pr-fast` run executed on a post-`#8448` base commit.

Excluded earlier merges:
- `#8478` (merged `2026-12-10T19:29:18Z`): its green `pr-fast` run `48612639440` (job `149388858493`, `43m 19s`) started at `18:08:34Z` (7m 08s before `#8448` merged) on base `bdfbcc61721b`, running the pre-`#8448` script (`nextest` had 45 `-p` flags, no `-E 'not package(aprender-compute)'`, and `--tests --no-run` compiled `126` crates).
- `#8503` (merged `2026-12-11T01:19:36Z`, run `48622058027`, job `149505125654`, `12m 21s`): touched only `contracts/contracts.nt` (no Rust crate files).

| # | PR | Head SHA | Merged at (UTC) | Touched crate(s) | Plan mode | `pr-fast` run ID | `pr-fast` job ID | Duration | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `#8507` | `6d598f08f0cae12fac6306322f66fdf18b539469` | `2026-12-11T02:53:34Z` | `aprender-bio` (`.rs`, `.abnf`) | `ALL` | `48696706575` | `149685881679` | `36m 37s` | `36.62` |
| 2 | `#8508` | `62c8490b04f733f45b424a30603e85814562c6e8` | `2026-12-11T03:04:59Z` | `aprender-serve` (`.rs`) | `SOME` (46 pkg) | `48698305439` | `149691122008` | `36m 23s` | `36.38` |
| 3 | `#8509` | `185d53c8c86b9a43039f9c626dfd27b894acc912` | `2026-12-11T03:29:28Z` | `aprender-bio` (`.rs`) | `SOME` (6 pkg) | `48702533569` | `149705684561` | `12m 49s` | `12.82` |
| 4 | `#8510` | `37291293c2bf32f3626aef59de3f11a0b01fed50` | `2026-12-11T03:30:04Z` | `aprender-bio` (`.rs`, `.yaml`) | `ALL` | `48701734369` | `149702748956` | `35m 40s` | `35.67` |
| 5 | `#8505` | `e0ce073c115548c5efbac2019e37b5970ce3715a` | `2026-12-11T03:46:47Z` | `aprender-bio` (`.rs`, `.yaml`) | `ALL` | `48690980593` | `149718278933` | `21m 15s` | `21.25` |
| 6 | `#8504` | `e7953b60e0fd2dacbb44193d4e767bcd0e72a646` | `2026-12-11T03:47:44Z` | `aprender-bio` (`.rs`) | `SOME` (6 pkg) | `48689252142` | `149718287406` | `17m 25s` | `17.42` |
| 7 | `#8506` | `44ae6e8e54b962bd82dea41be82d826b33365b95` | `2026-12-11T03:48:33Z` | `aprender-serve` (`.rs`) | `SOME` (46 pkg) | `48689293110` | `149718308320` | `42m 48s` | `42.80` |
| 8 | `#8513` | `cc00a6994df90b9acb79f714f6e3af1ce5508a9c` | `2026-12-11T05:18:24Z` | `aprender-train-lora` (`.rs`) | `SOME` (6 pkg) | `48714604903` | `149755356958` | `13m 21s` | `13.35` |
| 9 | `#8511` | `d2ecfcbea35cbec04358343bc9c6db8becd8c094` | `2026-12-11T05:26:25Z` | `aprender-core` (`.rs`) | `ALL` | `48713400907` | `149760110708` | `40m 43s` | `40.72` |
| 10 | `#8512` | `8d6a09090a9f2b791b71d681f2e5bcfba60f7831` | `2026-12-11T06:00:55Z` | `aprender-serve` (`.rs`) | `SOME` (46 pkg) | `48717191413` | `149774586573` | `41m 37s` | `41.62` |

All 10 runs finished `success` on `pr-fast` and carry `#8448` (`696e1234`) in their `BASE_SHA` ancestry (`c3f0ae53ad8c`, `d2377e2d5b21`, or `a7b56449336f`). Sorted durations (s): `769, 801, 1045, 1275, 2140, 2183, 2197, 2443, 2497, 2568`.

- **Baseline median** (`#8448`, 2026-12-10 window, last 30 merged PR heads): **47.4 min** (p90 `59.2 min`).
- **After median** (10 PRs above, mean of #5 `#8510` `2140s` and #6 `#8508` `2183s`): **36.025 min** (`36m 01.5s`, `-11.38 min` / `-24.0%`).
- **46-package `SOME` subset** (where lever B's `-E 'not package(aprender-compute)'` directly executes: `#8508` `36m 23s`, `#8512` `41m 37s`, `#8506` `42m 48s`): median **41m 37s** (`41.62 min`), also below `47.4 min` (the next 46-package `SOME` PR `#8535`, run `48746414430` / job `149851041379`, finished in `31m 09s` / `31.15 min`).

## 2. Detailed log sample (`#8508`, run `48698305439` / job `149691122008`)

Compared against `#8448`'s baseline sample (PR `#8392`, run `48496575166`, job `148980222695`, `48m 13s` total):

| `== cargo` call | Profile | Baseline `48496575166` (`Compiling` / wall) | `#8508` `48698305439` (`Compiling` / wall) | Delta `Compiling` |
|---|---|---|---|---|
| `clippy --lib --bins` (46 pkg) | `dev` | `192` (`3m 19s`) | `192` (`2m 01s`) | `0` |
| `nextest --lib --bins` | `test` | `684` across 45 pkg (`26m 00s`) | `731` across 46 pkg, `-E 'not package(aprender-compute)'` (`18m 34s`) | `+47` |
| `test -p aprender-compute --lib` (1 pkg) | `test` | `154` (`3m 08s`) | `134` (`1m 58s`) | `-20` |
| `check --all-targets` (46 pkg) | `dev` | `24` (`3m 05s`) | `2` (`2m 26s`) | `-22` |
| `test --tests --no-run` (46 pkg) | `test` | `126` (`7m 58s`) | `58` (`7m 35s`) | `-68` (`-54.0%`) |
| `test -p aprender-serve --test ...` (1 pkg, 195 bins) | `test` | `136` (`3m 20s`) | `142` (`2m 52s`) | `+6` |

Observations on `Compiling` passes per profile:
- Adding `aprender-compute` to `nextest`'s `-p` list raised `nextest`'s own compile count (`684 -> 731`), cut `check --all-targets` rebuilds (`24 -> 2`), and cut `test --tests --no-run` rebuilds from `126` (`98` overlapping `nextest`) to `58` (`58` overlapping `nextest`).
- `#8448`'s stricter criterion of one `Compiling` pass per profile is **not** fully reached: `--tests --no-run` still rebuilds `58` crates (dev-dependency feature unification over `--tests` vs `--lib --bins`, plus integration harnesses), and the two single-package test calls (`aprender-compute` `134`, `aprender-serve` `142`) recompile under 1-package feature unification rather than the 46-package set.

## 3. Executed test count reconciliation (`#8508` vs `81,395` baseline)

| Call | Baseline `48496575166` | `#8508` `48698305439` | Delta |
|---|---|---|---|
| `nextest --lib --bins` | `81,395` passed (`175` skipped) | `81,454` passed (`175` skipped) | `+59` |
| `cargo test -p aprender-compute --lib` | `3,536` passed (`5` ignored) | `3,536` passed (`5` ignored) | `0` |
| `cargo test -p aprender-serve --test ...` (195 binaries) | `5,302` passed (`68` ignored) | `5,302` passed (`68` ignored) | `0` |
| **Total executed (passed)** | **`90,233`** | **`90,292`** | **`+59`** |

Why `81,454` differs by `+59` from `81,395` (zero dropped):
1. `+53` tests landed on `main` between `#8392`'s base (`846ea8ca1dc3`, `2026-12-10T07:33Z`) and `#8508`'s base (`c3f0ae53ad8c`, `2026-12-11T01:19Z`): the last pre-`#8448` 46-package `SOME` run (`#8478`, run `48612639440`) already executed `81,448` nextest tests (`+53` over `81,395`).
2. `+6` `#[test]` functions were added by `#8508`'s own diff (`crates/aprender-serve/src/gguf/qwen4exp_load_tests.rs` / `qwen4_split_reader.rs`): `81,448 + 6 = 81,454`.

## 4. Revert trigger evaluation (`#8448`)

- Median not lower (`<= 47.4 min`?): **No** — `36.025 min < 47.4 min` (and 46-pkg `SOME` median `41.62 min < 47.4 min`).
- Any required check name changed? **No** — `main` branch protection still requires `ci / gate` and `workspace-test`; `pr-fast` job name unchanged.
- Executed test count dropped? **No** — `81,454` nextest / `90,292` total vs `81,395` / `90,233` baseline (`+59`, all accounted for).

Keep `#8448` (`docs/perf/bp002/readback-8448.md` closes `#8493`).
