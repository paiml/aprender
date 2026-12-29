# GitHub Triage and Milestone Releases (`paiml/aprender`)

This process takes `paiml/aprender` from an unsorted backlog to one where every open issue and PR is classified, has a next step, and sits in a named release milestone. Run it top to bottom in one pass.

## Hard Rules

1. **A milestone title is the release or lane name plus a two-word phrase:** `vX.Y.Z — <Two Words>` (e.g., `v0.83.1 — Arm Rescue`). Exactly two words that say what it delivers. Never a bare version, a list of contents, or a bucket such as `misc` or `backlog`.
2. **Every milestone has a description:** its scope, the epics or lanes it includes, and what must be true to cut it.
3. **Patch cuts are small:** about 5 to 20 open items and one theme each. The next minor version is for work that spans several cuts, and for deferred P3s.
4. **No open milestone is overdue.** `due_on` is in the future, or empty for a lane milestone. GitHub stores the date as midnight UTC, so "today" is already overdue: use tomorrow or later. Move an overdue date forward at once, or close the milestone.
5. **Every open issue and every open PR is in an open milestone,** from the moment it is filed until it closes. If it fits no patch cut, use a later or lane milestone, or fold or close it under Section 3.
6. **Triage comes before new work.** Read the open issues, PRs, and branches first. Search for the symptom and the cause before filing anything.
7. **Snapshot first, write second.** No GitHub change happens before Section 2 finishes cleanly.
8. **Nothing closes because it "looks done".** Closing needs the evidence in Section 3.
9. **Only what GitHub reads back counts.** Without push access, GitHub drops label and milestone changes silently.

## 1. Repo Profile (`paiml/aprender`)

| Setting | Value |
|---|---|
| Repository | `paiml/aprender` |
| Open-issue cap | `100` (a target, never a reason to close without evidence) |
| Open-PR cap | `30` |
| Current cut | Next patch version, titled `vX.Y.Z — <Two Words>` |
| Queued cuts | One patch version per theme, in SemVer order |
| Later | Next minor version(s), titled `vX.Y.0 — <Two Words>` |
| Lane labels (8) | `lane:release`, `lane:build`, `lane:serve`, `lane:train`, `lane:contracts`, `lane:present`, `lane:sim`, `lane:other` |
| Area labels (10) | `area:inference`, `area:quant`, `area:train`, `area:cuda`, `area:contracts`, `area:lean`, `area:wasm`, `area:ci`, `area:cli`, `area:docs` |
| Summary goes on | `#8989` |
| Arm auto-merge | Maintainer / merge gate only, after review approval on the latest commit and green CI. While `main` is red, only PRs that repair `main` are armed. |
| Close PRs | Never during triage; list candidates for the maintainer. |
| Ledger | `docs/audits/triage-ledger-YYYY-MM-DD.tsv` (landed with the next code PR) |
| Filing command | `gh issue create --milestone '<title>'` and `gh pr create --milestone '<title>'` |

## 2. Snapshot (Read Only)

Capture a complete read-only snapshot (`issues.json`, `prs.json`, `merged.json`, `milestones.json`, `branches.txt`, `labels.txt`) via `gh api graphql --paginate` and `gh pr list` before making any edits. Stop if any command fails or if `issues.totalCount` does not match the deduplicated array length.

## 3. Give Every Issue One Verdict

Write one ledger row per open issue before changing anything (`issue`, `verdict`, `ref`, `evidence_or_reason`, `owner_lane`, `next_step`):

| Verdict | Use it when | Action |
|---|---|---|
| `FIXED` | A merged PR and its commit deliver the whole ticket | Comment with both, close as completed |
| `DUPLICATE` | An older ticket covers the same cause, or the ticket is folded into its parent | Label `duplicate`, name the surviving ticket, close as not planned |
| `STALE` | 30 days with no comment, PR, or commit reference, and nobody holds it | List it for the maintainer; do not close |
| `REAL` | Work remains | Set an owner lane and a next step |
| `EPIC` | Groups other tickets | List its open children |
| `LAB` | Single tracking ticket for a non-blocking nightly check | Keep one per check |

- **Before closing anything, check that nobody holds it** (no open PR, no assignee, no active branch).
- **Folding:** append `- [ ] #N: <what remains> (folded YYYY-MM-DD, reopen to start)` to the parent issue's **body**, verify by reading back, then close `#N` as `not planned` referencing the parent.
- **Closing an epic:** close only when its body and comments hold no unticked items and no open release checks.
- **Idle time:** measure from the last non-triage comment or reference, never `updatedAt`.

## 4. Set One Priority

| Label | Meaning |
|---|---|
| `priority:p0` | Stops the line (red `main`, stalled CI, broken release train, active publish blocker) |
| `priority:p1` | Being delivered now (current cut work; epics with an open P0 child) |
| `priority:p2` | Speed, hardening, refactors, CI improvements |
| `priority:p3` | Later (research, nice-to-haves) |

## 5. Set Labels and Parent

Every open issue carries `triaged`, one `priority:*`, one `type:*` (`type:epic`, `type:defect`, `type:task`, or `type:chore`), one `lane:*` (from the 8 lanes above; use `lane:other` only when none fits), and at least one `area:*` (from the 10 areas above). Remove legacy labels (`bug`, `kind:*`, `P0`, `P1`).

- Top-level epic: `type:epic`, `epic`, no parent.
- Sub-epic: `type:epic`, `epic:<N>`, open parent.
- All other issues: `type:defect` / `type:task` / `type:chore`, `epic:<N>`, open parent.

Pace GitHub writes (~1 s apart) to respect secondary rate limits.

## 6. Assign Milestones

- **Current cut** (`vX.Y.Z — <Two Words>`): P0 issues, release-automation tickets, and PRs that are ready or reference a P0.
- **Queued cuts**: one theme per patch version (<= 20 open items each).
- **Later** (`vX.Y.0 — <Two Words>`): multi-cut work and deferred P3s.
- Version order decides what comes next, not `due_on`. An open P0 moves to the next patch cut if the current cut ships from green `main`.
- Every PR follows its referenced issue (ready PRs and P0 PRs go in the current cut).
- When a cut ships: collect merged PRs and closed issues into the shipped milestone, carry remaining open items to the next patch cut, and close the shipped milestone.

## 7. Ready PRs and Thin Tickets

- Report open PR count against the cap (`30`).
- A PR is ready when `CLEAN`, `MERGEABLE`, and not a draft. List P0 fixes first, then ticket-closing PRs; mark docs/tests/chore-only PRs.
- Thin P0/P1 tickets get one idempotent comment (`<!-- triage:... -->`) with priority, parent, milestone, linked PRs/blockers, acceptance checks, and proof command.

## 8. Verify from GitHub

Take a fresh snapshot and assert `0` violations across:
- missing/duplicate `priority:*`, `type:*`, `lane:*`, `area:*`, or `triaged` labels;
- legacy labels (`bug`, `P0`, `P1`, `kind:*`);
- missing/closed parents or mismatched `epic:<N>` labels;
- epics below P1 with an open P0 child;
- P0 issues outside the current cut;
- issues or PRs without a milestone;
- milestones not matching `vX.Y.Z — <Two Words>` (or containing `misc`/`backlog`), missing descriptions, empty, overdue, or patch cuts with `> 20` open items;
- open milestones whose version is already tagged.

Post one idempotent summary comment on `#8989`.

## 9. Where These Rules Live

- **Single source of truth:** `docs/rules/triage-discipline.md`.
- **Agent entrypoint:** concise pointer in `CLAUDE.md`, with `AGENTS.md` symlinked to `CLAUDE.md`.
