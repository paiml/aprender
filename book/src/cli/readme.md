# apr readme

Renders `README.md` from files under `docs/readme/`, so that no line of it is edited by hand.

```bash
apr readme render            # write README.md and docs/readme/crate.md
apr readme render --check    # write nothing; exit 1 on any byte difference
apr readme render --lock     # record prose hashes, then render
apr readme comply            # render check and the readme:Readme shape
apr readme score             # 0-100: derived share, shape, prose review age
```

`docs/readme/README.spec.yaml` lists the blocks in order. A block is either `derived`
(one of a fixed set of generators: frontmatter, cargo-meta, workspace-members,
ci-commands, make-targets, contracts-count, license, badges, cli-help, example) or
`prose` (a Markdown file whose hash is recorded in `docs/readme/README.lock.json`,
with an owner and a review date).

Exit codes: `0` conforms, `1` violations (all of them are listed), `2` usage error or an
input that could not be read. Nothing is built and the network is not used.
