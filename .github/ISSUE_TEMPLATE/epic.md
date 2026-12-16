---
name: Epic / Release Track
about: Track a multi-PR epic or capability milestone with falsifiable close receipts (#8969)
labels: epic
---

> /goal: <one-sentence falsifiable objective>

close-requires: <receipt path, PR URL, or `apr qa <model>` command>

## Done when
- [ ] <falsifiable acceptance criterion 1>
- [ ] <falsifiable acceptance criterion 2>

## Receipts required
- Link exact commands, exit codes, commit SHAs, or release-binary `apr qa` outputs (`Capability Match: PASS` and `Golden Output: PASS` for model-capability epics).
- Never close an epic on a release tag alone; open epics receive `released-in-vX.Y.Z` instead.
