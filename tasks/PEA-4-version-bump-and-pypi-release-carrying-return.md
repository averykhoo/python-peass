---
type: Task
id: PEA-4
title: Version bump and PyPI release carrying return_interference_by_source
brief: Each step needs the owner's explicit go-ahead
pri: NEXT
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Version bump and PyPI release carrying return_interference_by_source

**`return_interference_by_source` is in `main` but not released** (PR #8,
merged 2026-12-07 with the owner's go-ahead once CI was green). Requested by the
sibling repo `adhoc-microphone-array`, which pins `python-peass==2.0.1.5` from
PyPI until a release carries it. Write-up in `ARCHIVE.md`. **Still to do, each
only on the owner's go:** the version bump and the PyPI release. Remove this
bullet once it is released.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
