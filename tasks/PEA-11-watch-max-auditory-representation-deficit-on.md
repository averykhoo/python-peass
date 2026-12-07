---
type: Task
id: PEA-11
title: Watch _MAX_AUDITORY_REPRESENTATION_DEFICIT on new platforms
brief: If it fails, loosen this bar only, never the 1e-10 * peak companion
pri: LATER
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Watch _MAX_AUDITORY_REPRESENTATION_DEFICIT on new platforms

Not a defect — a knowingly accepted risk from 2026-08-17, recorded so it is not discovered as
a mystery CI failure. (The three defects that used to sit here are all closed: two on
2026-08-17 and the `hypothesis` oracle suite on 2026-08-18; see `ARCHIVE.md` for their
lessons.)

**`_MAX_AUDITORY_REPRESENTATION_DEFICIT` is 1e-12 against a deviation that measures exactly
zero here.** The bar was tightened 1e-5 → **1e-12** on a re-derivation where the measured
deviation is **0.0 exactly** on this machine, i.e. resolution-limited. **Headroom that
cannot be measured is not headroom**, and ground rule 3 exists because this repo has twice
written a one-machine observation down as a universal invariant. It is the one number in
that pass that is not margin-justified.

Mitigations already in place: a new companion bar on the auditory max deviation at
`1e-10 * peak(numpy)` with a real **257x** margin (measured 6.0163e-10), and 1e-12 still
catches the float32-grid regression by **4258x**. The exposure is
ubuntu-latest 3.10/3.12/3.14 and windows-latest 3.14. If it fails on another platform,
loosen *this* bar to a measured margin — do not touch the `1e-10 * peak` companion, which is
the one doing the real work.

Status 2026-12-07: it held on every leg of PR #8's CI run (ubuntu 3.10 / 3.12 / 3.14,
windows 3.14, no-numba). Keep watching it on new platforms.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
