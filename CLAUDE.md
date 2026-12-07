# CLAUDE.md

Read the process-state block at the top of `TODO.md` before doing anything. It says
what is committed, pushed and released. Open work lives in `TODO.md`; settled items in
`ARCHIVE.md`. General environment and git rules come from your global `CLAUDE.md`; the
rules below are this repo's own, and stricter.

## Pushing and releasing

- **Each of these needs the owner's explicit go-ahead for that specific step:** pushing,
  opening a PR, merging, bumping the version, releasing to PyPI. Committing locally on
  a branch is fine.
- A branch made for another repo is named after it, for example
  `adhoc-microphone-array/per-source-interference`, and gets a bullet in `TODO.md`'s
  process state saying where it came from and what it waits on. Keep that bullet
  current; remove it only when the work is released or dropped.

## Gate before every commit

`python -m pytest -q`, then `python -m pytest -q -m oracle` (opt-in; deselected by
default). The rules for performance work (no threads or subprocesses in library code;
measure deviation against MATLAB) are at the top of `TODO.md`.
