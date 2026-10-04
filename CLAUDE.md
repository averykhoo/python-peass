# CLAUDE.md

Working state lives in `TODO.md` (open work, with PROCESS STATE banners at the
top) and `ARCHIVE.md` (settled items). **Read `TODO.md`'s banners before doing
anything.** They say what is committed, pushed and released.

## Pushing and releasing

**Never push, open a PR, merge, bump the version or release to PyPI without the
owner's explicit go-ahead for that specific step.** Committing locally on a
branch is fine.

A branch made for another repo is named after it, for example
`adhoc-microphone-array/per-source-interference`. Such a branch has a `TODO.md`
banner saying where it came from and what it is waiting on. That banner is the
record: keep it current, and remove it only when the branch is merged or dropped.

## Environment and gate

- **Environment:** conda env `python-peass`. Call it by full path:
  `C:/Users/user/anaconda3/envs/python-peass/python.exe`. Bare `python` is broken
  on this laptop. Torch is installed, so the torch backend tests run.
- **Gate before every commit:** `python -m pytest -q`, then `python -m pytest -q -m oracle`
  (opt-in; it is deselected by default).
- **Rules for performance work** (no threads or subprocesses in library code;
  measure deviation against MATLAB) are at the top of `TODO.md`.
