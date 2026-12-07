# CLAUDE.md

This repo runs `context-engine` (kit block below). A session starts with `context-engine orient`
(the plugin's `SessionStart` hook runs it): the banner, the board and the open questions. What is
committed, pushed and released is `HANDOFF.md`. Open work is the board (`context-engine task list`,
tasks `PEA-n`); settled items stay in `ARCHIVE.md`; `TODO.md` is retired. General environment and
git rules come from your global `CLAUDE.md`; the rules below are this repo's own, and stricter.

## The engine

`context-engine` runs from its own pinned, non-editable environment at `.context-engine/env/`
(gitignored), never from this repo's test env. `<engine-python>` is its interpreter
(`.context-engine/env/bin/python`, or `.context-engine/env/Scripts/python.exe` for a Windows
venv) and `context-engine` means `<engine-python> -m context_engine`. On a clone, rebuild it at
the pin, `<pin>` = `9062e76c87f294dcb2320fb95c00b06d81b97cdb`:

    python3.12 -m venv .context-engine/env
    <engine-python> -m pip install "context-engine @ git+https://github.com/averykhoo/context-engine@<pin>"

## Pushing and releasing

- **Each of these needs the owner's explicit go-ahead for that specific step:** pushing,
  opening a PR, merging, bumping the version, releasing to PyPI. Committing locally on
  a branch is fine.
- A branch made for another repo is named after it, for example
  `adhoc-microphone-array/per-source-interference`, and gets a board task saying where it came
  from and what it waits on. Keep that task current; close it only when the work is released or
  dropped.

## Performance work

The ground rules (no threads or subprocesses in library code; measure deviation against MATLAB;
quote only `benchmarks/ab.py` timings) and "picking this up" are `docs/perf-rules.md`. Read it
before any perf or numerics task.

<!-- context-engine kit 0.6 begin -->
framework: 0.6

This repo runs the context-engineering framework through `context-engine`. Its rules are the file
imported on the next line, which the framework owns: an upgrade replaces it whole, so it is never
edited here, and this repo's own rules go in this file, outside these markers. If those rules are
not in your context, read that file; if it is missing, run the engine's lint
(`<engine-python> -m context_engine lint`), which names the fix.

@docs/framework/contract.md
<!-- context-engine kit 0.6 end -->

## Gate

`python -m pytest -q && context-engine lint`, from the repo root, before every commit that
touches code or tests; then `python -m pytest -q -m oracle` (opt-in, deselected by default).
`context-engine gate run` runs and records the first step (`[gate]` in `context.toml`), and a
commit of only records and prose needs `context-engine lint` alone.
