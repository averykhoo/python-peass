# CLAUDE.md

This repo runs `context-engine` (kit block below). A session starts with `context-engine orient`
(the plugin's `SessionStart` hook runs it): the banner, the board and the open questions. What is
committed, pushed and released is `HANDOFF.md`. Open work is the board (`context-engine task list`,
tasks `PEA-n`); settled items stay in `ARCHIVE.md`; `TODO.md` is retired. General environment and
git rules come from your global `CLAUDE.md`; the rules below are this repo's own, and stricter.

## The engine

`context-engine` runs from its own pinned, non-editable environment at `.context-engine/env/`
(gitignored), never from this repo's test env. `<engine-python>` is its interpreter:
`.context-engine/env/bin/python` (Linux, macOS), `.context-engine/env/Scripts/python.exe` (a venv
on Windows) or `.context-engine/env/python.exe` (a conda `-p` env on Windows). An env kept
elsewhere is named instead by a one-line `.context-engine/engine-python`, which the plugin reads
first. `context-engine` means `<engine-python> -m context_engine`, with `CE_ACTOR` and `CE_SESSION`
set in every command. On a clone, rebuild it at the pin,
`<pin>` = `9062e76c87f294dcb2320fb95c00b06d81b97cdb`, from the repo root with any Python 3.12+
(`<python3.12+>`: `python3.12` on Linux; on Windows a conda env's `python.exe` by full path, since
bare `python` may be the Store stub; or skip the venv with
`conda create -y -p .context-engine/env python=3.12`):

    <python3.12+> -m venv .context-engine/env
    <engine-python> -m pip install "context-engine @ git+https://github.com/averykhoo/context-engine@<pin>"

The Claude Code plugin (orient hook, MCP server) is installed per machine at local scope, from
the machine's own `context-engine` marketplace, and nothing about it is committed: from the repo
root, `claude plugin install context-engine@context-engine --scope local`, then restart Claude Code.

**Feedback on `context-engine` goes in [`docs/context-engine-feedback.md`](docs/context-engine-feedback.md).** A session
that hits friction, a bug, a doc gap or an idea about the engine, its kit or the framework appends an entry there, in
the format its header gives; owner words go in verbatim, with their date. The engine repo picks entries up later.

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

The tests run on this repo's test env (torch, numpy, the reference deps), never on the engine's
env: `<test-python> -m pytest -q`, from the repo root, then `context-engine lint`, before every
commit that touches code or tests; then `<test-python> -m pytest -q -m oracle` (opt-in, deselected
by default). `context-engine gate run` runs and records the first step: `[gate] command` in
`context.toml` is `tools/gate_tests.py`, which picks `<test-python>` from `$PEASS_TEST_PYTHON`,
else the first line of the gitignored `.context-engine/test-python`, else `python` on PATH, and
fails (exit 2) when the one named is not a file. On a new machine write that pointer once, e.g.
`C:/Users/<you>/anaconda3/envs/python-peass/python.exe`. A commit of only records and prose needs
`context-engine lint` alone.
