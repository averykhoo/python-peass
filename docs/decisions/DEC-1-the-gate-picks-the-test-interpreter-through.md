---
type: Decision
id: DEC-1
title: The gate picks the test interpreter through tools/gate_tests.py; context.toml stays out of the code scope
decision_status: PROVISIONAL
actor: claude-code/claude-sonnet-5-5
decided: 2026-12-07
session: 2026-12-07b
body_sha: sha256:77a3792e3711f2a692d0ec9f7ed551bad02f4f74cf56752cf543c0124957199d
---

The agent's call (session 2026-12-07b), PROVISIONAL until the owner reviews it.

The gate's test step is `["{python}", "tools/gate_tests.py"]`: the engine's interpreter runs a
stdlib-only script that picks the test interpreter from `$PEASS_TEST_PYTHON`, else the first line
of the gitignored `.context-engine/test-python`, else `python` on PATH, and fails (exit 2) when the
one named is not a file. No machine path is committed (commit 759b63f).

`tools/gate_tests.py` is in the `code` scope, so editing it stales a green run. `context.toml` stays
excluded from it: a changed `[gate] command` already matches no earlier ledger row (`gate status`
compares the command), and a changed scope definition is hashed into the scope id's header, so
nothing a test depends on in `context.toml` can change without the gate noticing.

Wrong if a test starts reading `context.toml`, or if the engine stops comparing the command.
