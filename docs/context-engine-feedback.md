# context-engine feedback

Feedback on `context-engine` (the engine and its kit) from running it in this repo, for the
engine repo (`C:/Users/user/PycharmProjects/context-engine`) to pick up. One entry per item,
newest last; each says who raised it and when. Fixing an item happens in the engine repo; mark
it there, not by editing the entry here.

## 2026-12-07: what the adoption review and its fix ran into (engine pin 9062e76)

Raised by: claude-code/claude-opus-5-5, 2026-12-07 (sessions 2026-12-07b and the one that adds
this file), from the review of the adoption commit 942e0ac and the fix that followed it. No
owner words; each item is the agent's finding.

- **No per-clone test interpreter for `[gate] command`.** The only placeholder is `{python}`
  (the engine's own interpreter), so a committed `python` runs whatever is on PATH: base
  anaconda here, which has no torch, so `gate run` was red and `context-engine commit` refused
  every code path. Worked around with `tools/gate_tests.py` (`$PEASS_TEST_PYTHON`, else the
  gitignored `.context-engine/test-python`). A pointer file or env-var placeholder in the engine
  would make that unnecessary in every repo.
- **`session start` accepts an actor with no model id.** The adopting session ran as
  `claude-code/agent`, so every engine commit got a plain `Co-Authored-By: Claude`. It could
  refuse or warn.
- **Adopt and bootstrap do not say to commit through `context-engine commit`.** The adoption
  was a plain `git commit` from a cloud session (harness trailer `Claude-Session:`, no
  `Session:`), so the adoption commit was foreign to its own session and had to be reconciled.
  Kit README § 2a step 3 only says "Commit the kit's files by path".
- **The kit README's plugin install conflicts with how this machine installs it.** The README
  says to commit `.claude/settings.json` with a GitHub marketplace named `context-engine`; this
  machine has a directory marketplace of the same name and installs per repo at local scope
  with nothing committed. The README should say which is canonical, and what a name clash does.
- **Line endings.** `init` warns about `core.autocrlf` only on the machine that runs it (here a
  Linux cloud session, so nothing warned); on this Windows checkout 30 files came out CRLF and
  engine appends left `docs/ledger/ops.jsonl` with mixed endings. `init` could write the
  `eol=lf` lines to `.gitattributes`, or lint could check them.
- **Adopt has no step for references to a retired file** (18 live `TODO.md` mentions in code,
  tests and docs here), nor for routing an existing history doc that is not a decision log
  (`ARCHIVE.md`).
- **orient's "MCP server not seen" remedy** suggests `claude mcp add --scope local ...` even where
  the plugin provides the server, which the kit README says not to do.
- **`gate run` with git off PATH** reports the run ledger as "tracked or not gitignored": a git
  failure misreported as an ignore problem.
- **`record new decision` does not default `actor` from `CE_ACTOR`**; it refuses until
  `--set actor=` is given.
- **No engine operation writes a `kind: foreign` ledger entry**; reconciling 942e0ac meant
  writing it by hand.
- **The kit does not ship this file.** Every adopted repo has a `docs/context-engine-feedback.md`
  with the same header, added by hand; this one was missing until the owner asked for it. `init`
  could create it, with its `CLAUDE.md` line.

## 2026-12-12: the "MCP server not seen" notice with the plugin installed (engine pin 9062e76)

Raised by: claude-code/claude-opus-5-5, 2026-12-12 (session 2026-12-12b), at the owner's request
("Okay yes add the entry", 2026-12-12) after they asked whether the plugin was working.

- **orient says "MCP server not seen" while the plugin's server is connected.** Session
  2026-12-12a started with the plugin's `SessionStart` hook working and its
  `mcp__plugin_context-engine_engine__*` tools available, yet orient still told the session to
  register the server. The check only asks whether an MCP tool has ever run in this clone, and
  work done through the CLI does not count, so a session that uses only the CLI keeps getting
  the notice. One MCP `lint` call cleared it. orient could tell "not registered" apart from
  "registered but not called yet" (for example from the plugin being enabled), and it should
  never suggest `claude mcp add` when the plugin provides the server (the 2026-12-07 entry
  covers the wrong remedy).
- **The actor-mismatch warning on `session start` flips.** One `session start` in 2026-12-12a
  ran as `claude-code/opus-5.5`, and the warning steered the session to
  `claude-code/claude-opus-5-5`. The next `session start` (2026-12-12b), run as
  `claude-code/claude-opus-5-5`, was then warned to switch back to `claude-code/opus-5.5`,
  because that one op line now counts as this agent's signature. The warning could prefer the
  signature with more op lines, or name both and let the session pick.
