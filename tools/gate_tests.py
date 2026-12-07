"""Run this repo's test suite with its own test interpreter: the gate's first step.

`context-engine gate run` starts this file with the engine's interpreter (`{python}` in
`[gate] command`, context.toml), which is not this repo's test env: the engine runs from its own
pinned env and has no torch. So this script picks the test interpreter, first match wins:

1. the `PEASS_TEST_PYTHON` environment variable, when set and non-empty;
2. the first line of `.context-engine/test-python` (gitignored, machine-specific: one line naming
   the interpreter, e.g. `C:/Users/<you>/anaconda3/envs/python-peass/python.exe`; a relative path
   is read from the repo root);
3. `python` on PATH.

It then runs `<interpreter> -m pytest -q` from the repo root, with any arguments it was given
appended (`gate run --readers` appends test node ids), and exits with pytest's exit code. A named
interpreter that does not exist is an error (exit 2), never a fall-through to the next choice: a
gate run on the wrong interpreter could skip the torch tests and still pass.

Standard library only; it must run on the engine's interpreter.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_VAR = "PEASS_TEST_PYTHON"
POINTER = ROOT / ".context-engine" / "test-python"


def pick() -> tuple[str, str]:
    """The test interpreter and where it came from; exits 2 when the named one is missing."""
    named = os.environ.get(ENV_VAR, "").strip()
    source = f"${ENV_VAR}"
    if not named and POINTER.is_file():
        lines = POINTER.read_text(encoding="utf-8").splitlines()
        named = lines[0].strip() if lines else ""
        source = str(POINTER.relative_to(ROOT).as_posix())
        if not named:
            sys.stderr.write(f"gate_tests: {source} is empty; name the test interpreter on its first line, or delete it\n")
            sys.exit(2)
    if named:
        path = Path(named)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            sys.stderr.write(f"gate_tests: {source} names '{named}', which is not a file\n")
            sys.exit(2)
        return str(path), source
    found = shutil.which("python")
    if not found:
        sys.stderr.write(f"gate_tests: no ${ENV_VAR}, no {POINTER.relative_to(ROOT).as_posix()}, and no python on PATH\n")
        sys.exit(2)
    return found, "python on PATH"


def main(argv: list[str]) -> int:
    python, source = pick()
    print(f"gate_tests: {python} (from {source}) -m pytest -q {' '.join(argv)}".rstrip(), flush=True)
    return subprocess.run([python, "-m", "pytest", "-q", *argv], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
