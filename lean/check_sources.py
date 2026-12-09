#!/usr/bin/env python3
"""Reject proof escape hatches in the Lean sources.

    python lean/check_sources.py

``FinalCheck.lean`` already fails the build if a guarded theorem gains an
axiom. This scan is a second, independent check on every Lean file of the
package and on ``FinalCheck.lean`` itself: after removing comments and string literals it rejects
commands that add trust (``axiom``, ``sorry``, ``native_decide``,
``implemented_by``, ``extern``, ``unsafe``, ``opaque``, ``partial``,
``skipKernelTC``), that run code at elaboration time (``elab``, ``macro``,
``syntax``, ``run_cmd``, ``initialize``, ``#eval``) or that stop checking a
file early (``#exit``). Comments may mention these words.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

FORBIDDEN = (
    "sorry",
    "admit",
    "axiom",
    "native_decide",
    "implemented_by",
    "extern",
    "unsafe",
    "opaque",
    "elab",
    "macro",
    "macro_rules",
    "syntax",
    "run_cmd",
    "run_elab",
    "initialize",
    "builtin_initialize",
    "partial",
    "#eval",
    "#exit",
    "skipKernelTC",
)
PATTERN = re.compile(r"(?<![\w'#])(" + "|".join(FORBIDDEN) + r")(?![\w'])")


def strip_comments_and_strings(text: str) -> str:
    """Blank out nested block comments, line comments and string literals."""
    out = []
    i, depth, in_string = 0, 0, False
    while i < len(text):
        pair = text[i : i + 2]
        char = text[i]
        if in_string:
            if char == "\\":
                out.append("  ")
                i += 2
                continue
            if char == '"':
                in_string = False
            out.append("\n" if char == "\n" else " ")
        elif pair == "/-":
            depth += 1
            out.append("  ")
            i += 2
            continue
        elif depth and pair == "-/":
            depth -= 1
            out.append("  ")
            i += 2
            continue
        elif depth:
            out.append("\n" if char == "\n" else " ")
        elif pair == "--":
            end = text.find("\n", i)
            end = len(text) if end < 0 else end
            out.append(" " * (end - i))
            i = end
            continue
        elif char == '"':
            in_string = True
            out.append(" ")
        else:
            out.append(char)
        i += 1
    if depth or in_string:
        raise ValueError("unterminated comment or string")
    return "".join(out)


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent
    files = sorted((root / "DrrLean").rglob("*.lean"))
    files += [root / "DrrLean.lean", root / "FinalCheck.lean"]
    problems = []
    for path in files:
        code = strip_comments_and_strings(path.read_text(encoding="utf-8"))
        for number, line in enumerate(code.splitlines(), start=1):
            for match in PATTERN.finditer(line):
                problems.append(f"{path.relative_to(root)}:{number}: {match.group(1)}")
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"Checked {len(files)} Lean files: {len(problems)} forbidden tokens.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
