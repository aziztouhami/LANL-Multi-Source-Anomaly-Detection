"""Shared helpers for the notebook builders (_build_*.py).

- md(text) / code(text): collect cells; every code cell must start with a one-line comment saying what it shows.
- Code cells are formatted with black (line length 110); over-long string literals inside brackets are split at a
  space into adjacent literals (never inside an f-string field).
- write(path): writes the notebook and reports any line still longer than 110 characters.
"""
from __future__ import annotations

import re
from pathlib import Path

import black
import nbformat as nbf

LINE = 110
_STR_LINE = re.compile(r"""^(\s*)(f?)(["'])(.*)\3(,?)\s*$""")


def _split_point(body: str, limit: int) -> int:
    """Last space before `limit` outside {...} (keeps f-string fields intact); -1 if none."""
    depth, best = 0, -1
    for i, ch in enumerate(body[:limit]):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == " " and depth == 0 and i > 20:
            best = i
    return best


_TAIL = re.compile(r"""^(f?)(["'])(.*)\2(,?\)?,?)\s*$""")


def _trailing_literal(line: str):
    """(prefix, f, quote, body, suffix) for a line ending in ONE string literal after a short code prefix."""
    for i, ch in enumerate(line):
        if ch not in "\"'":
            continue
        start = i - 1 if i > 0 and line[i - 1] == "f" else i
        before = line[start - 1] if start > 0 else " "
        if before not in " =(:[{,":
            continue
        m = _TAIL.match(line[start:])
        if m and m.group(2) not in m.group(3).replace("\\" + m.group(2), ""):
            return line[:start], m.group(1), m.group(2), m.group(3), m.group(4)
    return None


def split_long_strings(src: str) -> str:
    out = []
    for line in src.splitlines():
        while len(line) > LINE:
            t = _trailing_literal(line)
            if not t:
                break
            prefix, f, q, body, suffix = t
            cut = _split_point(body, LINE - len(prefix) - len(f) - 3)
            if cut < 0:
                break
            ind = " " * (len(prefix) - len(prefix.lstrip()) + (4 if prefix.strip() else 0))
            out.append(f"{prefix}{f}{q}{body[:cut + 1]}{q}")
            line = f"{ind}{f}{q}{body[cut + 1:]}{q}{suffix}"
        out.append(line)
    return "\n".join(out)


def _fmt(src: str) -> str:
    return black.format_str(src, mode=black.Mode(line_length=LINE)).rstrip("\n")


class Builder:
    def __init__(self):
        self.cells = []

    def md(self, s: str) -> None:
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s: str) -> None:
        src = s.strip("\n")
        if not src.lstrip().startswith("#"):
            raise ValueError(f"code cell {len(self.cells)} has no leading comment:\n{src[:200]}")
        try:
            src = _fmt(split_long_strings(_fmt(src)))
        except Exception as e:
            raise ValueError(f"black failed on cell {len(self.cells)}: {e}\n{src[:300]}")
        self.cells.append(nbf.v4.new_code_cell(src))

    def write(self, path: Path) -> None:
        nb = nbf.v4.new_notebook()
        nb["cells"] = self.cells
        nb["metadata"]["kernelspec"] = {"display_name": "Python (lanl-anomaly)", "language": "python", "name": "lanl-anomaly"}
        nbf.write(nb, str(path))
        long = [(i, ln) for i, c in enumerate(self.cells) if c["cell_type"] == "code"
                for ln in c["source"].splitlines() if len(ln) > LINE]
        print(f"written {len(self.cells)} cells to {Path(path).name}; code lines > {LINE} chars: {len(long)}")
        for i, ln in long:
            print(f"  cell {i}: {len(ln)} {ln[:90]}")
