"""Markdown here is written one paragraph per line, with no manual line breaks.

A paragraph or a list item is one line however long it is, and the
editor wraps it. `unwrap` joins the lines of a wrapped paragraph;
`tests/test_layout.py` fails on a tracked file it would change.

    python -m tests.markdown_lines            # list the files with wrapped paragraphs
    python -m tests.markdown_lines --write    # rewrite them

Left as written: code blocks (fenced or indented), tables, headings,
rules, front matter, and a line that starts with an HTML tag or follows
one that does.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SKIP = {".git", ".venv", ".claude", "site", "node_modules", "promo"}

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_CONTAINER = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s|!!!|\?\?\?|===\s)")
# A line that starts a block of its own and is never joined to the line above.
_BLOCK = re.compile(
    r"""^\s*(?:
        [-*+]\s | \d+[.)]\s          # a list item
      | \#{1,6}(?:\s|$)              # a heading
      | \| | > | <                   # a table row, a quote, HTML
      | !!! | \?\?\? | ===\s         # an admonition, details, a tab
      | \[[^\]]+\]:\s                # a link or footnote definition
      | (?:-{3,}|\*{3,}|_{3,})\s*$   # a rule
    )""",
    re.VERBOSE,
)
# A line the next one is never joined to.
_CLOSED = re.compile(
    r"""^\s*(?:
        \#{1,6}(?:\s|$) | \| | > | < | !!! | \?\?\? | ===\s
      | \[[^\]]+\]:\s | (?:-{3,}|\*{3,}|_{3,})\s*$
    )""",
    re.VERBOSE,
)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_code(lines: list[str], at: int) -> bool:
    """Whether the indented line `at`, after a blank line, starts an indented code block.

    It is the content of a list item or an admonition when the nearest
    line above with a smaller indent opens one less than eight columns
    out; under anything else it is code.
    """
    indent = _indent(lines[at])
    for above in reversed(lines[:at]):
        if above.strip() and _indent(above) < indent:
            return not (_CONTAINER.match(above) and indent - _indent(above) < 8)
    return True


def unwrap(text: str) -> str:
    """`text` with each wrapped paragraph and list item on one line."""
    lines = text.split("\n")
    out: list[str] = []
    fence: str | None = None
    code: int | None = None  # the indent of the indented code block being copied
    joinable = False  # the last line of `out` takes a continuation
    start = 0
    if lines and lines[0].strip() == "---":
        # Front matter: copied through its closing line.
        end = next((n for n in range(1, len(lines)) if lines[n].strip() == "---"), 0)
        out.extend(lines[: end + 1])
        start = end + 1
    for at in range(start, len(lines)):
        line = lines[at]
        opened = _FENCE.match(line)
        if fence is not None:
            out.append(line)
            if opened and opened.group(1).startswith(fence) and line.strip() == opened.group(1):
                fence = None
            continue
        if opened:
            fence, joinable, code = opened.group(1), False, None
            out.append(line)
            continue
        if not line.strip():
            out.append(line)
            joinable = False
            continue
        if code is not None:
            if _indent(line) >= code:
                out.append(line)
                continue
            code = None
        after_blank = not out or not out[-1].strip()
        if after_blank and _indent(line) >= 4 and _is_code(lines, at):
            code, joinable = _indent(line), False
            out.append(line)
            continue
        joined = joinable and not _BLOCK.match(line)
        if joined:
            out[-1] = out[-1].rstrip() + " " + line.strip()
        else:
            out.append(line)
        # Two trailing spaces or a backslash end the line on purpose.
        joinable = (joined or not _CLOSED.match(line)) and not line.endswith(("  ", "\\"))
    return "\n".join(out)


def tracked() -> list[Path]:
    """The Markdown files of the repository."""
    return sorted(
        path for path in ROOT.rglob("*.md")
        if not _SKIP.intersection(path.relative_to(ROOT).parts)
        and not any(part.startswith(".") for part in path.relative_to(ROOT).parts)
    )


def wrapped() -> list[Path]:
    """The files with a paragraph broken over several lines."""
    return [path for path in tracked() if unwrap(path.read_text()) != path.read_text()]


def main(argv: list[str]) -> int:
    found = wrapped()
    for path in found:
        if "--write" in argv:
            path.write_text(unwrap(path.read_text()))
        print(path.relative_to(ROOT))
    return 0 if "--write" in argv or not found else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
