"""Markdown is written one paragraph per line (tests/markdown_lines.py)."""

from tests.markdown_lines import ROOT, unwrap, wrapped


def test_no_markdown_file_wraps_a_paragraph() -> None:
    found = [str(path.relative_to(ROOT)) for path in wrapped()]
    assert not found, (
        "a paragraph is broken over several lines; write it on one line, "
        f"or run `python -m tests.markdown_lines --write`: {found}"
    )


def test_unwrap_joins_prose_and_nothing_else() -> None:
    before = """---
title: A
  title
---

# A heading
that a line follows

A paragraph broken
over three
lines.

- an item broken
  over two lines
- a second item
    - a nested item
      broken too

1. one
   more

```python
x = 1
y = 2
```

| a | b |
| - | - |
| 1 | 2 |

<p align="center">
  <b>kept</b><br>
  as written
</p>

!!! note "A title"

    Text of the note
    on two lines.

        code in
        the note

    More text of the note
    on two lines.

Indented code under a paragraph:

    a = 1
    b = 2

A line that ends on purpose\\
and the next one.
"""
    after = """---
title: A
  title
---

# A heading
that a line follows

A paragraph broken over three lines.

- an item broken over two lines
- a second item
    - a nested item broken too

1. one more

```python
x = 1
y = 2
```

| a | b |
| - | - |
| 1 | 2 |

<p align="center">
  <b>kept</b><br>
  as written
</p>

!!! note "A title"

    Text of the note on two lines.

        code in
        the note

    More text of the note on two lines.

Indented code under a paragraph:

    a = 1
    b = 2

A line that ends on purpose\\
and the next one.
"""
    assert unwrap(before) == after
    assert unwrap(after) == after
