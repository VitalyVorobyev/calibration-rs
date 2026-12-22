"""The Python examples of the READMEs run as printed.

The ``python`` blocks of the repository's README and of the package's README
(the PyPI page) run in order, one namespace per file, so a block may use what
an earlier one defined. A ``text`` block straight after a Python block is its
output, and must match.

A block that cannot run here, because it needs files, a download or names the
README does not define, says so in a comment on the line before its fence,
which no renderer shows::

    <!-- not run: needs an image folder -->
"""

from __future__ import annotations

import contextlib
import io
import re
import traceback
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
READMES = ("README.md", "crates/vision-calibration-py/README.md")
NOT_RUN = re.compile(r"<!-- not run: \S.* -->")


@dataclass
class Block:
    """A fenced block: its language, the line its code starts at and its code."""

    language: str
    line: int
    code: str
    not_run: bool = False
    #: The output the README shows for it, if it shows one.
    output: str | None = None


def python_blocks(text: str) -> list[Block]:
    lines = text.splitlines()
    blocks: list[Block] = []
    previous: tuple[Block, int] | None = None  # the last block and its end
    i = 0
    while i < len(lines):
        if not lines[i].startswith("```"):
            i += 1
            continue
        end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith("```"))
        block = Block(
            language=lines[i][3:].strip(),
            line=i + 2,
            code="\n".join(lines[i + 1 : end]) + "\n",
            not_run=i > 0 and NOT_RUN.fullmatch(lines[i - 1].strip()) is not None,
        )
        if block.language == "python":
            blocks.append(block)
        elif block.language == "text" and previous is not None:
            before, stop = previous
            if before.language == "python" and not any(
                line.strip() for line in lines[stop + 1 : i]
            ):
                before.output = block.code
        previous = (block, end)
        i = end + 1
    return blocks


def failures(text: str, name: str) -> list[str]:
    """What is wrong with the examples of a README, one entry per block."""
    found: list[str] = []
    namespace: dict[str, object] = {"__name__": "readme"}
    for block in python_blocks(text):
        if block.not_run:
            continue
        where = f"{name}:{block.line}"
        # Blank lines first, so a traceback names the README's own lines.
        source = "\n" * (block.line - 1) + block.code
        stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout):
                exec(compile(source, name, "exec"), namespace)
        except Exception:
            found.append(f"{where}: the example does not run\n{traceback.format_exc()}")
            continue
        if block.output is not None and stdout.getvalue() != block.output:
            found.append(
                f"{where}: the README shows\n{block.output}"
                f"but the example prints\n{stdout.getvalue()}"
            )
    return found


class ReadmeSnippetsTest(unittest.TestCase):
    def test_every_example_runs(self) -> None:
        for name in READMES:
            with self.subTest(readme=name):
                text = (ROOT / name).read_text(encoding="utf-8")
                self.assertTrue(any(not b.not_run for b in python_blocks(text)))
                found = failures(text, name)
                if found:
                    self.fail("\n".join(found))

    def test_a_broken_example_is_reported(self) -> None:
        broken = "```python\nmissing_name\n```\n"
        self.assertEqual(len(failures(broken, "x.md")), 1)
        self.assertEqual(failures("<!-- not run: needs files -->\n" + broken, "x.md"), [])
        # The comment has to give the reason, on the line right before.
        self.assertEqual(len(failures("<!-- not run: -->\n" + broken, "x.md")), 1)
        self.assertEqual(
            len(failures("<!-- not run: needs files -->\n\n" + broken, "x.md")), 1
        )

    def test_a_stale_output_is_reported(self) -> None:
        self.assertEqual(
            failures("```python\nprint(1)\n```\n\n```text\n1\n```\n", "x.md"), []
        )
        self.assertEqual(
            len(failures("```python\nprint(1)\n```\n\n```text\n2\n```\n", "x.md")), 1
        )


if __name__ == "__main__":
    unittest.main()
