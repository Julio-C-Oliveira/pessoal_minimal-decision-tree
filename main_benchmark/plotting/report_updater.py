"""Idempotent Markdown report section updater using HTML sentinel comments."""

from __future__ import annotations

import os
import re

START_MARKER = "<!-- PLOTS:START -->"
END_MARKER = "<!-- PLOTS:END -->"

_BLOCK_RE = re.compile(
    rf"{re.escape(START_MARKER)}.*?{re.escape(END_MARKER)}",
    re.DOTALL,
)


def upsert_plots_section(report_path: str, markdown_body: str) -> None:
    """Insert or replace the managed <!-- PLOTS:START --> ... <!-- PLOTS:END --> block."""
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"Report file not found: {report_path}")

    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()

    managed_block = f"{START_MARKER}\n{markdown_body.strip()}\n{END_MARKER}"

    if START_MARKER in content and END_MARKER in content:
        updated = _BLOCK_RE.sub(lambda _m: managed_block, content, count=1)
    else:
        sep = "\n\n" if not content.endswith("\n\n") else ""
        if content.endswith("\n") and not content.endswith("\n\n"):
            sep = "\n"
        updated = f"{content}{sep}{managed_block}\n"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(updated)
