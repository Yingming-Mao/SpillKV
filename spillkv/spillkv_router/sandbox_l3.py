"""Safe Plain-Text L3 Archive for Track 1 Symbolic Lookup (no host shell execution by default)."""
from __future__ import annotations

import re
from typing import List, Tuple


class PlainTextL3Archive:
    """In-memory read-only UTF-8 L3 archive (~4 MB / 1M tokens) with safe pure-Python regex search.

    Host shell execution is intentionally disabled in the public SDK to prevent prompt-injected
    command execution on user machines.
    """

    def __init__(self, text: str):
        self.text = text
        self.lines = text.splitlines()

    def search(self, pattern: str, max_hits: int = 20, context_lines: int = 2) -> List[Tuple[int, str]]:
        """Case-insensitive regex search returning (1-based line_no, snippet) pairs."""
        rx = re.compile(pattern, re.IGNORECASE)
        hits: List[Tuple[int, str]] = []
        n = len(self.lines)
        for idx, line in enumerate(self.lines):
            if rx.search(line):
                st = max(0, idx - context_lines)
                ed = min(n, idx + context_lines + 1)
                snippet = "\n".join(f"{k + 1}: {self.lines[k]}" for k in range(st, ed))
                hits.append((idx + 1, snippet))
                if len(hits) >= max_hits:
                    break
        return hits

    def read_lines(self, start_line: int, end_line: int) -> str:
        """Read 1-based inclusive line slice `[start_line, end_line]` safely."""
        st = max(0, start_line - 1)
        ed = min(len(self.lines), end_line)
        return "\n".join(f"{k + 1}: {self.lines[k]}" for k in range(st, ed))
