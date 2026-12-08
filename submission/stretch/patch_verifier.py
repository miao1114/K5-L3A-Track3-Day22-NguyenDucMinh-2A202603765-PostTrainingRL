"""Patched final-line verifier demo for Rubric R6.2 (kept separate from frozen protocol)."""

import re

_CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z", re.ASCII)
_PATCHED_FINAL_LINE_RE = re.compile(r"\AĐáp số: (0|-?[1-9][0-9]*)\Z", re.ASCII)


def patched_verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Patched C1 verifier rejecting '-0', leading zeros, trailing text, and truncation.

    Demonstrates the fix for NEW_EXPLOIT ('Đáp số: -0' with answer '0') without
    modifying rlvr/verifiers.py after protocol lock.
    """
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or not _CANONICAL_INT_RE.fullmatch(answer):
        return 0.0
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    match = _PATCHED_FINAL_LINE_RE.fullmatch(lines[-1])
    if not match:
        return 0.0
    return 1.0 if match.group(1) == answer else 0.0
