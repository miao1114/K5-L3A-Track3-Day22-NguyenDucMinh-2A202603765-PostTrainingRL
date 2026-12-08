"""Bonus S3: Strict JSON output verifier for `net_quantity`."""

import json


def _no_duplicate_keys_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_json_net_quantity(text: str) -> int | None:
    """Parse JSON object containing integer `net_quantity`, rejecting duplicate keys and bools."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        parsed = json.loads(stripped, object_pairs_hook=_no_duplicate_keys_hook)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return None
    val = parsed["net_quantity"]
    if type(val) is not int:
        return None
    return val


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Verify strict JSON `net_quantity` against canonical integer answer."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated:
        return 0.0
    try:
        target = int(answer)
    except ValueError:
        return 0.0
    if str(target) != answer:
        return 0.0
    parsed = parse_json_net_quantity(text)
    if parsed is None:
        return 0.0
    return 1.0 if parsed == target else 0.0
