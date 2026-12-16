"""Assertions a dataset item can make about a model's output.

Deliberately boring and deterministic: string, regex, JSON-path and
budget checks. An LLM judge is available separately for things these cannot
express, but a suite built only on judges has no fixed point to regress
against, so the cheap checks come first.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from modelgate.schemas.openai import ChatCompletionResponse


@dataclass(slots=True)
class AssertionResult:
    type: str
    passed: bool
    detail: str


def _output_text(response: ChatCompletionResponse) -> str:
    if not response.choices:
        return ""
    return response.choices[0].message.content or ""


def _tool_names(response: ChatCompletionResponse) -> list[str]:
    if not response.choices:
        return []
    calls = response.choices[0].message.tool_calls or []
    return [call.function.name for call in calls]


def _dig(data: Any, path: str) -> tuple[bool, Any]:
    """Resolve a dotted path like `a.b.0.c`; returns (found, value)."""
    current = data
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                return False, None
            current = current[part]
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return False, None
        else:
            return False, None
    return True, current


def evaluate_assertion(
    spec: dict[str, Any],
    response: ChatCompletionResponse,
    *,
    latency_ms: int,
    cost_micros: int,
) -> AssertionResult:
    kind = str(spec.get("type", "")).lower()
    expected = spec.get("value")
    text = _output_text(response)
    ignore_case = bool(spec.get("ignore_case", False))
    haystack = text.lower() if ignore_case else text
    needle = str(expected).lower() if (ignore_case and expected is not None) else expected

    match kind:
        case "contains":
            ok = str(needle) in haystack
            return AssertionResult(kind, ok, f"{'found' if ok else 'missing'}: {expected!r}")
        case "not_contains":
            ok = str(needle) not in haystack
            return AssertionResult(
                kind, ok, "absent" if ok else f"unexpectedly present: {expected!r}"
            )
        case "equals":
            actual = text.strip()
            target = str(expected).strip()
            ok = actual.lower() == target.lower() if ignore_case else actual == target
            return AssertionResult(kind, ok, f"got {actual[:80]!r}, want {target[:80]!r}")
        case "regex":
            flags = re.IGNORECASE if ignore_case else 0
            ok = re.search(str(expected), text, flags) is not None
            return AssertionResult(kind, ok, f"pattern {expected!r} "
                                             f"{'matched' if ok else 'did not match'}")
        case "min_length":
            ok = len(text) >= int(expected)
            return AssertionResult(kind, ok, f"length {len(text)} vs min {expected}")
        case "max_length":
            ok = len(text) <= int(expected)
            return AssertionResult(kind, ok, f"length {len(text)} vs max {expected}")
        case "is_json":
            try:
                json.loads(text)
                return AssertionResult(kind, True, "parsed as JSON")
            except json.JSONDecodeError as exc:
                return AssertionResult(kind, False, f"not JSON: {exc}")
        case "json_path":
            path = str(spec.get("path", ""))
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                return AssertionResult(kind, False, f"output is not JSON: {exc}")
            found, actual = _dig(parsed, path)
            if not found:
                return AssertionResult(kind, False, f"path {path!r} not present")
            ok = actual == expected
            return AssertionResult(kind, ok, f"{path}={actual!r}, want {expected!r}")
        case "tool_called":
            names = _tool_names(response)
            ok = str(expected) in names
            return AssertionResult(kind, ok, f"tool calls {names}, want {expected!r}")
        case "no_tool_calls":
            names = _tool_names(response)
            return AssertionResult(kind, not names, f"tool calls {names}")
        case "max_latency_ms":
            ok = latency_ms <= int(expected)
            return AssertionResult(kind, ok, f"{latency_ms}ms vs max {expected}ms")
        case "max_cost_micros":
            ok = cost_micros <= int(expected)
            return AssertionResult(kind, ok, f"{cost_micros} vs max {expected} micro-USD")
        case _:
            return AssertionResult(
                kind or "unknown", False, f"unknown assertion type: {kind!r}"
            )


def validate_schema(
    response: ChatCompletionResponse, schema: dict[str, Any]
) -> AssertionResult:
    """Structural check: output must parse as JSON and satisfy the schema."""
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError

    text = _output_text(response)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return AssertionResult("schema", False, f"output is not JSON: {exc}")
    try:
        Draft202012Validator(schema).validate(parsed)
    except ValidationError as exc:
        location = "/".join(str(p) for p in exc.absolute_path) or "(root)"
        return AssertionResult("schema", False, f"{location}: {exc.message}")
    return AssertionResult("schema", True, "schema satisfied")
