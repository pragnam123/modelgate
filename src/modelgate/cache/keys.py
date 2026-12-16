"""Canonical cache keys.

Isolation is enforced by construction: tenant, model and system prompt are
always part of the key material, so one tenant can never read another's
entries and a changed system prompt can never reuse an old answer.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from modelgate.schemas.openai import ChatCompletionRequest

# Request fields that change the answer and therefore belong in the key.
_SEMANTIC_FIELDS = (
    "temperature",
    "top_p",
    "n",
    "stop",
    "max_tokens",
    "max_completion_tokens",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "response_format",
    "tool_choice",
    "parallel_tool_calls",
)


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def system_hash(request: ChatCompletionRequest) -> str:
    """Hash of the system/developer prompt only."""
    return sha256_hex(request.system_text())


def _canonical_messages(request: ChatCompletionRequest) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in request.messages:
        entry: dict[str, Any] = {"role": message.role, "content": message.text()}
        if message.name:
            entry["name"] = message.name
        if message.tool_call_id:
            entry["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": call.id,
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                }
                for call in message.tool_calls
            ]
        out.append(entry)
    return out


def _canonical_tools(request: ChatCompletionRequest) -> list[dict[str, Any]]:
    if not request.tools:
        return []
    return sorted(
        (
            {
                "name": tool.function.name,
                "description": tool.function.description or "",
                "parameters": tool.function.parameters or {},
            }
            for tool in request.tools
        ),
        key=lambda t: t["name"],
    )


def exact_cache_key(
    request: ChatCompletionRequest, *, tenant_id: str, model: str
) -> str:
    """Full-fidelity key: identical requests from the same tenant collide, nothing else."""
    payload = {
        "v": 1,
        "tenant": tenant_id,
        "model": model,
        "system": system_hash(request),
        "messages": _canonical_messages(request),
        "tools": _canonical_tools(request),
        "params": {
            field: getattr(request, field, None)
            for field in _SEMANTIC_FIELDS
            if getattr(request, field, None) is not None
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_hex(blob)


def semantic_scope(
    request: ChatCompletionRequest, *, tenant_id: str, model: str
) -> dict[str, str]:
    """The equality-filtered scope a semantic lookup is confined to."""
    return {
        "tenant_id": tenant_id,
        "model": model,
        "system_hash": system_hash(request),
    }


def semantic_text(request: ChatCompletionRequest) -> str:
    """What gets embedded: the conversation without the system prompt.

    The system prompt is an equality filter instead of part of the embedding,
    so a long shared preamble cannot drown out the part that actually differs.
    """
    return request.conversation_text().strip()
