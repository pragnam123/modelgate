"""Prompt redaction.

Prompts are the most sensitive thing passing through a gateway, so the default
is to store a hash, a length and nothing else. Turning redaction off is an
explicit operator decision (MODELGATE_REDACT_PROMPTS=false) and even then only
a bounded preview is persisted.
"""

from __future__ import annotations

from dataclasses import dataclass

from modelgate.cache.keys import sha256_hex
from modelgate.schemas.openai import ChatCompletionRequest


@dataclass(slots=True)
class RedactedPrompt:
    redacted: bool
    prompt_hash: str
    prompt_chars: int
    preview: str | None


def redact_prompt(
    request: ChatCompletionRequest, *, redact: bool, preview_chars: int
) -> RedactedPrompt:
    text = request.all_text()
    digest = sha256_hex(text)
    if redact:
        return RedactedPrompt(
            redacted=True, prompt_hash=digest, prompt_chars=len(text), preview=None
        )
    preview = text[:preview_chars]
    if len(text) > preview_chars:
        preview += f"... [{len(text) - preview_chars} more chars]"
    return RedactedPrompt(
        redacted=False, prompt_hash=digest, prompt_chars=len(text), preview=preview
    )
