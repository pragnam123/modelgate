"""Optional LLM judge.

Off by default. A judge is useful for qualities assertions cannot express
(tone, helpfulness, faithfulness), but it is itself a model: it drifts, costs
money and can be wrong. So its score is advisory unless the operator sets a
`judge` gate explicitly, and the deterministic assertions always run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from modelgate.providers.base import ProviderError
from modelgate.providers.registry import Registry
from modelgate.schemas.openai import ChatCompletionRequest

JUDGE_SYSTEM = (
    "You grade another model's answer. Reply with JSON only, in the form "
    '{"score": <0.0-1.0>, "reason": "<one sentence>"}. '
    "Score 1.0 only if the answer is fully correct and responsive."
)

JUDGE_TEMPLATE = """Question:
{question}

Expected (may be empty if open-ended):
{expected}

Answer to grade:
{answer}
"""


@dataclass(slots=True)
class JudgeVerdict:
    score: float
    reason: str
    cost_micros: int = 0
    error: str | None = None


class Judge:
    def __init__(self, registry: Registry, model_alias: str) -> None:
        self.registry = registry
        candidates = registry.models_for_alias(model_alias)
        if not candidates:
            raise ValueError(
                f"judge model {model_alias!r} is not in the provider catalogue"
            )
        self.model = candidates[0]
        self.provider = registry.provider(self.model.provider)

    async def grade(self, *, question: str, expected: str, answer: str) -> JudgeVerdict:
        request = ChatCompletionRequest(
            model=self.model.alias,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": JUDGE_TEMPLATE.format(
                        question=question, expected=expected or "(none)", answer=answer
                    ),
                },
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        try:
            response = await self.provider.chat(request, self.model)
        except ProviderError as exc:
            return JudgeVerdict(0.0, "judge call failed", error=str(exc))

        cost = self.model.cost_micros(
            response.usage.prompt_tokens, response.usage.completion_tokens
        )
        text = (response.choices[0].message.content or "") if response.choices else ""
        score, reason = _parse_verdict(text)
        return JudgeVerdict(score=score, reason=reason, cost_micros=cost)


def _parse_verdict(text: str) -> tuple[float, str]:
    """Tolerant parse: judges wrap JSON in prose more often than they should."""
    candidate = text.strip()
    block = re.search(r"\{.*\}", candidate, re.DOTALL)
    if block:
        candidate = block.group(0)
    try:
        data = json.loads(candidate)
        # A bare number is valid JSON but not a verdict object, so check the
        # shape before reaching into it.
        if not isinstance(data, dict):
            raise TypeError("judge output is not a JSON object")
        score = float(data.get("score", 0.0))
        return max(0.0, min(1.0, score)), str(data.get("reason", ""))[:300]
    except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
        number = re.search(r"([01](?:\.\d+)?)", text)
        if number:
            return max(0.0, min(1.0, float(number.group(1)))), "parsed score from prose"
        return 0.0, f"unparseable judge output: {text[:120]!r}"
