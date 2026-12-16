"""The evaluation gate: assertions, metrics and regression detection."""

from __future__ import annotations

from typing import Any

import pytest

from modelgate.db.models import Dataset, DatasetItem, Prompt
from modelgate.evaluation.assertions import evaluate_assertion, validate_schema
from modelgate.evaluation.gates import GateConfig, evaluate_gates
from modelgate.evaluation.judge import Judge, _parse_verdict
from modelgate.evaluation.runner import EvalError, EvalRunner, RunMetrics, Target
from modelgate.schemas.openai import (
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    FunctionCall,
    ToolCall,
    Usage,
)
from tests.conftest import fake_model

pytestmark = pytest.mark.integration


def _response(content: str | None = None, tool: str | None = None) -> ChatCompletionResponse:
    message = ChoiceMessage(content=content)
    if tool:
        message = ChoiceMessage(
            content=None,
            tool_calls=[
                ToolCall(id="c1", function=FunctionCall(name=tool, arguments="{}"))
            ],
        )
    return ChatCompletionResponse(
        model="m",
        choices=[Choice(index=0, message=message)],
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _check(spec: dict[str, Any], response, *, latency_ms: int = 10, cost_micros: int = 10):
    return evaluate_assertion(spec, response, latency_ms=latency_ms, cost_micros=cost_micros)


# --------------------------------------------------------------------------
# assertions
# --------------------------------------------------------------------------
def test_string_assertions() -> None:
    response = _response("The capital of France is Paris.")
    assert _check({"type": "contains", "value": "Paris"}, response).passed
    assert _check(
        {"type": "contains", "value": "paris", "ignore_case": True}, response
    ).passed
    assert not _check({"type": "contains", "value": "Berlin"}, response).passed
    assert _check({"type": "not_contains", "value": "Berlin"}, response).passed
    assert _check({"type": "regex", "value": r"Paris\.$"}, response).passed
    assert _check({"type": "max_length", "value": 100}, response).passed
    assert not _check({"type": "min_length", "value": 500}, response).passed


def test_equals_trims_and_can_ignore_case() -> None:
    response = _response("  Paris  ")
    assert _check({"type": "equals", "value": "Paris"}, response).passed
    assert _check({"type": "equals", "value": "paris", "ignore_case": True}, response).passed
    assert not _check({"type": "equals", "value": "paris"}, response).passed


def test_json_assertions() -> None:
    response = _response('{"city": "Tokyo", "meta": {"ok": true}, "tags": ["a", "b"]}')
    assert _check({"type": "is_json"}, response).passed
    assert _check({"type": "json_path", "path": "city", "value": "Tokyo"}, response).passed
    assert _check({"type": "json_path", "path": "meta.ok", "value": True}, response).passed
    assert _check({"type": "json_path", "path": "tags.1", "value": "b"}, response).passed
    assert not _check({"type": "json_path", "path": "nope", "value": 1}, response).passed

    prose = _response("Sure! Here is the JSON you asked for.")
    assert not _check({"type": "is_json"}, prose).passed
    failure = _check({"type": "json_path", "path": "city", "value": "Tokyo"}, prose)
    assert not failure.passed
    assert "not JSON" in failure.detail


def test_tool_assertions() -> None:
    with_tool = _response(tool="get_weather")
    assert _check({"type": "tool_called", "value": "get_weather"}, with_tool).passed
    assert not _check({"type": "no_tool_calls"}, with_tool).passed
    assert _check({"type": "no_tool_calls"}, _response("plain text")).passed


def test_budget_assertions() -> None:
    response = _response("ok")
    assert _check({"type": "max_latency_ms", "value": 50}, response, latency_ms=20).passed
    assert not _check({"type": "max_latency_ms", "value": 10}, response, latency_ms=20).passed
    assert _check({"type": "max_cost_micros", "value": 50}, response, cost_micros=20).passed
    assert not _check({"type": "max_cost_micros", "value": 5}, response, cost_micros=20).passed


def test_unknown_assertion_type_fails_loudly() -> None:
    result = _check({"type": "vibes"}, _response("ok"))
    assert not result.passed
    assert "unknown assertion type" in result.detail


def test_schema_validation() -> None:
    schema = {
        "type": "object",
        "required": ["city", "country"],
        "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
        "additionalProperties": False,
    }
    assert validate_schema(_response('{"city":"Tokyo","country":"Japan"}'), schema).passed

    missing = validate_schema(_response('{"city":"Tokyo"}'), schema)
    assert not missing.passed
    assert "country" in missing.detail

    extra = validate_schema(
        _response('{"city":"Tokyo","country":"Japan","x":1}'), schema
    )
    assert not extra.passed

    wrong_type = validate_schema(_response('{"city":1,"country":"Japan"}'), schema)
    assert not wrong_type.passed

    not_json = validate_schema(_response("Tokyo, Japan"), schema)
    assert not not_json.passed
    assert "not JSON" in not_json.detail


# --------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------
def _metrics(**kwargs: Any) -> RunMetrics:
    base = {
        "items": 10,
        "passed": 9,
        "errors": 0,
        "pass_rate": 0.9,
        "total_cost_micros": 1000,
        "avg_cost_micros": 100.0,
        "p50_latency_ms": 100,
        "p95_latency_ms": 200,
        "avg_judge_score": None,
    }
    base.update(kwargs)
    return RunMetrics(**base)  # type: ignore[arg-type]


def test_quality_regression_is_caught() -> None:
    report = evaluate_gates(
        _metrics(pass_rate=0.7, passed=7), _metrics(pass_rate=0.9), GateConfig()
    )
    assert not report.passed
    assert [f.gate for f in report.failures] == ["quality_regression"]
    assert "0.900 to 0.700" in report.failures[0].detail


def test_quality_tolerance_permits_small_drops() -> None:
    report = evaluate_gates(
        _metrics(pass_rate=0.88),
        _metrics(pass_rate=0.90),
        GateConfig(max_pass_rate_drop=0.05),
    )
    assert report.passed


def test_cost_regression_is_caught() -> None:
    report = evaluate_gates(
        _metrics(avg_cost_micros=200.0),
        _metrics(avg_cost_micros=100.0),
        GateConfig(max_cost_increase=0.10),
    )
    assert not report.passed
    assert any(f.gate == "cost_regression" for f in report.failures)
    assert "100.0%" in next(f for f in report.failures if f.gate == "cost_regression").detail


def test_cost_within_tolerance_passes() -> None:
    report = evaluate_gates(
        _metrics(avg_cost_micros=105.0),
        _metrics(avg_cost_micros=100.0),
        GateConfig(max_cost_increase=0.10),
    )
    assert report.passed


def test_latency_regression_is_caught() -> None:
    report = evaluate_gates(
        _metrics(p95_latency_ms=400),
        _metrics(p95_latency_ms=200),
        GateConfig(max_latency_increase=0.25),
    )
    assert any(f.gate == "latency_regression" for f in report.failures)


def test_absolute_gates_work_without_a_baseline() -> None:
    report = evaluate_gates(_metrics(pass_rate=0.5), None, GateConfig(min_pass_rate=0.9))
    assert not report.passed
    assert report.failures[0].gate == "min_pass_rate"
    assert report.failures[0].baseline is None


def test_errors_fail_the_build_by_default() -> None:
    assert not evaluate_gates(_metrics(errors=1), None, GateConfig()).passed
    assert evaluate_gates(_metrics(errors=1), None, GateConfig(allow_errors=True)).passed


def test_judge_gate_requires_judge_scores() -> None:
    report = evaluate_gates(
        _metrics(avg_judge_score=None), None, GateConfig(min_judge_score=0.8)
    )
    assert not report.passed
    assert "did you pass --judge" in report.failures[0].detail

    assert evaluate_gates(
        _metrics(avg_judge_score=0.85), None, GateConfig(min_judge_score=0.8)
    ).passed


def test_multiple_gates_all_report() -> None:
    report = evaluate_gates(
        _metrics(pass_rate=0.4, avg_cost_micros=500.0, p95_latency_ms=900),
        _metrics(),
        GateConfig(min_pass_rate=0.9),
    )
    gates = {f.gate for f in report.failures}
    assert gates == {
        "min_pass_rate",
        "quality_regression",
        "cost_regression",
        "latency_regression",
    }


def test_clean_run_passes_every_gate() -> None:
    report = evaluate_gates(
        _metrics(pass_rate=0.95, avg_cost_micros=90.0, p95_latency_ms=180),
        _metrics(),
        GateConfig(min_pass_rate=0.9, max_avg_cost_micros=100, max_p95_latency_ms=200),
    )
    assert report.passed
    assert report.failures == []


# --------------------------------------------------------------------------
# judge parsing
# --------------------------------------------------------------------------
def test_judge_verdict_parsing_is_tolerant() -> None:
    assert _parse_verdict('{"score": 0.8, "reason": "good"}') == (0.8, "good")
    score, _ = _parse_verdict('Sure!\n```json\n{"score": 1.0, "reason": "ok"}\n```')
    assert score == 1.0
    assert _parse_verdict("0.6")[0] == 0.6
    assert _parse_verdict("total nonsense")[0] == 0.0
    assert _parse_verdict('{"score": 5.0}')[0] == 1.0, "scores are clamped"


# --------------------------------------------------------------------------
# the runner, end to end
# --------------------------------------------------------------------------
@pytest.fixture
def providers_config() -> dict[str, Any]:
    """A deliberate quality ladder: `good` knows the answers, `bad` does not."""
    return {
        "providers": [
            {
                "name": "good",
                "type": "fake",
                "options": {
                    "behavior": {
                        "mode": "canned",
                        "canned": "Paris",
                        "responses": [{"match": "capital of france", "content": "Paris"}],
                    },
                    "fault": {"latency_ms": 1, "ttft_ms": 1},
                },
                "models": [fake_model("good", input_price=0.1, output_price=0.3)],
            },
            {
                "name": "bad",
                "type": "fake",
                "options": {
                    "behavior": {"mode": "canned", "canned": "I am not sure."},
                    "fault": {"latency_ms": 1, "ttft_ms": 1},
                },
                "models": [fake_model("bad", input_price=0.1, output_price=0.3)],
            },
            {
                "name": "pricey",
                "type": "fake",
                "options": {
                    "behavior": {
                        "mode": "canned",
                        "canned": "Paris",
                        "responses": [{"match": "capital of france", "content": "Paris"}],
                    },
                    "fault": {"latency_ms": 1, "ttft_ms": 1},
                },
                "models": [fake_model("pricey", input_price=10.0, output_price=30.0)],
            },
        ],
        "virtual_models": {"auto": {}},
    }


async def _seed_dataset(sessionmaker_, name: str = "qa") -> None:
    async with sessionmaker_() as s:
        dataset = Dataset(name=name, version=1, description="test")
        s.add(dataset)
        await s.flush()
        s.add_all(
            [
                DatasetItem(
                    dataset_id=dataset.id,
                    key="capital",
                    messages=[{"role": "user", "content": "What is the capital of France?"}],
                    expected={"answer": "Paris"},
                    assertions=[
                        {"type": "contains", "value": "Paris"},
                        {"type": "not_contains", "value": "not sure", "ignore_case": True},
                    ],
                ),
                DatasetItem(
                    dataset_id=dataset.id,
                    key="capital-again",
                    messages=[{"role": "user", "content": "Remind me: capital of France?"}],
                    expected={"answer": "Paris"},
                    assertions=[{"type": "contains", "value": "Paris"}],
                ),
            ]
        )
        await s.commit()


async def test_runner_measures_a_good_model(registry, sessionmaker_, session) -> None:
    await _seed_dataset(sessionmaker_)
    from modelgate.evaluation.runner import load_dataset

    _, items = await load_dataset(session, "qa", None)
    result = await EvalRunner(registry).run(session, Target(model="good"), items)

    assert result.metrics.items == 2
    assert result.metrics.pass_rate == 1.0
    assert result.metrics.errors == 0
    assert result.metrics.total_cost_micros > 0
    assert all(item.passed for item in result.items)


async def test_runner_detects_a_bad_model(registry, sessionmaker_, session) -> None:
    await _seed_dataset(sessionmaker_)
    from modelgate.evaluation.runner import load_dataset

    _, items = await load_dataset(session, "qa", None)
    result = await EvalRunner(registry).run(session, Target(model="bad"), items)

    assert result.metrics.pass_rate == 0.0
    failed = result.items[0]
    assert not failed.passed
    assert any("Paris" in a["detail"] for a in failed.assertions)


async def test_candidate_vs_baseline_catches_a_cost_regression(
    registry, sessionmaker_, session
) -> None:
    await _seed_dataset(sessionmaker_)
    from modelgate.evaluation.runner import load_dataset

    _, items = await load_dataset(session, "qa", None)
    runner = EvalRunner(registry)
    cheap = await runner.run(session, Target(model="good"), items)
    expensive = await runner.run(session, Target(model="pricey"), items)

    # Both answer correctly, so quality is unchanged - only price moved.
    assert cheap.metrics.pass_rate == expensive.metrics.pass_rate == 1.0
    report = evaluate_gates(expensive.metrics, cheap.metrics, GateConfig())
    assert not report.passed
    assert [f.gate for f in report.failures] == ["cost_regression"]


async def test_versioned_prompt_is_applied(registry, sessionmaker_, session) -> None:
    await _seed_dataset(sessionmaker_)
    async with sessionmaker_() as s:
        s.add(Prompt(name="terse", version=1, template="Answer in one word."))
        await s.commit()

    from modelgate.evaluation.runner import load_dataset

    _, items = await load_dataset(session, "qa", None)
    runner = EvalRunner(registry)
    plain = await runner.run(session, Target(model="good"), items)
    prompted = await runner.run(
        session, Target(model="good", prompt="terse", prompt_version=1), items
    )
    # The prompt adds input tokens, so the same answers cost more.
    assert prompted.metrics.total_cost_micros > plain.metrics.total_cost_micros


async def test_missing_dataset_is_an_operator_error(registry, session) -> None:
    with pytest.raises(EvalError, match="dataset not found"):
        from modelgate.evaluation.runner import load_dataset

        await load_dataset(session, "nope", None)


async def test_unknown_model_lists_the_catalogue(registry, sessionmaker_, session) -> None:
    await _seed_dataset(sessionmaker_)
    from modelgate.evaluation.runner import load_dataset

    _, items = await load_dataset(session, "qa", None)
    with pytest.raises(EvalError, match="not in the provider catalogue"):
        await EvalRunner(registry).run(session, Target(model="ghost"), items)


async def test_judge_scores_are_recorded(registry, sessionmaker_, session) -> None:
    await _seed_dataset(sessionmaker_)
    from modelgate.evaluation.runner import load_dataset

    _, items = await load_dataset(session, "qa", None)
    # The fake "good" provider replies "Paris", which is not JSON, so the judge
    # falls back to its tolerant parser and yields 0.0 - the point here is that
    # a score is produced and averaged at all.
    judge = Judge(registry, "good")
    result = await EvalRunner(registry, judge=judge).run(session, Target(model="good"), items)
    assert result.metrics.avg_judge_score is not None
    assert all(item.judge_score is not None for item in result.items)


async def test_judge_rejects_an_unknown_model(registry) -> None:
    with pytest.raises(ValueError, match="not in the provider catalogue"):
        Judge(registry, "ghost")
