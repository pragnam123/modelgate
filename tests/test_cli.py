"""The `modelgate` command line, including the eval gate's exit codes.

CI blocks a change by reading the process exit status, so the status codes
are part of the contract and are asserted directly: 0 pass, 1 regression,
2 operator error.

Typer commands call asyncio.run internally, so each invocation runs in a
worker thread where no event loop is already running.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from modelgate.cli.main import app
from modelgate.settings import get_settings
from tests.conftest import fake_model

pytestmark = pytest.mark.integration

runner = CliRunner()


@pytest.fixture
def providers_config() -> dict[str, Any]:
    """`good` answers correctly and cheaply; `bad` does not; `pricey` does but costs more."""
    answers = [{"match": "capital of france", "content": "Paris"}]
    return {
        "providers": [
            {
                "name": "good",
                "type": "fake",
                "options": {
                    "behavior": {"mode": "canned", "canned": "Paris", "responses": answers},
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
                    "behavior": {"mode": "canned", "canned": "Paris", "responses": answers},
                    "fault": {"latency_ms": 1, "ttft_ms": 1},
                },
                "models": [fake_model("pricey", input_price=20.0, output_price=60.0)],
            },
        ],
        "virtual_models": {"auto": {}},
    }


@pytest.fixture
def cli(settings, engine, monkeypatch):
    """Point the CLI's own settings at the per-test database and catalogue."""
    monkeypatch.setenv("MODELGATE_DATABASE_URL", settings.database_url)
    monkeypatch.setenv("MODELGATE_REDIS_URL", settings.redis_url)
    monkeypatch.setenv("MODELGATE_PROVIDERS_FILE", str(settings.providers_file))
    monkeypatch.setenv("MODELGATE_ROUTING_FILE", str(settings.routing_file))
    monkeypatch.setenv("COLUMNS", "200")
    get_settings.cache_clear()

    async def invoke(*args: str):
        # The command calls asyncio.run, so it needs a thread without a loop.
        return await asyncio.to_thread(runner.invoke, app, list(args))

    yield invoke
    get_settings.cache_clear()


def _dataset_file(tmp_path: Path, name: str = "cli-qa") -> Path:
    path = tmp_path / "dataset.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": name,
                "description": "cli test",
                "items": [
                    {
                        "key": "capital",
                        "input": "What is the capital of France?",
                        "expected": {"answer": "Paris"},
                        "assertions": [
                            {"type": "contains", "value": "Paris"},
                            {"type": "not_contains", "value": "not sure",
                             "ignore_case": True},
                        ],
                    },
                    {
                        "key": "capital-2",
                        "input": "Again: the capital of France?",
                        "assertions": [{"type": "contains", "value": "Paris"}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------
# config and catalogue
# --------------------------------------------------------------------------
async def test_config_check_prints_the_catalogue(cli) -> None:
    result = await cli("config-check")
    assert result.exit_code == 0
    assert "good" in result.stdout
    assert "pricey" in result.stdout
    assert "default task" in result.stdout


async def test_config_check_fails_on_a_broken_catalogue(cli, tmp_path, monkeypatch) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("providers: []\n", encoding="utf-8")
    monkeypatch.setenv("MODELGATE_PROVIDERS_FILE", str(broken))
    get_settings.cache_clear()
    result = await cli("config-check")
    assert result.exit_code == 1
    assert "invalid" in result.output


# --------------------------------------------------------------------------
# prompts and datasets
# --------------------------------------------------------------------------
async def test_datasets_and_prompts_are_versioned(cli, tmp_path) -> None:
    dataset = _dataset_file(tmp_path)
    first = await cli("datasets", "add", str(dataset))
    assert first.exit_code == 0
    assert "cli-qa@1" in first.stdout

    second = await cli("datasets", "add", str(dataset))
    assert second.exit_code == 0
    assert "cli-qa@2" in second.stdout, "re-adding must create a new version, not overwrite"

    listed = await cli("datasets", "list")
    assert "cli-qa" in listed.stdout

    template = tmp_path / "p.txt"
    template.write_text("Answer in one word.", encoding="utf-8")
    prompt = await cli("prompts", "add", "terse", str(template))
    assert prompt.exit_code == 0
    assert "terse@1" in prompt.stdout
    assert "terse@2" in (await cli("prompts", "add", "terse", str(template))).stdout
    assert "terse" in (await cli("prompts", "list")).stdout


async def test_dataset_without_a_name_is_rejected(cli, tmp_path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"items": [{"input": "x"}]}), encoding="utf-8")
    result = await cli("datasets", "add", str(bad))
    assert result.exit_code == 1
    assert "name" in result.output


# --------------------------------------------------------------------------
# tenants and keys
# --------------------------------------------------------------------------
async def test_create_tenant_and_key(cli) -> None:
    assert (await cli("create-tenant", "clico")).exit_code == 0
    result = await cli("create-key", "clico", "--budget-usd", "5")
    assert result.exit_code == 0
    assert "mg_" in result.stdout


async def test_create_key_for_unknown_tenant_fails(cli) -> None:
    result = await cli("create-key", "ghostco")
    assert result.exit_code == 1
    assert "unknown tenant" in result.output


# --------------------------------------------------------------------------
# the eval gate's exit codes
# --------------------------------------------------------------------------
async def test_eval_passes_a_good_candidate(cli, tmp_path) -> None:
    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    result = await cli(
        "eval", "--dataset", "cli-qa", "--candidate", "model=good",
        "--min-pass-rate", "0.9",
    )
    assert result.exit_code == 0, result.output
    assert "PASS" in result.stdout


async def test_eval_blocks_a_quality_regression(cli, tmp_path) -> None:
    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    result = await cli(
        "eval", "--dataset", "cli-qa", "--candidate", "model=bad",
        "--baseline", "model=good",
    )
    assert result.exit_code == 1, "CI must be blocked by a quality regression"
    assert "FAIL" in result.stdout
    assert "quality_regression" in result.stdout


async def test_eval_blocks_a_cost_regression(cli, tmp_path) -> None:
    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    result = await cli(
        "eval", "--dataset", "cli-qa", "--candidate", "model=pricey",
        "--baseline", "model=good",
    )
    assert result.exit_code == 1
    assert "cost_regression" in result.stdout


async def test_eval_tolerance_can_permit_a_known_cost_increase(cli, tmp_path) -> None:
    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    result = await cli(
        "eval", "--dataset", "cli-qa", "--candidate", "model=pricey",
        "--baseline", "model=good", "--max-cost-increase", "250",
        "--max-latency-increase", "100",
    )
    assert result.exit_code == 0, result.output


async def test_eval_absolute_gate_blocks_a_weak_model(cli, tmp_path) -> None:
    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    result = await cli(
        "eval", "--dataset", "cli-qa", "--candidate", "model=bad",
        "--min-pass-rate", "0.8",
    )
    assert result.exit_code == 1
    assert "min_pass_rate" in result.stdout


async def test_eval_reports_an_unknown_dataset_as_an_operator_error(cli) -> None:
    result = await cli("eval", "--dataset", "missing", "--candidate", "model=good")
    assert result.exit_code == 2, "a config mistake is distinct from a regression"
    assert "dataset not found" in result.output


async def test_eval_rejects_a_malformed_candidate(cli, tmp_path) -> None:
    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    result = await cli("eval", "--dataset", "cli-qa", "--candidate", "prompt=only")
    assert result.exit_code != 0
    assert "model=" in result.output


async def test_eval_writes_a_machine_readable_report(cli, tmp_path) -> None:
    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    report = tmp_path / "report.json"
    result = await cli(
        "eval", "--dataset", "cli-qa", "--candidate", "model=bad",
        "--baseline", "model=good", "--json", str(report),
    )
    assert result.exit_code == 1
    payload = json.loads(report.read_text())
    assert payload["passed"] is False
    assert payload["metrics"]["candidate"]["pass_rate"] == 0.0
    assert payload["metrics"]["baseline"]["pass_rate"] == 1.0
    assert payload["gates"]["failures"][0]["gate"] == "quality_regression"
    assert payload["gate_config"]["max_cost_increase"] == 0.10


async def test_eval_runs_are_recorded_for_the_dashboard(cli, tmp_path, sessionmaker_) -> None:
    from sqlalchemy import select

    from modelgate.db.models import EvalRun

    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    await cli("eval", "--dataset", "cli-qa", "--candidate", "model=good")

    async with sessionmaker_() as session:
        runs = (await session.execute(select(EvalRun))).scalars().all()
    assert len(runs) == 1
    assert runs[0].dataset_name == "cli-qa"
    assert runs[0].passed is True
    assert runs[0].metrics["candidate"]["items"] == 2


async def test_eval_can_skip_recording(cli, tmp_path, sessionmaker_) -> None:
    from sqlalchemy import select

    from modelgate.db.models import EvalRun

    await cli("datasets", "add", str(_dataset_file(tmp_path)))
    await cli("eval", "--dataset", "cli-qa", "--candidate", "model=good", "--no-save")
    async with sessionmaker_() as session:
        assert (await session.execute(select(EvalRun))).scalars().all() == []
