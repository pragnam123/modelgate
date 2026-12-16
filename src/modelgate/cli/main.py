"""The `modelgate` command line."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.table import Table
from sqlalchemy import select

from modelgate.db.models import Dataset, DatasetItem, EvalRun, Prompt
from modelgate.db.session import create_all, scope_from, standalone_sessionmaker
from modelgate.evaluation.gates import GateConfig, evaluate_gates
from modelgate.evaluation.judge import Judge
from modelgate.evaluation.runner import (
    EvalError,
    EvalRunner,
    RunMetrics,
    Target,
    load_dataset,
)
from modelgate.providers.registry import load_registry
from modelgate.settings import get_settings

app = typer.Typer(
    name="modelgate",
    help="Self-hosted LLM gateway with an evaluation gate.",
    no_args_is_help=True,
    add_completion=False,
)
prompts_app = typer.Typer(help="Versioned prompt templates.", no_args_is_help=True)
datasets_app = typer.Typer(help="Versioned evaluation datasets.", no_args_is_help=True)
db_app = typer.Typer(help="Database schema management.", no_args_is_help=True)
app.add_typer(prompts_app, name="prompts")
app.add_typer(datasets_app, name="datasets")
app.add_typer(db_app, name="db")

console = Console()
err_console = Console(stderr=True)


def _run(coro):
    return asyncio.run(coro)


def _parse_target(spec: str, task: str | None) -> Target:
    """Parse `model=X[,prompt=Y[,version=N]]` or a bare model alias."""
    if "=" not in spec:
        return Target(model=spec, task=task)
    fields: dict[str, str] = {}
    for chunk in spec.split(","):
        if "=" not in chunk:
            raise typer.BadParameter(f"malformed target component: {chunk!r}")
        key, value = chunk.split("=", 1)
        fields[key.strip()] = value.strip()
    unknown = set(fields) - {"model", "prompt", "version", "temperature"}
    if unknown:
        raise typer.BadParameter(f"unknown target field(s): {sorted(unknown)}")
    if "model" not in fields:
        raise typer.BadParameter("target must include model=<alias>")
    return Target(
        model=fields["model"],
        prompt=fields.get("prompt"),
        prompt_version=int(fields["version"]) if "version" in fields else None,
        task=task,
        temperature=float(fields.get("temperature", 0.0)),
    )


# --------------------------------------------------------------------------
# serve
# --------------------------------------------------------------------------
@app.command()
def serve(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False,
    workers: int = 1,
) -> None:
    """Run the gateway with uvicorn."""
    import uvicorn

    uvicorn.run(
        "modelgate.main:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,
        log_level="info",
    )


@app.command()
def config_check() -> None:
    """Validate providers.yaml and routing.yaml, then print the catalogue."""
    settings = get_settings()
    try:
        registry = load_registry(settings.providers_file)
    except Exception as exc:
        err_console.print(f"[red]providers config invalid:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    from modelgate.routing.config import load_routing_config

    try:
        routing = load_routing_config(settings.routing_file)
    except Exception as exc:
        err_console.print(f"[red]routing config invalid:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Provider catalogue", header_style="bold")
    for column in ("provider", "model", "alias", "ctx", "in $/Mtok", "out $/Mtok",
                   "quality", "latency", "features"):
        table.add_column(column, justify="right" if column not in
                         ("provider", "model", "alias", "features") else "left")
    for model in registry.models:
        table.add_row(
            model.provider, model.name, model.alias, f"{model.context_window:,}",
            f"{model.input_price_per_mtok:g}", f"{model.output_price_per_mtok:g}",
            f"{model.quality:.2f}", f"{model.typical_latency_ms}ms",
            ",".join(sorted(model.features)),
        )
    console.print(table)
    console.print(
        f"virtual models: {', '.join(registry.virtual) or 'none'} | "
        f"tasks: {', '.join(routing.tasks) or 'none'} | "
        f"default task: {routing.default_task}"
    )


# --------------------------------------------------------------------------
# db
# --------------------------------------------------------------------------
@db_app.command("init")
def db_init() -> None:
    """Create the schema directly from the models (dev shortcut for Alembic)."""

    async def go() -> None:
        from sqlalchemy.ext.asyncio import create_async_engine

        engine = create_async_engine(get_settings().database_url)
        try:
            await create_all(engine)
        finally:
            await engine.dispose()

    _run(go())
    console.print("[green]schema created[/green]")


@db_app.command("upgrade")
def db_upgrade(revision: str = "head") -> None:
    """Run Alembic migrations."""
    from alembic import command
    from alembic.config import Config

    root = Path(__file__).resolve().parents[3]
    config = Config(str(root / "alembic.ini"))
    command.upgrade(config, revision)


# --------------------------------------------------------------------------
# tenants and keys
# --------------------------------------------------------------------------
@app.command("create-tenant")
def create_tenant(slug: str, name: str | None = None) -> None:
    """Create a tenant."""
    from modelgate.db.models import Tenant

    async def go() -> None:
        async with standalone_sessionmaker(get_settings()) as maker, scope_from(maker) as session:
            session.add(Tenant(slug=slug, name=name or slug))
        console.print(f"[green]tenant created:[/green] {slug}")

    _run(go())


@app.command("create-key")
def create_key(
    tenant: str,
    name: str = "default",
    budget_usd: Annotated[float | None, typer.Option(help="Monthly cap in USD")] = None,
) -> None:
    """Issue an API key. The plaintext is printed once and never stored."""
    from modelgate.api.security import generate_api_key
    from modelgate.db.models import ApiKey, Budget, Tenant

    async def go() -> None:
        async with standalone_sessionmaker(get_settings()) as maker, scope_from(maker) as session:
            row = (
                await session.execute(select(Tenant).where(Tenant.slug == tenant))
            ).scalar_one_or_none()
            if row is None:
                err_console.print(f"[red]unknown tenant:[/red] {tenant}")
                raise typer.Exit(code=1)
            plaintext, key_hash, prefix = generate_api_key()
            session.add(
                ApiKey(tenant_id=row.id, key_hash=key_hash, key_prefix=prefix, name=name)
            )
            if budget_usd is not None:
                existing = (
                    await session.execute(
                        select(Budget).where(
                            Budget.tenant_id == row.id, Budget.period == "monthly"
                        )
                    )
                ).scalar_one_or_none()
                limit = round(budget_usd * 1_000_000)
                if existing:
                    existing.limit_micros = limit
                else:
                    session.add(
                        Budget(tenant_id=row.id, period="monthly", limit_micros=limit)
                    )
        console.print(f"[green]API key for {tenant}[/green] (shown once):")
        console.print(f"  {plaintext}")

    _run(go())


# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------
@prompts_app.command("add")
def prompts_add(
    name: str,
    template_file: Annotated[Path, typer.Argument(help="File containing the template")],
    description: str = "",
) -> None:
    """Add a prompt as the next version of `name`. Versions are immutable."""

    async def go() -> None:
        template = template_file.read_text(encoding="utf-8")
        async with standalone_sessionmaker(get_settings()) as maker, scope_from(maker) as session:
            latest = (
                await session.execute(
                    select(Prompt.version)
                    .where(Prompt.name == name)
                    .order_by(Prompt.version.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            version = (latest or 0) + 1
            session.add(
                Prompt(
                    name=name,
                    version=version,
                    template=template,
                    description=description,
                )
            )
        console.print(f"[green]prompt saved:[/green] {name}@{version}")

    _run(go())


@prompts_app.command("list")
def prompts_list() -> None:
    """List prompt versions."""

    async def go() -> None:
        async with standalone_sessionmaker(get_settings()) as maker, scope_from(maker) as session:
            rows = (
                (
                    await session.execute(
                        select(Prompt).order_by(Prompt.name, Prompt.version)
                    )
                )
                .scalars()
                .all()
            )
        table = Table(header_style="bold")
        table.add_column("name")
        table.add_column("version", justify="right")
        table.add_column("chars", justify="right")
        table.add_column("description")
        for row in rows:
            table.add_row(row.name, str(row.version), str(len(row.template)), row.description)
        console.print(table if rows else "[dim]no prompts[/dim]")

    _run(go())


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------
@datasets_app.command("add")
def datasets_add(
    file: Annotated[Path, typer.Argument(help="YAML or JSON dataset file")],
) -> None:
    """Load a dataset file as the next version of its declared name."""

    async def go() -> None:
        raw = yaml.safe_load(file.read_text(encoding="utf-8"))
        name = raw.get("name")
        if not name:
            err_console.print("[red]dataset file must declare a top-level 'name'[/red]")
            raise typer.Exit(code=1)
        items = raw.get("items") or []
        if not items:
            err_console.print("[red]dataset file has no items[/red]")
            raise typer.Exit(code=1)

        async with standalone_sessionmaker(get_settings()) as maker, scope_from(maker) as session:
            latest = (
                await session.execute(
                    select(Dataset.version)
                    .where(Dataset.name == name)
                    .order_by(Dataset.version.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            version = (latest or 0) + 1
            dataset = Dataset(
                name=name, version=version, description=raw.get("description", "")
            )
            session.add(dataset)
            await session.flush()
            for index, item in enumerate(items):
                messages = item.get("messages")
                if not messages and "input" in item:
                    messages = [{"role": "user", "content": item["input"]}]
                if not messages:
                    err_console.print(
                        f"[red]item {index} has neither 'messages' nor 'input'[/red]"
                    )
                    raise typer.Exit(code=1)
                session.add(
                    DatasetItem(
                        dataset_id=dataset.id,
                        key=str(item.get("key", f"item-{index:03d}")),
                        messages=messages,
                        expected=item.get("expected"),
                        assertions=item.get("assertions") or [],
                        json_schema=item.get("json_schema"),
                    )
                )
        console.print(f"[green]dataset saved:[/green] {name}@{version} ({len(items)} items)")

    _run(go())


@datasets_app.command("list")
def datasets_list() -> None:
    """List dataset versions."""

    async def go() -> None:
        async with standalone_sessionmaker(get_settings()) as maker, scope_from(maker) as session:
            rows = (
                (
                    await session.execute(
                        select(Dataset).order_by(Dataset.name, Dataset.version)
                    )
                )
                .scalars()
                .all()
            )
            table = Table(header_style="bold")
            table.add_column("name")
            table.add_column("version", justify="right")
            table.add_column("items", justify="right")
            table.add_column("description")
            for row in rows:
                count = (
                    await session.execute(
                        select(DatasetItem).where(DatasetItem.dataset_id == row.id)
                    )
                ).scalars().all()
                table.add_row(row.name, str(row.version), str(len(count)), row.description)
        console.print(table if rows else "[dim]no datasets[/dim]")

    _run(go())


# --------------------------------------------------------------------------
# eval
# --------------------------------------------------------------------------
def _metrics_table(
    candidate: RunMetrics, baseline: RunMetrics | None, labels: tuple[str, str | None]
) -> Table:
    table = Table(title="Evaluation", header_style="bold")
    table.add_column("metric")
    table.add_column(labels[0], justify="right")
    if baseline is not None:
        table.add_column(labels[1] or "baseline", justify="right")
        table.add_column("delta", justify="right")

    def add(label: str, cand: Any, base: Any = None, fmt: str = "{}") -> None:
        row = [label, fmt.format(cand)]
        if baseline is not None:
            row.append(fmt.format(base) if base is not None else "-")
            if isinstance(cand, int | float) and isinstance(base, int | float):
                delta = cand - base
                colour = "green" if delta >= 0 else "red"
                if label in ("avg cost (micro-USD)", "p95 latency (ms)", "errors"):
                    colour = "red" if delta > 0 else "green"
                row.append(f"[{colour}]{delta:+.4g}[/{colour}]")
            else:
                row.append("-")
        table.add_row(*row)

    b = baseline
    add("items", candidate.items, b.items if b else None)
    add("passed", candidate.passed, b.passed if b else None)
    add("pass rate", candidate.pass_rate, b.pass_rate if b else None, "{:.3f}")
    add("errors", candidate.errors, b.errors if b else None)
    add("avg cost (micro-USD)", candidate.avg_cost_micros,
        b.avg_cost_micros if b else None, "{:.2f}")
    add("total cost (micro-USD)", candidate.total_cost_micros,
        b.total_cost_micros if b else None)
    add("p50 latency (ms)", candidate.p50_latency_ms, b.p50_latency_ms if b else None)
    add("p95 latency (ms)", candidate.p95_latency_ms, b.p95_latency_ms if b else None)
    if candidate.avg_judge_score is not None or (b and b.avg_judge_score is not None):
        add("judge score", candidate.avg_judge_score or 0.0,
            (b.avg_judge_score or 0.0) if b else None, "{:.3f}")
    return table


@app.command()
def eval(
    dataset: Annotated[str, typer.Option(help="Dataset as name or name@version")],
    candidate: Annotated[
        str, typer.Option(help="model=<alias>[,prompt=<name>][,version=<n>]")
    ],
    baseline: Annotated[
        str | None, typer.Option(help="Same syntax as --candidate; enables relative gates")
    ] = None,
    task: Annotated[str | None, typer.Option(help="Task tag recorded with the run")] = None,
    judge: Annotated[
        str | None, typer.Option(help="Model alias to use as an LLM judge")
    ] = None,
    min_pass_rate: Annotated[float | None, typer.Option()] = None,
    max_pass_rate_drop: Annotated[float, typer.Option()] = 0.0,
    max_cost_increase: Annotated[float, typer.Option()] = 0.10,
    max_latency_increase: Annotated[float, typer.Option()] = 0.25,
    max_avg_cost_micros: Annotated[float | None, typer.Option()] = None,
    max_p95_latency_ms: Annotated[int | None, typer.Option()] = None,
    min_judge_score: Annotated[float | None, typer.Option()] = None,
    allow_errors: Annotated[bool, typer.Option()] = False,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Write the full report as JSON")
    ] = None,
    save: Annotated[bool, typer.Option(help="Record the run in the database")] = True,
) -> None:
    """Compare a candidate against a baseline and fail the build on regression.

    Exits 1 when any gate fails, so CI blocks the change.
    """
    settings = get_settings()
    name, _, version_text = dataset.partition("@")
    version = int(version_text) if version_text else None

    candidate_target = _parse_target(candidate, task)
    baseline_target = _parse_target(baseline, task) if baseline else None

    async def go() -> int:
        registry = load_registry(settings.providers_file)
        judge_impl = Judge(registry, judge) if judge else None
        runner = EvalRunner(registry, judge=judge_impl)
        started = time.perf_counter()

        async with standalone_sessionmaker(settings) as maker:
            async with scope_from(maker) as session:
                dataset_row, items = await load_dataset(session, name, version)
                console.print(
                    f"[bold]{dataset_row.name}@{dataset_row.version}[/bold] "
                    f"- {len(items)} items"
                )
                dataset_name = dataset_row.name
                dataset_version = dataset_row.version
                candidate_run = await runner.run(session, candidate_target, items)
                baseline_run = (
                    await runner.run(session, baseline_target, items)
                    if baseline_target
                    else None
                )

            duration_ms = int((time.perf_counter() - started) * 1000)
            config = GateConfig(
                min_pass_rate=min_pass_rate,
                max_avg_cost_micros=max_avg_cost_micros,
                max_p95_latency_ms=max_p95_latency_ms,
                min_judge_score=min_judge_score,
                max_pass_rate_drop=max_pass_rate_drop,
                max_cost_increase=max_cost_increase,
                max_latency_increase=max_latency_increase,
                allow_errors=allow_errors,
            )
            report = evaluate_gates(
                candidate_run.metrics,
                baseline_run.metrics if baseline_run else None,
                config,
            )

            console.print(
                _metrics_table(
                    candidate_run.metrics,
                    baseline_run.metrics if baseline_run else None,
                    (
                        candidate_target.label(),
                        baseline_target.label() if baseline_target else None,
                    ),
                )
            )

            failing_items = [i for i in candidate_run.items if not i.passed]
            if failing_items:
                table = Table(title="Failing items", header_style="bold red")
                table.add_column("key")
                table.add_column("why")
                for item in failing_items[:20]:
                    if item.error:
                        why = item.error
                    else:
                        why = "; ".join(
                            f"{a['type']}: {a['detail']}"
                            for a in item.assertions
                            if not a["passed"]
                        )
                    table.add_row(item.key, why[:140])
                console.print(table)

            if report.passed:
                console.print(
                    f"[bold green]PASS[/bold green] - gates checked: "
                    f"{', '.join(report.checked) or 'none'} ({duration_ms}ms)"
                )
            else:
                console.print(
                    f"[bold red]FAIL[/bold red] - {len(report.failures)} gate(s):"
                )
                for failure in report.failures:
                    console.print(f"  [red]x[/red] {failure.gate}: {failure.detail}")

            payload: dict[str, Any] = {
                "dataset": f"{dataset_name}@{dataset_version}",
                "candidate": candidate_target.to_dict(),
                "baseline": baseline_target.to_dict() if baseline_target else None,
                "passed": report.passed,
                "gates": report.to_dict(),
                "gate_config": config.to_dict(),
                "metrics": {
                    "candidate": candidate_run.metrics.to_dict(),
                    "baseline": baseline_run.metrics.to_dict() if baseline_run else None,
                },
                "duration_ms": duration_ms,
            }
            if json_out:
                json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                console.print(f"[dim]report written to {json_out}[/dim]")

            if save:
                async with scope_from(maker) as session:
                    session.add(
                        EvalRun(
                            dataset_name=dataset_name,
                            dataset_version=dataset_version,
                            candidate=candidate_target.to_dict(),
                            baseline=(
                                baseline_target.to_dict() if baseline_target else None
                            ),
                            passed=report.passed,
                            gate_failures=[f.to_dict() for f in report.failures],
                            metrics=payload["metrics"],
                            item_results=[
                                {
                                    "key": i.key,
                                    "passed": i.passed,
                                    "latency_ms": i.latency_ms,
                                    "cost_micros": i.cost_micros,
                                    "judge_score": i.judge_score,
                                    "error": i.error,
                                }
                                for i in candidate_run.items
                            ],
                            duration_ms=duration_ms,
                        )
                    )

        return 0 if report.passed else 1

    try:
        code = _run(go())
    except EvalError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    if code:
        raise typer.Exit(code=code)


def main() -> None:  # pragma: no cover - console-script entry point
    sys.exit(app())


if __name__ == "__main__":  # pragma: no cover
    main()
