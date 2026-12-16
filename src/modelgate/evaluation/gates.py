"""Regression gates.

A gate turns measurements into a build verdict. Two kinds:

  absolute  - "pass rate must be at least 0.9", independent of history.
  relative  - "no more than 10% more expensive than the baseline".

Relative gates are what make this useful in CI: they catch the case where a
change is individually defensible on every item but collectively a regression.
Tolerances exist because latency measured on CI runners is noisy; setting them
to zero makes the gate flap, not strict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from modelgate.evaluation.runner import RunMetrics


@dataclass(slots=True)
class GateConfig:
    # absolute
    min_pass_rate: float | None = None
    max_avg_cost_micros: float | None = None
    max_p95_latency_ms: int | None = None
    min_judge_score: float | None = None
    # relative to baseline (fractions, so 0.10 == "10% worse is tolerated")
    max_pass_rate_drop: float = 0.0
    max_cost_increase: float = 0.10
    max_latency_increase: float = 0.25
    allow_errors: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GateFailure:
    gate: str
    detail: str
    candidate: float
    baseline: float | None = None
    threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GateReport:
    passed: bool
    failures: list[GateFailure] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failures": [f.to_dict() for f in self.failures],
            "checked": self.checked,
        }


def evaluate_gates(
    candidate: RunMetrics, baseline: RunMetrics | None, config: GateConfig
) -> GateReport:
    failures: list[GateFailure] = []
    checked: list[str] = []

    if not config.allow_errors and candidate.errors > 0:
        checked.append("errors")
        failures.append(
            GateFailure(
                gate="errors",
                detail=f"{candidate.errors} of {candidate.items} items errored",
                candidate=float(candidate.errors),
                threshold=0.0,
            )
        )

    if config.min_pass_rate is not None:
        checked.append("min_pass_rate")
        if candidate.pass_rate < config.min_pass_rate:
            failures.append(
                GateFailure(
                    gate="min_pass_rate",
                    detail=f"pass rate {candidate.pass_rate:.3f} below required "
                           f"{config.min_pass_rate:.3f}",
                    candidate=candidate.pass_rate,
                    threshold=config.min_pass_rate,
                )
            )

    if config.max_avg_cost_micros is not None:
        checked.append("max_avg_cost_micros")
        if candidate.avg_cost_micros > config.max_avg_cost_micros:
            failures.append(
                GateFailure(
                    gate="max_avg_cost_micros",
                    detail=f"average cost {candidate.avg_cost_micros:.1f} exceeds cap "
                           f"{config.max_avg_cost_micros:.1f} micro-USD",
                    candidate=candidate.avg_cost_micros,
                    threshold=config.max_avg_cost_micros,
                )
            )

    if config.max_p95_latency_ms is not None:
        checked.append("max_p95_latency_ms")
        if candidate.p95_latency_ms > config.max_p95_latency_ms:
            failures.append(
                GateFailure(
                    gate="max_p95_latency_ms",
                    detail=f"p95 latency {candidate.p95_latency_ms}ms exceeds cap "
                           f"{config.max_p95_latency_ms}ms",
                    candidate=float(candidate.p95_latency_ms),
                    threshold=float(config.max_p95_latency_ms),
                )
            )

    if config.min_judge_score is not None:
        checked.append("min_judge_score")
        score = candidate.avg_judge_score
        if score is None:
            failures.append(
                GateFailure(
                    gate="min_judge_score",
                    detail="judge gate configured but no judge scores were produced "
                           "(did you pass --judge?)",
                    candidate=0.0,
                    threshold=config.min_judge_score,
                )
            )
        elif score < config.min_judge_score:
            failures.append(
                GateFailure(
                    gate="min_judge_score",
                    detail=f"judge score {score:.3f} below required "
                           f"{config.min_judge_score:.3f}",
                    candidate=score,
                    threshold=config.min_judge_score,
                )
            )

    if baseline is not None:
        checked.append("quality_regression")
        allowed = baseline.pass_rate - config.max_pass_rate_drop
        if candidate.pass_rate < allowed - 1e-9:
            failures.append(
                GateFailure(
                    gate="quality_regression",
                    detail=f"pass rate fell from {baseline.pass_rate:.3f} to "
                           f"{candidate.pass_rate:.3f} "
                           f"(tolerance {config.max_pass_rate_drop:.3f})",
                    candidate=candidate.pass_rate,
                    baseline=baseline.pass_rate,
                    threshold=allowed,
                )
            )

        checked.append("cost_regression")
        if baseline.avg_cost_micros > 0:
            cap = baseline.avg_cost_micros * (1 + config.max_cost_increase)
            if candidate.avg_cost_micros > cap + 1e-9:
                change = (
                    candidate.avg_cost_micros / baseline.avg_cost_micros - 1
                ) * 100
                failures.append(
                    GateFailure(
                        gate="cost_regression",
                        detail=f"average cost rose {change:.1f}% "
                               f"({baseline.avg_cost_micros:.1f} -> "
                               f"{candidate.avg_cost_micros:.1f} micro-USD), "
                               f"tolerance {config.max_cost_increase * 100:.0f}%",
                        candidate=candidate.avg_cost_micros,
                        baseline=baseline.avg_cost_micros,
                        threshold=cap,
                    )
                )

        checked.append("latency_regression")
        if baseline.p95_latency_ms > 0:
            cap = baseline.p95_latency_ms * (1 + config.max_latency_increase)
            if candidate.p95_latency_ms > cap:
                change = (
                    candidate.p95_latency_ms / baseline.p95_latency_ms - 1
                ) * 100
                failures.append(
                    GateFailure(
                        gate="latency_regression",
                        detail=f"p95 latency rose {change:.1f}% "
                               f"({baseline.p95_latency_ms} -> "
                               f"{candidate.p95_latency_ms} ms), "
                               f"tolerance {config.max_latency_increase * 100:.0f}%",
                        candidate=float(candidate.p95_latency_ms),
                        baseline=float(baseline.p95_latency_ms),
                        threshold=cap,
                    )
                )

    return GateReport(passed=not failures, failures=failures, checked=checked)
