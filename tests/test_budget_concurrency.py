"""Budgets must hold under concurrency.

The failure this guards against: N requests read the same "spend so far",
each independently concludes there is room, and together exceed the cap.
That bug only appears when the check and the increment are separate steps,
so these tests run many reservations at once and assert the invariant
`spent + reserved <= limit` was never violated.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from redis.asyncio import Redis

from modelgate.budget.budget import BudgetExceeded, BudgetManager, period_key
from modelgate.routing.config import load_routing_config
from modelgate.routing.router import Router
from modelgate.schemas.openai import ChatCompletionRequest
from tests.conftest import chat_body, fake_model

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------
# unit level: the reservation primitive itself
# --------------------------------------------------------------------------
async def test_concurrent_reservations_never_exceed_limit(redis: Redis) -> None:
    """50 simultaneous reservations against room for exactly 10 must admit 10."""
    budgets = BudgetManager(redis)
    estimate = 1_000
    capacity = 10
    limit = estimate * capacity

    results = await asyncio.gather(
        *(
            budgets.reserve("tenant-a", estimate, limit_micros=limit)
            for _ in range(50)
        ),
        return_exceptions=True,
    )

    admitted = [r for r in results if not isinstance(r, Exception)]
    rejected = [r for r in results if isinstance(r, BudgetExceeded)]
    unexpected = [r for r in results if isinstance(r, Exception) and not isinstance(r, BudgetExceeded)]

    assert not unexpected, f"unexpected errors: {unexpected}"
    assert len(admitted) == capacity, (
        f"expected exactly {capacity} admissions, got {len(admitted)}; "
        "reservation is not atomic"
    )
    assert len(rejected) == 50 - capacity

    status = await budgets.status("tenant-a", limit_micros=limit)
    assert status.reserved_micros == limit
    assert status.spent_micros == 0
    assert status.available_micros == 0


async def test_settlement_returns_unused_reservation(redis: Redis) -> None:
    """An over-reservation must be given back, not silently kept as spend."""
    budgets = BudgetManager(redis)
    limit = 10_000
    reservation = await budgets.reserve("tenant-b", 5_000, limit_micros=limit)
    assert reservation is not None

    await budgets.settle(reservation, 1_200)  # actual cost came in far lower

    status = await budgets.status("tenant-b", limit_micros=limit)
    assert status.spent_micros == 1_200
    assert status.reserved_micros == 0
    assert status.available_micros == 8_800


async def test_release_on_failure_frees_the_whole_reservation(redis: Redis) -> None:
    budgets = BudgetManager(redis)
    limit = 10_000
    reservation = await budgets.reserve("tenant-c", 9_000, limit_micros=limit)
    assert reservation is not None
    await budgets.release(reservation)

    status = await budgets.status("tenant-c", limit_micros=limit)
    assert status.spent_micros == 0
    assert status.reserved_micros == 0
    # The whole budget is available again, so a big request now fits.
    assert await budgets.reserve("tenant-c", 9_500, limit_micros=limit) is not None


async def test_settle_is_idempotent(redis: Redis) -> None:
    """A double settle must not double-charge."""
    budgets = BudgetManager(redis)
    reservation = await budgets.reserve("tenant-d", 500, limit_micros=10_000)
    assert reservation is not None
    await budgets.settle(reservation, 400)
    await budgets.settle(reservation, 400)
    await budgets.release(reservation)
    status = await budgets.status("tenant-d", limit_micros=10_000)
    assert status.spent_micros == 400


async def test_unlimited_tenant_needs_no_reservation(redis: Redis) -> None:
    budgets = BudgetManager(redis)
    assert await budgets.reserve("tenant-e", 10**9, limit_micros=None) is None


async def test_spend_counter_reseeds_from_ledger(redis: Redis) -> None:
    """After a Redis flush, settled spend is restored from the durable ledger."""
    budgets = BudgetManager(redis)
    pkey = period_key("monthly")
    assert await budgets.seed_if_missing("tenant-f", pkey, 7_500) is True
    # A live counter must never be clobbered by a later re-seed.
    assert await budgets.seed_if_missing("tenant-f", pkey, 1) is False
    status = await budgets.status("tenant-f", limit_micros=10_000)
    assert status.spent_micros == 7_500


# --------------------------------------------------------------------------
# end to end: the same invariant over HTTP
# --------------------------------------------------------------------------
@pytest.fixture
def providers_config() -> dict[str, Any]:
    """One model, slow enough that concurrent requests genuinely overlap."""
    return {
        "providers": [
            {
                "name": "slow",
                "type": "fake",
                "options": {
                    "behavior": {"mode": "echo"},
                    # 60ms per call keeps ~20 requests in flight together, so the
                    # reservations really do race rather than serialising.
                    "fault": {"ttft_ms": 5, "chunk_delay_ms": 0, "latency_ms": 60},
                },
                "models": [fake_model("only", input_price=1.0, output_price=2.0)],
            }
        ],
        "virtual_models": {"auto": {}},
    }


async def test_http_concurrency_cannot_overspend(
    client, tenant_factory, registry, settings, redis
) -> None:
    body = chat_body("budget race", model="only", max_tokens=100)
    request = ChatCompletionRequest.model_validate(body)

    router = Router(registry, load_routing_config(settings.routing_file))
    decision = router.route(request)
    per_request_estimate = decision.est_cost_micros()
    assert per_request_estimate > 0

    capacity = 5
    limit = per_request_estimate * capacity
    handle = await tenant_factory("racer", budget_micros=limit)

    attempts = 20
    responses = await asyncio.gather(
        *(
            client.post("/v1/chat/completions", headers=handle.headers, json=body)
            for _ in range(attempts)
        )
    )
    codes = [r.status_code for r in responses]
    accepted = [r for r in responses if r.status_code == 200]
    refused = [r for r in responses if r.status_code == 402]

    assert set(codes) <= {200, 402}, f"unexpected status codes: {sorted(set(codes))}"
    assert refused, "with room for 5 of 20 concurrent requests, some must be refused"

    budgets = BudgetManager(redis)
    status = await budgets.status(handle.id, limit_micros=limit)

    # The invariant. Actual cost per request is below the reserved estimate, so
    # more than `capacity` requests may ultimately succeed as reservations
    # settle - what must never happen is spending past the cap.
    assert status.spent_micros <= limit, (
        f"overspent: {status.spent_micros} > {limit} after {len(accepted)} "
        f"successful requests"
    )
    assert status.reserved_micros == 0, "every reservation must be settled or released"

    charged = sum(
        int(r.headers.get("X-ModelGate-Cost-Micros", 0)) for r in accepted
    )
    assert charged == status.spent_micros, (
        "per-response cost headers must reconcile with the ledger"
    )


async def test_budget_rejection_is_not_charged(client, tenant_factory, redis) -> None:
    """A refused request must leave no reservation behind."""
    handle = await tenant_factory("broke", budget_micros=1)
    response = await client.post(
        "/v1/chat/completions",
        headers=handle.headers,
        json=chat_body("too expensive", model="only", max_tokens=500),
    )
    assert response.status_code == 402
    payload = response.json()
    assert payload["error"]["type"] == "budget_exceeded"
    assert payload["error"]["budget"]["limit_micros"] == 1

    status = await BudgetManager(redis).status(handle.id, limit_micros=1)
    assert status.reserved_micros == 0
    assert status.spent_micros == 0


async def test_requests_without_budget_are_unlimited(client, tenant_factory) -> None:
    handle = await tenant_factory("unlimited")  # no Budget row
    response = await client.post(
        "/v1/chat/completions",
        headers=handle.headers,
        json=chat_body("no cap", model="only", max_tokens=2000),
    )
    assert response.status_code == 200
