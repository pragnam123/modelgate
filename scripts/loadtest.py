#!/usr/bin/env python3
"""Measure ModelGate's own overhead.

The question this answers is narrow and specific: *how much latency does the
gateway add to a request?* To answer it the upstream has to contribute as close
to zero as possible, so the load test runs against a FakeProvider configured
with no artificial delay. What is left is the gateway: auth, rate limiting,
routing, cache lookup, budget reservation, provider dispatch, trace write.

Two numbers are measured independently and the difference is reported:

  provider floor  - calling FakeProvider directly, in-process, no HTTP, no
                    gateway. This is the cost of producing the response itself.
  end to end      - the same request through the running gateway over HTTP.

overhead = end to end - provider floor.

Every number printed is measured in this run. Nothing is estimated, and the
hardware the run happened on is printed alongside, because a latency figure
without a machine attached to it means nothing.

Usage:
    python scripts/loadtest.py --url http://127.0.0.1:8000 --api-key mg_...
    python scripts/loadtest.py --url http://127.0.0.1:8000 --admin-token t  # self-provision
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


# --------------------------------------------------------------------------
# hardware
# --------------------------------------------------------------------------
def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mem_total_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1_048_576, 1)
    except (OSError, ValueError):
        pass
    return 0.0


def _postgres_version() -> str:
    try:
        out = subprocess.run(
            ["psql", "--version"], capture_output=True, text=True, timeout=5, check=False
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def hardware() -> dict[str, object]:
    import os

    return {
        "cpu": _cpu_model(),
        "logical_cores": os.cpu_count(),
        "memory_gb": _mem_total_gb(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "postgres_client": _postgres_version(),
        "note": (
            "The load generator and the gateway share these cores, so reported "
            "throughput is a floor, not the server's capacity on dedicated hardware."
        ),
    }


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


@dataclass
class Sample:
    name: str
    latencies_ms: list[float] = field(default_factory=list)
    errors: int = 0
    wall_s: float = 0.0
    status_counts: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        n = len(self.latencies_ms)
        return {
            "name": self.name,
            "requests": n,
            "errors": self.errors,
            "wall_s": round(self.wall_s, 3),
            "throughput_rps": round(n / self.wall_s, 1) if self.wall_s else 0.0,
            "mean_ms": round(statistics.fmean(self.latencies_ms), 3) if n else 0.0,
            "p50_ms": round(percentile(self.latencies_ms, 0.50), 3),
            "p90_ms": round(percentile(self.latencies_ms, 0.90), 3),
            "p95_ms": round(percentile(self.latencies_ms, 0.95), 3),
            "p99_ms": round(percentile(self.latencies_ms, 0.99), 3),
            "max_ms": round(max(self.latencies_ms), 3) if n else 0.0,
            "status_counts": self.status_counts,
        }


# --------------------------------------------------------------------------
# the provider floor, measured in-process
# --------------------------------------------------------------------------
async def measure_provider_floor(requests: int, concurrency: int) -> Sample:
    from modelgate.providers.base import ProviderConfig, ProviderModel
    from modelgate.providers.fake import FakeProvider
    from modelgate.schemas.openai import ChatCompletionRequest

    provider = FakeProvider(
        ProviderConfig(
            name="bench",
            type="fake",
            options={
                "behavior": {"mode": "echo"},
                "fault": {"ttft_ms": 0, "chunk_delay_ms": 0, "latency_ms": 0},
            },
        )
    )
    model = ProviderModel(
        provider="bench",
        name="bench-model",
        alias="bench",
        context_window=32000,
        max_output_tokens=2048,
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.3,
        features=frozenset({"streaming", "tools", "json_mode"}),
    )
    request = ChatCompletionRequest.model_validate(
        {"model": "bench", "messages": [{"role": "user", "content": PROMPT}]}
    )

    sample = Sample(name="provider floor (in-process, no gateway, no HTTP)")
    semaphore = asyncio.Semaphore(concurrency)

    async def one() -> None:
        async with semaphore:
            started = time.perf_counter()
            try:
                await provider.chat(request, model)
            except Exception:
                sample.errors += 1
                return
            sample.latencies_ms.append((time.perf_counter() - started) * 1000)

    wall = time.perf_counter()
    await asyncio.gather(*(one() for _ in range(requests)))
    sample.wall_s = time.perf_counter() - wall
    return sample


# --------------------------------------------------------------------------
# through the gateway
# --------------------------------------------------------------------------
PROMPT = "Summarise the quarterly results in two sentences for the board."


async def provision(base_url: str, admin_token: str, rpm: int, tpm: int) -> str:
    """Create a throwaway tenant and key so the test can run unattended.

    The key is issued with limits far above the test's own rate: the point here
    is to measure gateway latency, and a 429 measures the rate limiter instead.
    No budget is attached, so the tenant is unlimited and no reservation can
    refuse a request mid-run.
    """
    slug = f"loadtest-{int(time.time())}"
    async with httpx.AsyncClient(base_url=base_url, timeout=30) as client:
        headers = {"X-Admin-Token": admin_token}
        created = await client.post(
            "/admin/tenants", json={"slug": slug, "name": "Load test"}, headers=headers
        )
        created.raise_for_status()
        key = await client.post(
            f"/admin/tenants/{slug}/keys",
            json={"name": "loadtest", "rate_limit_rpm": rpm, "rate_limit_tpm": tpm},
            headers=headers,
        )
        key.raise_for_status()
        return key.json()["api_key"]


async def run_http(
    *,
    name: str,
    base_url: str,
    api_key: str,
    model: str,
    requests: int,
    concurrency: int,
    unique_prompts: bool,
    stream: bool,
) -> Sample:
    sample = Sample(name=name)
    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(
        max_connections=concurrency + 10, max_keepalive_connections=concurrency + 10
    )

    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=60,
        limits=limits,
        headers={"Authorization": f"Bearer {api_key}"},
    ) as client:

        async def one(index: int) -> None:
            text = f"{PROMPT} #{index}" if unique_prompts else PROMPT
            body = {
                "model": model,
                "messages": [{"role": "user", "content": text}],
                "stream": stream,
            }
            async with semaphore:
                started = time.perf_counter()
                try:
                    if stream:
                        async with client.stream(
                            "POST", "/v1/chat/completions", json=body
                        ) as response:
                            async for _ in response.aiter_lines():
                                pass
                            status = response.status_code
                    else:
                        response = await client.post("/v1/chat/completions", json=body)
                        status = response.status_code
                except Exception as exc:
                    sample.errors += 1
                    key = type(exc).__name__
                    sample.status_counts[key] = sample.status_counts.get(key, 0) + 1
                    return
                elapsed = (time.perf_counter() - started) * 1000
                sample.status_counts[str(status)] = (
                    sample.status_counts.get(str(status), 0) + 1
                )
                if status != 200:
                    sample.errors += 1
                    return
                sample.latencies_ms.append(elapsed)

        wall = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(requests)))
        sample.wall_s = time.perf_counter() - wall
    return sample


async def warmup(base_url: str, api_key: str, model: str, count: int) -> None:
    async with httpx.AsyncClient(
        base_url=base_url, timeout=60, headers={"Authorization": f"Bearer {api_key}"}
    ) as client:
        for i in range(count):
            await client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": f"warmup {i}"}],
                },
            )


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def render(results: dict[str, object]) -> str:
    lines: list[str] = []
    hw = results["hardware"]
    lines.append("Hardware")
    lines.append(f"  CPU            {hw['cpu']}")
    lines.append(f"  Cores          {hw['logical_cores']} logical")
    lines.append(f"  Memory         {hw['memory_gb']} GiB")
    lines.append(f"  Platform       {hw['platform']}")
    lines.append(f"  Python         {hw['python']}")
    lines.append("")
    lines.append(f"Configuration: {results['config']}")
    lines.append("")
    header = (
        f"{'scenario':<46}{'reqs':>6}{'err':>5}{'rps':>9}"
        f"{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in results["samples"]:  # type: ignore[index]
        lines.append(
            f"{row['name'][:45]:<46}{row['requests']:>6}{row['errors']:>5}"
            f"{row['throughput_rps']:>9.1f}{row['p50_ms']:>9.2f}"
            f"{row['p95_ms']:>9.2f}{row['p99_ms']:>9.2f}{row['max_ms']:>9.2f}"
        )
    lines.append("")
    lines.append(
        "Gateway overhead per request (serial pass, end to end minus provider floor)"
    )
    for label, value in results["overhead_ms"].items():  # type: ignore[index]
        lines.append(f"  {label:<44}{value:>9.2f} ms")
    lines.append("")
    lines.append(
        f"Sustained throughput at concurrency "
        f"{results['config']['concurrency']}"  # type: ignore[index]
    )
    for label, value in results["sustained_throughput"].items():  # type: ignore[index]
        lines.append(f"  {label:<44}{value:>9.1f}")
    lines.append("")
    lines.append(
        "Latency in the concurrent rows includes queueing and is bounded by this\n"
        "machine, not by the gateway: at concurrency C and throughput R,\n"
        "latency is approximately C/R regardless of per-request cost."
    )
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key")
    parser.add_argument("--admin-token", help="Provision a throwaway tenant and key")
    parser.add_argument("--model", default="fake-small")
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument(
        "--serial-requests",
        type=int,
        default=300,
        help="Requests for the concurrency-1 pass that measures per-request overhead",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--json", type=Path, help="Write results as JSON")
    parser.add_argument("--skip-stream", action="store_true")
    parser.add_argument(
        "--rpm", type=int, default=100_000_000, help="Rate limit for the provisioned key"
    )
    # Both limits are 32-bit ints server-side; stay inside that.
    parser.add_argument("--tpm", type=int, default=2_000_000_000)
    args = parser.parse_args()

    api_key = args.api_key
    if not api_key:
        if not args.admin_token:
            parser.error("pass --api-key, or --admin-token to provision one")
        api_key = await provision(args.url, args.admin_token, args.rpm, args.tpm)
        print(f"provisioned throwaway key {api_key[:11]}...")

    print(f"warming up ({args.warmup} requests)...")
    await warmup(args.url, api_key, args.model, args.warmup)

    print("measuring provider floor...")
    floor_serial = await measure_provider_floor(args.serial_requests, 1)
    floor_loaded = await measure_provider_floor(args.requests, args.concurrency)

    # Pass 1, concurrency 1: per-request service time. With nothing queued, the
    # difference from the provider floor is the work the gateway itself does.
    print(f"measuring gateway serially ({args.serial_requests} requests)...")
    serial_miss = await run_http(
        name="gateway serial, cache miss",
        base_url=args.url,
        api_key=api_key,
        model=args.model,
        requests=args.serial_requests,
        concurrency=1,
        unique_prompts=True,
        stream=False,
    )
    await run_http(
        name="prime",
        base_url=args.url,
        api_key=api_key,
        model=args.model,
        requests=1,
        concurrency=1,
        unique_prompts=False,
        stream=False,
    )
    serial_hit = await run_http(
        name="gateway serial, exact cache hit",
        base_url=args.url,
        api_key=api_key,
        model=args.model,
        requests=args.serial_requests,
        concurrency=1,
        unique_prompts=False,
        stream=False,
    )

    # Pass 2, concurrency N: throughput. Latency here includes queueing, so it
    # says what the box can sustain, not what the gateway costs per request.
    print(f"measuring gateway under load ({args.requests} requests)...")
    loaded_miss = await run_http(
        name=f"gateway c={args.concurrency}, cache miss",
        base_url=args.url,
        api_key=api_key,
        model=args.model,
        requests=args.requests,
        concurrency=args.concurrency,
        unique_prompts=True,
        stream=False,
    )
    loaded_hit = await run_http(
        name=f"gateway c={args.concurrency}, exact cache hit",
        base_url=args.url,
        api_key=api_key,
        model=args.model,
        requests=args.requests,
        concurrency=args.concurrency,
        unique_prompts=False,
        stream=False,
    )

    samples = [
        floor_serial.summary() | {"name": "provider floor, serial (in-process)"},
        serial_miss.summary(),
        serial_hit.summary(),
        floor_loaded.summary()
        | {"name": f"provider floor, c={args.concurrency} (in-process)"},
        loaded_miss.summary(),
        loaded_hit.summary(),
    ]

    if not args.skip_stream:
        print("measuring gateway streaming...")
        serial_stream = await run_http(
            name="gateway serial, streaming",
            base_url=args.url,
            api_key=api_key,
            model=args.model,
            requests=args.serial_requests,
            concurrency=1,
            unique_prompts=True,
            stream=True,
        )
        loaded_stream = await run_http(
            name=f"gateway c={args.concurrency}, streaming",
            base_url=args.url,
            api_key=api_key,
            model=args.model,
            requests=max(1, args.requests // 2),
            concurrency=args.concurrency,
            unique_prompts=True,
            stream=True,
        )
        samples.insert(3, serial_stream.summary())
        samples.append(loaded_stream.summary())

    # Overhead is taken from the serial pass only: under load the figure would
    # be queueing delay, which is a property of the box, not of the gateway.
    floor_p50 = floor_serial.summary()["p50_ms"]
    floor_p95 = floor_serial.summary()["p95_ms"]
    overhead = {
        "serial, cache miss, p50": serial_miss.summary()["p50_ms"] - floor_p50,
        "serial, cache miss, p95": serial_miss.summary()["p95_ms"] - floor_p95,
        "serial, cache hit, p50": serial_hit.summary()["p50_ms"] - floor_p50,
        "serial, cache hit, p95": serial_hit.summary()["p95_ms"] - floor_p95,
    }
    sustained = {
        "cache miss, requests/s": loaded_miss.summary()["throughput_rps"],
        "cache hit, requests/s": loaded_hit.summary()["throughput_rps"],
    }

    results: dict[str, object] = {
        "hardware": hardware(),
        "config": {
            "url": args.url,
            "model": args.model,
            "requests": args.requests,
            "concurrency": args.concurrency,
            "warmup": args.warmup,
        },
        "samples": samples,
        "overhead_ms": {k: round(v, 3) for k, v in overhead.items()},
        "sustained_throughput": sustained,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    print()
    print(render(results))

    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nJSON written to {args.json}")

    total_errors = sum(int(s["errors"]) for s in samples)
    if total_errors:
        print(
            f"\nFAILED: {total_errors} request(s) did not return 200. Latency figures "
            "from a partially-failed run are not meaningful; see status_counts above. "
            "A wall of 429s means the key's rate limit is below the test's own rate "
            "(raise --rpm/--tpm); 402 means a budget is attached to the tenant."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
