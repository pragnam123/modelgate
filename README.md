# ModelGate

A self-hosted, OpenAI-compatible LLM gateway with routing, caching, per-tenant
budgets, and an evaluation gate that can fail a build.

Point any OpenAI client at it by changing `base_url`. It routes each request to
a model chosen from a YAML catalogue, retries and falls back when a provider
misbehaves, serves repeats from cache, holds tenants to a spend cap that
concurrency cannot defeat, and records a readable reason for every decision.

The whole thing runs — and its entire test suite passes — with **no API key and
no network**, because the default provider catalogue is a `FakeProvider` that
can be told to be slow, to rate-limit, to return 500s, and to break streams
part-way through.

---

## Contents

- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Using it](#using-it)
- [Configuration](#configuration)
- [How each piece works](#how-each-piece-works)
- [The evaluation gate](#the-evaluation-gate)
- [Dashboard](#dashboard)
- [Measured results](#measured-results)
- [Trade-offs](#trade-offs)
- [Limitations](#limitations)
- [Project layout](#project-layout)

---

## Architecture

```mermaid
flowchart TB
    client["OpenAI-compatible client<br/>(base_url swapped)"]

    subgraph gateway["ModelGate · FastAPI"]
        direction TB
        auth["Authenticate<br/>SHA-256 key hash → tenant"]
        limit["Rate limit<br/>sliding window · requests + tokens"]
        route["Route<br/>task · features · context · cost · latency"]
        cache["Cache lookup<br/>exact, then optional semantic"]
        budget["Reserve budget<br/>atomic check-and-increment"]
        exec["Execute<br/>retry · circuit breaker · fallback"]
        settle["Settle budget · write cache · write trace"]
    end

    subgraph providers["Providers (YAML catalogue)"]
        direction TB
        fake["FakeProvider<br/>latency · 429 · 500 · broken streams"]
        http["OpenAI-compatible HTTP<br/>OpenAI · vLLM · Ollama · Groq · …"]
    end

    subgraph stores["State"]
        direction TB
        pg[("PostgreSQL + pgvector<br/>traces · ledger · prompts<br/>datasets · evals · vectors")]
        redis[("Redis<br/>exact cache · budget counters<br/>rate limits · breaker state")]
    end

    otel["OpenTelemetry<br/>spans, prompts redacted"]
    dash["Dashboard<br/>spend · latency · cache · evals"]
    cli["modelgate eval<br/>exit ≠ 0 blocks CI"]

    client -->|"POST /v1/chat/completions"| auth
    auth --> limit --> route --> cache --> budget --> exec --> settle
    cache -.->|hit, cost 0| client
    exec --> fake
    exec --> http
    settle -->|"SSE or JSON"| client

    auth -.-> redis
    limit -.-> redis
    cache -.-> redis
    cache -.-> pg
    budget -.-> redis
    exec -.-> redis
    settle -.-> pg
    settle -.-> otel
    pg -.-> dash
    cli -.-> pg

    classDef store fill:#1f2937,stroke:#4b5563,color:#e5e7eb
    classDef edge fill:#0f172a,stroke:#334155,color:#e2e8f0
    class pg,redis store
    class otel,dash,cli edge
```

**Why routing comes before the cache.** Cache entries are keyed on the
*resolved* model, not the requested one. A client asking for the virtual model
`auto` must not be handed an answer produced by whichever model the router
happened to choose last week, so the router runs first and the cache is scoped
to what would be chosen now.

**Why budget reservation comes after the cache.** A cache hit costs nothing
upstream, so it must not consume budget.

---

## Quickstart

### Docker Compose

```bash
git clone https://github.com/pragnam123/modelgate.git && cd modelgate
MODELGATE_ADMIN_TOKEN=secret docker compose up --build
```

That brings up PostgreSQL (with pgvector), Redis, runs migrations, and starts
the gateway on `:8000`. Then:

```bash
curl -s localhost:8000/readyz
# {"status":"ready","checks":{"postgres":"ok","redis":"ok"}}

# Create a tenant and an API key (printed once, stored only as a hash)
curl -sX POST localhost:8000/admin/tenants \
  -H 'X-Admin-Token: secret' -H 'content-type: application/json' \
  -d '{"slug":"acme","name":"Acme"}'

curl -sX POST localhost:8000/admin/tenants/acme/keys \
  -H 'X-Admin-Token: secret' -H 'content-type: application/json' \
  -d '{"name":"primary"}'
# {"id":"…","key_prefix":"mg_1a2b3c4d","api_key":"mg_…"}   ← copy this
```

### Local development

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # then edit DATABASE_URL / REDIS_URL

alembic upgrade head
modelgate config-check          # validates providers.yaml + routing.yaml
modelgate create-tenant acme
modelgate create-key acme --budget-usd 25
modelgate serve --reload
```

### Tests

```bash
createdb modelgate_test && psql -d modelgate_test -c 'CREATE EXTENSION vector;'
pytest                          # needs live PostgreSQL + Redis, no API key
ruff check .
```

---

## Using it

Nothing in a client changes except the base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="mg_…")

response = client.chat.completions.create(
    model="auto",                                  # let the router decide
    messages=[{"role": "user", "content": "Summarise this quarter"}],
    extra_body={"modelgate": {"task": "summarize"}},   # optional routing hint
)
```

Streaming, tool calls, `response_format`, `stream_options.include_usage` and
unknown future parameters all pass through. Every response carries headers
describing what happened:

```
X-ModelGate-Request-Id:    req_9f1c…
X-ModelGate-Provider:      fake-balanced
X-ModelGate-Model:         fake-mid-v1
X-ModelGate-Task:          summarize
X-ModelGate-Cache:         miss
X-ModelGate-Cost-Micros:   1590
X-ModelGate-Latency-Ms:    41
X-ModelGate-Fallbacks:     0
X-ModelGate-Attempts:      1
X-ModelGate-Route-Reason:  task=summarize [cost=0.45 latency=0.20 quality=0.35]; …
```

Per-request gateway options live under `modelgate` in the request body:

| Field | Effect |
|---|---|
| `task` | Selects a routing profile (`chat`, `code`, `classify`, `judge`, `realtime`, …) |
| `max_cost_micros` | Drops candidates whose estimated cost exceeds the cap |
| `max_latency_ms` | Drops candidates slower than the budget |
| `cache` | `false` bypasses both caches for this request |
| `semantic_cache` | Opt in or out of the semantic cache per request |
| `fault` | FakeProvider only: inject latency, 429s, 500s, broken streams |

---

## Configuration

### `config/providers.yaml`

Providers, their models, and their prices. Prices are USD per 1,000,000
tokens, which makes cost accounting exact: `tokens × price_per_mtok` **is**
micro-USD, so the ledger is integers end to end and never touches floating
point.

```yaml
providers:
  - name: openai
    type: openai          # or openai_compat for vLLM / Ollama / Groq / …
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    models:
      - name: gpt-4o-mini          # provider-side id
        alias: gpt-4o-mini         # what clients ask for
        context_window: 128000
        max_output_tokens: 16384
        input_price_per_mtok: 0.15
        output_price_per_mtok: 0.60
        features: [streaming, tools, json_mode, vision, long_context]
        quality: 0.72              # operator-assigned prior, 0..1
        typical_latency_ms: 700    # operator-assigned prior
        tasks: [chat, code, summarize]

virtual_models:
  auto: {}                                  # route freely
  auto-cheap: { deny: ["openai/gpt-4o"] }
```

`quality` and `typical_latency_ms` are **priors you set**, not measurements.
They are the knobs the router ranks on. See
`config/providers.production.example.yaml` for OpenAI, vLLM and Groq examples.

Two providers may serve the same `alias`. The router then prefers whichever
scores better and uses the other as a fallback — which is how the shipped
catalogue survives `fake-flaky` failing.

### `config/routing.yaml`

How cost, latency and quality trade off, per task:

```yaml
weights: { cost: 0.35, latency: 0.25, quality: 0.40 }

tasks:
  classify:  { weights: { cost: 0.70, latency: 0.20, quality: 0.10 } }
  code:      { weights: { cost: 0.15, latency: 0.15, quality: 0.70 } }
  judge:     { weights: { cost: 0.10, latency: 0.10, quality: 0.80 }, min_quality: 0.70 }
  realtime:  { weights: { cost: 0.20, latency: 0.65, quality: 0.15 } }
  vision:    { require_features: [vision] }
```

Each component is normalised across the candidate set for the current request,
so weights are comparable. An unknown task name is not an error — it falls back
to the base weights, so traffic can be tagged freely without a config deploy.

Everything else is environment variables; see `.env.example`.

---

## How each piece works

### Routing, with a reason attached

Candidates are filtered in stages, and every drop is recorded with its cause:
required features (streaming, tools, JSON mode, vision), context window
(prompt + reserved output), task minimum quality, latency budget, cost ceiling,
and circuit-breaker state. Survivors are scored, sorted deterministically, and
the winner plus its fallbacks are stored with the request:

```
task=code [cost=0.15 latency=0.15 quality=0.70];
requested='auto' is a virtual model -> 4 catalogue model(s) in scope;
required features=[streaming,tools]; prompt~108 tok + 1024 reserved out;
filters kept 3/4 (features 4, context 4, quality 4, latency 4, cost 4, breaker 3);
excluded fake-premium/fake-large-v1 (circuit open);
chose fake-balanced/fake-mid-v1 score=0.700
  [cost_n=0.00 latency_n=0.00 quality_n=1.00] est_cost=1590 µUSD est_latency=400ms;
fallbacks: fake-flaky/fake-small-v1(0.300), fake-cheap/fake-small-v1(0.282)
```

The same string appears when routing *fails*, which is when it matters most:

```
filters kept 0/4 (features 4, context 0, …);
excluded fake-cheap/fake-small-v1 (context window 16000 < 501031
  (500007 prompt + 1024 reserved out)); …
```

The router is pure and synchronous — breaker state is passed in rather than
fetched — so the same inputs always produce the same route, and it is testable
without Redis.

### Resilience

- **Retries** use full jitter (`uniform(0, min(cap, base·2^n))`), the variant
  that best avoids synchronised retry storms. A `Retry-After` header is
  honoured and never undercut.
- **Errors are classified**, and the class decides the response: 429 and 5xx
  and timeouts are retryable; 400, 401 and 404 are not and go straight to the
  next provider.
- **The circuit breaker is Redis-backed**, so workers share it. State is
  *derived* from a stored `opened_at` timestamp rather than written on a timer,
  so no worker has to own expiry. Half-open probes are gated by an atomic
  counter, so exactly N requests test a recovering provider — not N per worker.
- **Fallback** walks the ordered candidate list.

#### The one rule that bounds all of it

> Once a single chunk has been streamed to the client, the gateway may not
> switch providers.

A client that has begun receiving a sentence cannot have the rest answered by a
different model, and the bytes already sent cannot be recalled. So the
streaming path tracks `first_token_sent` and, from that moment, degrades from
"finish or fall back" to "finish or fail": it emits a terminal chunk with
`finish_reason: "error"` and a `modelgate_error` object marked
`recoverable: false`, and stops. The truncated answer is **not** cached.

`finish_reason: "error"` is deliberately not in the OpenAI schema — a client
must not mistake a truncated answer for a complete one.

The boundary is the first *chunk*, not the first content token. A stricter
reading would allow slightly more fallback, but splicing a second provider's
output under a different completion id after the stream prologue has gone out
breaks clients that assemble by id. Availability was traded for coherence.

### Caching

**Exact cache** (Redis) keys on tenant + resolved model + system-prompt hash +
canonicalised messages + tools + every parameter that changes the answer. A hit
costs nothing and is traced as such. A buffered answer can be replayed as a
stream, so `stream: true` benefits too.

**Semantic cache** (pgvector, opt-in) embeds the conversation *without* the
system prompt — the system prompt is an equality filter instead, so a long
shared preamble cannot drown out the part that differs. Every lookup is
equality-filtered on `(tenant_id, model, system_hash)` **before** the vector
comparison, so a neighbour from another tenant is not merely unlikely — it is
not in the candidate set.

**Tool calls are never semantically cached**, on both sides: a request
declaring `tools` does not read the cache, and a response containing
`tool_calls` is never written to it. A tool call is a request to *execute*
something with specific arguments; serving it for a merely-similar prompt would
run the wrong call with the wrong arguments. The exact cache *does* serve
repeated tool calls, because there the input is byte-identical.

### Budgets that concurrency cannot defeat

The bug this is built against: N requests read the same "spend so far", each
concludes there is room, and together blow the cap. So spend is two integer
counters in Redis — `spent` (settled) and `reserved` (in flight) — and the
admission check *plus* the increment happen inside one Lua script, which Redis
executes atomically.

A request reserves an upper bound before calling the provider, then settles
against actual usage, or releases on failure. On a cold Redis the `spent`
counter is rebuilt from the durable `usage_records` ledger with `SET NX`, so a
flush loses no spend and a live counter is never clobbered by a stale sum.

Measured: 50 simultaneous reservations against room for exactly 10 admit
exactly 10.

### Traces and privacy

Every request writes a row: tokens, cost, latency, time to first token, cache
status, provider, model, task, fallback and attempt counts, status, error kind,
and the full routing reason. The same values go to OpenTelemetry spans.

**Prompts are redacted by default** — a SHA-256 hash and a character count,
nothing else. Turning redaction off (`MODELGATE_REDACT_PROMPTS=false`) stores
only a bounded preview. A test asserts that no column of a trace row contains
the prompt text.

Trace writing never raises into the request path: a telemetry failure must not
turn a successful completion into an error.

---

## The evaluation gate

Prompts and datasets are versioned in the database; `(name, version)` is
immutable. `modelgate eval` runs a dataset against a candidate, optionally
against a baseline, and exits non-zero on regression so CI blocks the merge.

```bash
modelgate datasets add examples/datasets/smoke-qa.yaml   # -> smoke-qa@1
modelgate prompts add terse-answer examples/prompts/terse-answer.txt

modelgate eval --dataset smoke-qa \
  --candidate model=fake-mid \
  --baseline  model=fake-large
```

```
smoke-qa@1 - 6 items
┏━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━┓
┃ metric                 ┃ fake-mid ┃ fake-large ┃   delta ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━┩
│ items                  │        6 │          6 │      +0 │
│ passed                 │        4 │          6 │      -2 │
│ pass rate              │    0.667 │      1.000 │ -0.3333 │
│ avg cost (micro-USD)   │    20.50 │     104.00 │   -83.5 │
│ p95 latency (ms)       │       60 │        181 │    -121 │
└────────────────────────┴──────────┴────────────┴─────────┘
Failing items
  json-extract    schema: output is not JSON: Expecting value: line 1 column 1
  speed-of-light  contains: missing: '299792458'
FAIL - 1 gate(s):
  x quality_regression: pass rate fell from 1.000 to 0.667 (tolerance 0.000)
```

**Checks per item:** JSON Schema validation (Draft 2020-12), plus deterministic
assertions — `contains`, `not_contains`, `equals`, `regex`, `is_json`,
`json_path`, `min_length`/`max_length`, `tool_called`, `no_tool_calls`,
`max_latency_ms`, `max_cost_micros`.

**Optional LLM judge** (`--judge <model>`) for qualities assertions cannot
express. Off by default, and advisory unless `--min-judge-score` is set: a
suite built only on judges has no fixed point to regress against.

**Gates:**

| Gate | Default | Meaning |
|---|---|---|
| `quality_regression` | drop > 0 fails | pass rate vs baseline |
| `cost_regression` | > +10% fails | average cost vs baseline |
| `latency_regression` | > +25% fails | p95 vs baseline |
| `errors` | any fails | items that errored |
| `min_pass_rate` | off | absolute floor |
| `max_avg_cost_micros` | off | absolute cost cap |
| `max_p95_latency_ms` | off | absolute latency cap |
| `min_judge_score` | off | absolute judge floor |

**Exit codes:** `0` pass · `1` a gate failed (CI blocks) · `2` operator error
(missing dataset, unknown model). The distinction matters: a broken config
should not read as a quality regression.

Runs bypass the gateway's caches — a cached answer would make a regression
invisible — and run in-process against the provider registry, so an eval needs
no running server.

The CI workflow asserts **both** directions: that a good candidate passes, and
that a known-bad one (`fake-degraded`) is blocked. A gate nobody has watched
fail is not a gate.

---

## Dashboard

`GET /dashboard` — one static HTML file, served by the gateway, with
hand-rolled inline SVG charts and **no CDN dependency**: a self-hosted gateway
should not need outbound network to render its own dashboard. A test asserts
there is no external `<script src=>`.

It shows spend (total and per day), p50/p95/p99 latency and TTFT, cache hit
rate, fallback count, token volume, traffic by provider and model, evaluation
history, and the 50 most recent requests with their routing reasons. It reads
`/admin/metrics/*`, which requires `X-Admin-Token` — those endpoints expose
spend, so they are not public even though the page is static.

---

## Measured results

Everything below was measured on the machine described. Nothing is estimated.

### Test suite

```
187 passed in 13.18s          ruff check: all checks passed
coverage: 92% of 3241 statements
```

| Area | Tests | What it proves |
|---|---:|---|
| `test_routing.py` | 29 | task weighting, feature/context/quality/cost/latency filters, determinism, reason strings, config validation |
| `test_eval.py` | 26 | assertions, schema checks, judge parsing, every gate, candidate-vs-baseline runs |
| `test_http_provider.py` | 26 | real HTTP provider against a simulated upstream: status→error mapping, SSE parsing, mid-stream break |
| `test_cache_isolation.py` | 19 | **tenant isolation for both caches**, model and system-prompt isolation, tool-call exclusion |
| `test_auth_and_limits.py` | 17 | hashed keys, immediate revocation, per-key rate limits, admin surface |
| `test_resilience.py` | 17 | **failure injection**: retries, circuit states, fallback, **the streaming no-switch invariant** |
| `test_cli.py` | 16 | CLI, including the eval gate's exit codes |
| `test_openai_compat.py` | 16 | wire shape, streaming, tool-call deltas, error envelopes |
| `test_telemetry.py` | 12 | redaction, trace contents, ledger reconciliation, metrics aggregation |
| `test_budget_concurrency.py` | 9 | **atomic reservation under concurrency**, settlement, release, re-seeding |

Tests run against **real PostgreSQL with real pgvector and real Redis**, not
in-memory doubles — atomic reservation and vector-scoped isolation cannot be
proved against a fake. No paid API key is needed anywhere.

Three results worth naming specifically:

- **Budgets.** 50 simultaneous reservations against room for exactly 10 admit
  exactly 10. Over HTTP, 20 concurrent requests against a cap sized for 5 never
  push `spent_micros` past the limit, leave no reservation outstanding, and the
  per-response cost headers reconcile exactly with the ledger.
- **Fallback.** With the primary provider forced to fail, a buffered request
  falls back and succeeds (`X-ModelGate-Fallbacks: 1`); a stream that fails
  *before* its first chunk falls back invisibly and the client receives one
  complete answer.
- **The invariant.** A stream broken after its third chunk is terminated with
  an explicit error chunk, the partial text is a strict prefix of the real
  answer, the truncated result is not cached, and the backup provider's call
  log is asserted to be **empty**.

### Gateway overhead

Measured with `scripts/loadtest.py` against a `FakeProvider` configured with
zero injected delay, so what remains is the gateway. Two independent numbers
are taken and subtracted: the **provider floor** (calling FakeProvider directly,
in-process, no HTTP) and **end to end** (the same request through the running
gateway over HTTP).

**Hardware** — Intel Xeon @ 2.10GHz, **2 logical cores**, 7.8 GiB RAM,
Linux 6.18.44 x86_64, Python 3.12.3, PostgreSQL 16.16 + pgvector 0.8.0,
Redis 7, uvicorn single worker. *The load generator shares those two cores with
the gateway.*

Serial pass (concurrency 1, 300 requests) — per-request service time:

| Scenario | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| provider floor, in-process | 0.01 ms | 0.05 ms | 0.32 ms | 1.17 ms |
| gateway, cache miss | 8.23 ms | 11.39 ms | 13.20 ms | 16.64 ms |
| gateway, exact cache hit | 6.77 ms | 9.32 ms | 13.29 ms | 15.04 ms |
| gateway, streaming | 7.36 ms | 9.82 ms | 12.92 ms | 15.50 ms |

**Gateway overhead** (end to end − provider floor):

| | p50 | p95 |
|---|---:|---:|
| cache miss | **8.22 ms** | **11.34 ms** |
| cache hit | **6.76 ms** | **9.27 ms** |

Concurrent pass (concurrency 32, 2000 requests, 0 errors):

| Scenario | req/s | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| gateway, cache miss | 186.9 | 157.22 ms | 307.68 ms | 450.51 ms |
| gateway, exact cache hit | 198.3 | 129.08 ms | 381.06 ms | 553.95 ms |
| gateway, streaming | 196.9 | 130.62 ms | 369.99 ms | 545.53 ms |

**Read the concurrent latencies carefully.** At concurrency *C* and throughput
*R*, latency is approximately *C/R* regardless of per-request cost: 32 / 187 ≈
171 ms. Those figures measure this two-core box under saturation, not the
gateway's per-request cost. The overhead figure is taken from the **serial**
pass for exactly that reason.

What the ~8 ms covers: HTTP in and out, one Redis lookup for the identity, two
Lua rate-limit checks, a breaker state read, routing, an exact-cache lookup, a
budget-key existence check, the provider call, a cache write, and a synchronous
PostgreSQL `INSERT` for the trace. The per-request trace insert is the obvious
first thing to batch if that number needs to come down; it has not been
profiled, so that is a hypothesis, not a measurement.

The cache hit is only ~1.5 ms faster than the miss *here* because the fake
provider costs nothing. Against a real upstream the saving is the provider's
entire latency.

Raw output: [`docs/benchmarks/loadtest-2026-12-16.json`](docs/benchmarks/loadtest-2026-12-16.json).
Reproduce with:

```bash
modelgate serve --port 8099    # with MODELGATE_PROVIDERS_FILE=config/providers.bench.yaml
python scripts/loadtest.py --url http://127.0.0.1:8099 --admin-token <token> \
  --requests 2000 --serial-requests 300 --concurrency 32
```

---

## Trade-offs

**Cost accounting is integer micro-USD.** Because prices are quoted per
1,000,000 tokens, `tokens × price_per_mtok` *is* micro-USD exactly. No float
enters the ledger, so budgets cannot drift. The cost is that sub-micro-dollar
precision is lost — irrelevant at any real token volume.

**Token counts are estimated at ~4 characters per token for routing and
reservation; billing uses provider-reported usage.** A tokeniser per provider
would be exact but slow and version-coupled, and the estimate is only used to
pick a model and to size an upper-bound reservation, both of which tolerate
being roughly right. When a provider omits `usage`, the estimate is used for
billing too, and that is the one place the figure can be wrong.

**API keys are SHA-256, not bcrypt or Argon2.** These are 192-bit random
tokens, not user-chosen passwords: there is no dictionary to resist, and the
check sits on the hot path of every request. A slow KDF would buy nothing and
cost milliseconds.

**Redis is a cache, not a system of record.** Budget counters, rate limits,
breaker state and the exact cache all live there, and AOF is deliberately off.
Spend is reconstructed from the PostgreSQL ledger on a cold start. The window
of risk is in-flight reservations at the moment Redis dies, which resolve as
released rather than charged.

**Identities are cached in Redis for 30 seconds, not per-process.** A
per-process cache would be faster but would make key revocation take effect at
different times on different workers. Admin writes invalidate the shared entry,
so revocation is immediate everywhere.

**Rate limiting uses a weighted two-bucket sliding window.** One Redis round
trip, no per-key sorted set of timestamps, and no burst doubling at window
boundaries — in exchange for an approximation rather than an exact count.

**Routing priors are operator-set, not learned.** `quality` and
`typical_latency_ms` are numbers you write in YAML. Learning them from observed
traces would be better and is not implemented; what *is* implemented is that
every decision records the priors it used, so the numbers can be audited
against the traces by hand.

**The semantic cache is opt-in and off by default.** It can answer a prompt
with a response generated for a different prompt. That is sometimes a large
cost saving and sometimes a correctness bug, and the choice is the operator's.

**Prompts are redacted by default.** The alternative — logging prompts and
asking people to turn it off — has the failure mode backwards.

**The eval runner bypasses the gateway.** It calls providers directly so that
evals need no running server and no cache can hide a regression. The cost is
that it does not exercise routing, budgets or the cache, which the test suite
covers separately.

**`finish_reason: "error"` is non-standard on purpose.** A standard
`finish_reason` on a truncated stream would let a client mistake it for a
complete answer.

---

## Limitations

These are real and worth knowing before deploying this.

1. **The `hashing` embedder is a test fixture, not a semantic backend.** It
   measures lexical overlap, not meaning. Measured on this implementation:
   *"What is the capital of France?"* scores **0.82** against *"What is the
   capital of Germany?"* but only **0.64** against *"Tell me the capital of
   France"*. Any threshold that admits the real paraphrase also admits the
   wrong country. Use `MODELGATE_EMBEDDER=fastembed` in production; the gateway
   logs a warning at startup if the semantic cache is enabled with `hashing`.

2. **`fastembed` was not exercised in this environment.** The sandbox this was
   built in blocks `huggingface.co`, so model weights could not be downloaded.
   The code path, the dimension check and the error handling are written and
   reviewed; the embeddings themselves are untested. The pluggable-embedder
   design exists partly because of this.

3. **Semantic cache quality is unmeasured.** The tests prove isolation, TTL,
   thresholds and the tool-call exclusion — the *mechanics*. Hit rate and
   false-positive rate against real embeddings on real traffic are unknown.

4. **No real provider has been called.** Every number here comes from
   FakeProvider. `OpenAICompatProvider` is covered by 26 tests against a
   simulated upstream (`httpx.MockTransport`), which exercises request
   building, SSE parsing and status mapping, but not any real API's quirks.

5. **The trace write is synchronous and per-request.** It is inside the ~8 ms.
   Under sustained load this is the most likely bottleneck, and batching it is
   the first optimisation to try. Not profiled.

6. **Benchmarks are from a two-core container with the load generator on the
   same cores.** Throughput figures are a floor, not capacity.

7. **Single-region, single-Redis.** No Redis Cluster testing (keys are
   hash-tagged per tenant in anticipation, but untested), no cross-region
   budget coordination, no leader election.

8. **The budget reservation window can over-refuse.** Reservations assume the
   full `max_tokens`, so a tenant near its cap may be refused a request that
   would have fit. Refusing when there might be room is the correct direction
   to err, but it is a real behaviour.

9. **Half-open probing is one request by default.** On a provider with many
   gateway workers, recovery detection is therefore slow by design.

10. **No admin UI for prompts and datasets**, no A/B traffic splitting, no
    multi-step agent support, no prompt-template rendering with variables (the
    template is used verbatim as a system message), and no automatic cache
    warming.

11. **`modelgate eval` has no sampling or statistical significance testing.** A
    6-item dataset with a 0-tolerance quality gate will flap on any
    non-deterministic model. Set `temperature=0`, use a large dataset, or raise
    the tolerance.

12. **Admin authentication is a single shared bearer token.** No roles, no
    per-user audit trail, no rotation support. It is enough to keep the admin
    API closed, and no more than that.

---

## Project layout

```
src/modelgate/
  main.py              FastAPI app factory, health checks, error envelopes
  settings.py          environment configuration
  api/
    v1_chat.py         OpenAI-compatible chat completions (buffered + SSE)
    admin.py           tenants, keys, budgets, metrics for the dashboard
    security.py        key hashing, identity resolution, Redis-cached
    state.py           startup assembly of registry, caches, limiters
  routing/
    router.py          pure, deterministic selection with a readable reason
    config.py          task profiles and weights
  providers/
    base.py            Provider ABC and the retryable/non-retryable taxonomy
    fake.py            deterministic provider with fault injection
    openai_compat.py   any OpenAI-compatible HTTP endpoint
    registry.py        YAML loading and validation
  resilience/
    retry.py           full-jitter backoff
    circuit.py         Redis-backed breaker, derived state, gated probes
  cache/
    keys.py            canonical keys; isolation by construction
    exact.py           Redis exact cache
    semantic.py        pgvector semantic cache, scoped before the vector search
    embedder.py        pluggable: fastembed (production) | hashing (tests)
  budget/
    budget.py          atomic reserve/settle/release in Lua
    ratelimit.py       weighted two-bucket sliding window
  evaluation/
    runner.py          dataset execution and metrics
    assertions.py      deterministic checks + JSON Schema
    judge.py           optional LLM judge
    gates.py           absolute and relative regression gates
  telemetry/
    trace_store.py     durable traces and the spend ledger
    redact.py          prompt redaction
    otel.py            OpenTelemetry wiring
  db/
    models.py          SQLAlchemy 2.0 ORM
    migrations/        Alembic
  cli/main.py          serve, db, tenants, keys, prompts, datasets, eval
  static/dashboard.html

config/     providers.yaml · routing.yaml · production + bench examples
examples/   versioned dataset and prompt
scripts/    loadtest.py
tests/      187 tests against real PostgreSQL + Redis
```

## License

MIT - see [LICENSE](LICENSE).
