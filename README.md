# llm-gateway-fallback-router

A unified LLM gateway with provider fallback routing, per-provider token-bucket rate limiting, and simulated cost tracking — built over mock providers only.

> **Mock providers only:** every provider in this project is a deterministic, simulated provider defined in code (`MockProvider`). **No real LLM API is called**, no network request is made, and no API keys are used or needed. All prices are invented simulated/mock pricing, not real provider pricing.

## What it does

- **Unified format** — one `ChatRequest` / `ChatResponse` shape, normalised across providers, including token usage, simulated cost, simulated latency, and the list of attempts made.
- **Routing** — providers are tried in configured priority order, filtered to those that support the requested model (model-based routing). An unknown model raises `UnknownModelError` listing the known models.
- **Automatic fallback with failure classification** — retryable simulated failures (timeout, server error, upstream rate limit) fall back to the next provider. Non-retryable failures (invalid request, auth error, content filter) abort immediately and are re-raised, because retrying elsewhere would not fix them. If every eligible provider fails or is skipped, `AllProvidersFailedError` aggregates every attempt.
- **Per-provider rate limiting** — a token bucket per provider with an injectable clock (tests advance time manually; nothing sleeps). A rate-limited provider is skipped and the next provider is tried.
- **Simulated cost tracking** — per-request token counts × an invented mock price table (`DEFAULT_MOCK_PRICES`), accumulated per provider and per model in memory.
- **Controllable mock providers** — `fail_first_n`, `always_fail`, `failure_kind`, and `simulated_latency_ms` flags make failure and latency deterministic for tests and demos.

## Architecture

```mermaid
flowchart TD
    A[ChatRequest<br/>prompt + model] --> B[Validate request]
    B --> C[Filter providers<br/>by model, priority order]
    C --> D{Token bucket<br/>has a token?}
    D -- no: rate_limited, skip --> C
    D -- yes --> E[MockProvider.complete<br/>simulated, no real API call]
    E -- success --> F[Normalise ChatResponse<br/>+ record simulated cost]
    E -- retryable failure --> C
    E -- non-retryable failure --> G[Re-raise ProviderError]
    C -- none left --> H[AllProvidersFailedError<br/>with all attempts]
```

## How to run

Python 3.11+, standard library only — nothing to install.

```bash
# Demo (mock providers, shows fallback + rate limiting + cost summary)
python -m llm_gateway.demo

# Tests (51 tests)
python -m unittest discover -s tests -v
```

## Example usage

```python
from llm_gateway import LLMGateway, MockProvider

gateway = LLMGateway([
    MockProvider("mock-primary", ["mock-large"], fail_first_n=1),
    MockProvider("mock-backup", ["mock-large"]),
])

response = gateway.send_prompt("Explain token buckets", "mock-large")
print(response.provider)        # mock-backup (primary failed, fell back)
print(response.used_fallback)   # True
print(response.cost_usd)        # simulated cost from the mock price table
print(gateway.costs.summary_lines())
```

## Demo output

Real captured output of `python -m llm_gateway.demo`:

```text
llm-gateway-fallback-router demo
All providers are MOCK/simulated — no real LLM API is called.

1) Primary fails (simulated) -> automatic fallback to backup
  request: model='mock-large' prompt='Explain token buckets in one sentence'
  attempts: mock-primary:failed -> mock-backup:success
  answered by: mock-backup (mock provider)
  reply: [mock-backup mock reply] Simulated answer to: Explain token buckets in one sentence
  tokens: 6 in / 12 out (approximate, simulated)
  simulated cost: $0.000420 (mock pricing)

2) Primary recovered -> answers directly, no fallback
  request: model='mock-large' prompt='What is a fallback router?'
  attempts: mock-primary:success
  answered by: mock-primary (mock provider)
  reply: [mock-primary mock reply] Simulated answer to: What is a fallback router?
  tokens: 5 in / 11 out (approximate, simulated)
  simulated cost: $0.000380 (mock pricing)

3) Model-based routing -> only the mini provider serves mock-mini
  request: model='mock-mini' prompt='Say hello'
  attempts: mock-mini-provider:success
  answered by: mock-mini-provider (mock provider)
  reply: [mock-mini-provider mock reply] Simulated answer to: Say hello
  tokens: 2 in / 8 out (approximate, simulated)
  simulated cost: $0.000026 (mock pricing)

4) Primary bucket empty -> rate-limited, skipped for backup
  request: model='mock-small' prompt='One more question please'
  attempts: mock-primary:rate_limited -> mock-backup:success
  answered by: mock-backup (mock provider)
  reply: [mock-backup mock reply] Simulated answer to: One more question please
  tokens: 4 in / 10 out (approximate, simulated)
  simulated cost: $0.000068 (mock pricing)

   (manual clock advanced 2s; primary bucket refilled)

5) After refill -> primary answers again
  request: model='mock-small' prompt='Final question'
  attempts: mock-primary:success
  answered by: mock-primary (mock provider)
  reply: [mock-primary mock reply] Simulated answer to: Final question
  tokens: 2 in / 8 out (approximate, simulated)
  simulated cost: $0.000052 (mock pricing)

Simulated cost summary (mock pricing, not real provider pricing):
  mock-backup: 2 request(s), 10 in / 22 out tokens, $0.000488 (simulated)
  mock-mini-provider: 1 request(s), 2 in / 8 out tokens, $0.000026 (simulated)
  mock-primary: 2 request(s), 7 in / 19 out tokens, $0.000432 (simulated)
  TOTAL: 5 request(s), $0.000946 (simulated mock pricing)
```

## Tests

51 unit tests (`unittest`, standard library only) covering happy paths, response normalisation, cost accumulation, empty-prompt and unknown-model rejection, zero/negative token counts, token-bucket refill over injected time, fallback on retryable failure, no fallback on non-retryable failure, rate-limited providers being skipped, and the aggregated all-providers-failed error. They run fast with an injected clock — no real sleeps.

## Project layout

```text
llm_gateway/
  models.py      unified request/response types, error classification
  providers.py   MockProvider (simulated; no real LLM API is called)
  rate_limit.py  token bucket with injectable clock
  costs.py       simulated mock price table + cost tracker
  gateway.py     routing, fallback, rate-limit skipping
  demo.py        python -m llm_gateway.demo
tests/           unittest suite (51 tests)
```

## Limitations

- **Mock providers only** — replies are deterministic simulated text; there are no real LLM API calls, no streaming, and no API keys.
- **In-memory state** — rate-limit buckets and cost totals live in the process and reset on restart; there is no persistence or multi-process coordination.
- **Approximate token counting** — token counts are whitespace word counts, a simulated stand-in for a real tokenizer.
- **Simulated pricing and latency** — prices are invented for demonstration and latency is a reported number; nothing actually sleeps or is billed.
- This is a learning/portfolio project demonstrating gateway mechanics, not a production gateway.

## License

MIT — see [LICENSE](LICENSE).
