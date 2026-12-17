"""One-command demo: ``python -m llm_gateway.demo``.

Every provider below is a mock/simulated provider defined in code.
No real LLM API is called, no network request is made, and all prices
are invented simulated prices — not real provider pricing.
"""

from __future__ import annotations

from .gateway import LLMGateway
from .models import AllProvidersFailedError, ChatRequest
from .providers import MockProvider
from .rate_limit import TokenBucket


class ManualClock:
    """Deterministic clock the demo advances by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _show(label: str, gateway: LLMGateway, request: ChatRequest) -> None:
    print(f"\n{label}")
    print(f"  request: model={request.model!r} prompt={request.prompt!r}")
    try:
        response = gateway.send(request)
    except AllProvidersFailedError as exc:
        print(f"  error: {exc}")
        return
    trail = " -> ".join(
        f"{a.provider}:{a.outcome}" for a in response.attempts
    )
    print(f"  attempts: {trail}")
    print(f"  answered by: {response.provider} (mock provider)")
    print(f"  reply: {response.text}")
    print(
        f"  tokens: {response.usage.input_tokens} in / "
        f"{response.usage.output_tokens} out (approximate, simulated)"
    )
    print(f"  simulated cost: ${response.cost_usd:.6f} (mock pricing)")


def main() -> None:
    print("llm-gateway-fallback-router demo")
    print("All providers are MOCK/simulated — no real LLM API is called.")

    clock = ManualClock()
    # Primary mock provider fails its first call, so request 1 must fall
    # back. Its bucket holds only 2 tokens, refilling 1 per second of
    # (manual) clock time, which the last requests demonstrate.
    primary = MockProvider(
        "mock-primary", ["mock-large", "mock-small"], fail_first_n=1
    )
    backup = MockProvider("mock-backup", ["mock-large", "mock-small"])
    mini = MockProvider("mock-mini-provider", ["mock-mini"])
    gateway = LLMGateway(
        [primary, backup, mini],
        rate_limits={
            "mock-primary": TokenBucket(2, 1.0, clock=clock),
            "mock-backup": TokenBucket(10, 1.0, clock=clock),
            "mock-mini-provider": TokenBucket(10, 1.0, clock=clock),
        },
    )

    _show(
        "1) Primary fails (simulated) -> automatic fallback to backup",
        gateway,
        ChatRequest("Explain token buckets in one sentence", "mock-large"),
    )
    _show(
        "2) Primary recovered -> answers directly, no fallback",
        gateway,
        ChatRequest("What is a fallback router?", "mock-large"),
    )
    _show(
        "3) Model-based routing -> only the mini provider serves mock-mini",
        gateway,
        ChatRequest("Say hello", "mock-mini"),
    )
    _show(
        "4) Primary bucket empty -> rate-limited, skipped for backup",
        gateway,
        ChatRequest("One more question please", "mock-small"),
    )

    clock.now += 2.0
    print("\n   (manual clock advanced 2s; primary bucket refilled)")
    _show(
        "5) After refill -> primary answers again",
        gateway,
        ChatRequest("Final question", "mock-small"),
    )

    print("\nSimulated cost summary (mock pricing, not real provider pricing):")
    for line in gateway.costs.summary_lines():
        print(line)


if __name__ == "__main__":
    main()
