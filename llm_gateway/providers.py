"""Mock providers.

Every provider in this project is a deterministic, simulated provider
defined in code. No real LLM API is called, no network request is made,
and no API key exists. Failure and latency are controllable flags so
fallback behaviour can be tested deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import ChatRequest, ErrorKind, ProviderError, TokenUsage


@dataclass(frozen=True)
class ProviderReply:
    """Raw reply from a MockProvider, before gateway normalisation."""

    text: str
    usage: TokenUsage
    simulated_latency_ms: float


def approximate_token_count(text: str) -> int:
    """Approximate token count: whitespace-separated words.

    This is a simulated stand-in for a real tokenizer, deliberately
    simple and deterministic. Empty text counts as zero.
    """
    return len(text.split())


class MockProvider:
    """A simulated LLM provider — no real LLM API is called.

    Parameters control deterministic behaviour for tests and demos:

    - ``fail_first_n``: fail the first N calls, then succeed.
    - ``always_fail``: fail every call.
    - ``failure_kind``: which ErrorKind simulated failures raise.
    - ``simulated_latency_ms``: reported latency; nothing ever sleeps.
    """

    def __init__(
        self,
        name: str,
        models: tuple[str, ...] | list[str],
        *,
        fail_first_n: int = 0,
        always_fail: bool = False,
        failure_kind: ErrorKind = ErrorKind.SERVER_ERROR,
        simulated_latency_ms: float = 12.0,
    ) -> None:
        if not name or not name.strip():
            raise ValueError("provider name must be non-empty")
        if not models:
            raise ValueError("provider must support at least one model")
        if fail_first_n < 0:
            raise ValueError("fail_first_n must be >= 0")
        if simulated_latency_ms < 0:
            raise ValueError("simulated_latency_ms must be >= 0")
        self.name = name
        self.models = tuple(models)
        self.fail_first_n = fail_first_n
        self.always_fail = always_fail
        self.failure_kind = failure_kind
        self.simulated_latency_ms = float(simulated_latency_ms)
        self.call_count = 0

    def supports(self, model: str) -> bool:
        return model in self.models

    def complete(self, request: ChatRequest) -> ProviderReply:
        """Return a deterministic simulated reply, or raise ProviderError."""
        self.call_count += 1
        if self.always_fail or self.call_count <= self.fail_first_n:
            raise ProviderError(
                self.name,
                self.failure_kind,
                f"simulated {self.failure_kind.value} from mock provider "
                f"(call #{self.call_count})",
            )
        text = (
            f"[{self.name} mock reply] Simulated answer to: "
            f"{request.prompt.strip()}"
        )
        # Respect max_tokens in the simulated output token count.
        output_tokens = min(approximate_token_count(text), request.max_tokens)
        usage = TokenUsage(
            input_tokens=approximate_token_count(request.prompt),
            output_tokens=output_tokens,
        )
        return ProviderReply(
            text=text,
            usage=usage,
            simulated_latency_ms=self.simulated_latency_ms,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"MockProvider(name={self.name!r}, models={self.models!r})"
