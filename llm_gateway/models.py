"""Unified request/response types for the gateway.

All providers in this project are mock/simulated providers defined in
code. No real LLM API is called and no API key is required or used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ErrorKind(Enum):
    """Classification of a (simulated) provider failure.

    Retryable kinds allow the gateway to fall back to the next provider.
    Non-retryable kinds abort immediately, because retrying the same
    request elsewhere would not fix the underlying problem (for example,
    a malformed request or a content-policy rejection).
    """

    TIMEOUT = "timeout"
    SERVER_ERROR = "server_error"
    UPSTREAM_RATE_LIMIT = "upstream_rate_limit"
    INVALID_REQUEST = "invalid_request"
    AUTH_ERROR = "auth_error"
    CONTENT_FILTER = "content_filter"

    @property
    def is_retryable(self) -> bool:
        """Return True when falling back to another provider may help."""
        return self in {
            ErrorKind.TIMEOUT,
            ErrorKind.SERVER_ERROR,
            ErrorKind.UPSTREAM_RATE_LIMIT,
        }


class GatewayError(Exception):
    """Base class for all gateway errors."""


class InvalidRequestError(GatewayError):
    """Raised when a request fails validation before routing."""


class UnknownModelError(GatewayError):
    """Raised when no configured mock provider supports the model."""


class ProviderError(GatewayError):
    """A simulated failure raised by a MockProvider."""

    def __init__(self, provider: str, kind: ErrorKind, message: str) -> None:
        super().__init__(f"{provider}: {kind.value}: {message}")
        self.provider = provider
        self.kind = kind
        self.message = message

    @property
    def is_retryable(self) -> bool:
        return self.kind.is_retryable


@dataclass(frozen=True)
class Attempt:
    """Record of one provider attempt made by the gateway."""

    provider: str
    outcome: str  # "success", "failed", or "rate_limited"
    detail: str = ""


class AllProvidersFailedError(GatewayError):
    """Raised when every eligible mock provider failed or was skipped.

    Carries the per-provider ``attempts`` so callers can see exactly why
    each provider did not answer.
    """

    def __init__(self, model: str, attempts: list[Attempt]) -> None:
        self.model = model
        self.attempts = list(attempts)
        summary = "; ".join(
            f"{a.provider}={a.outcome}" + (f" ({a.detail})" if a.detail else "")
            for a in self.attempts
        ) or "no eligible providers"
        super().__init__(
            f"All mock providers failed for model {model!r}: {summary}"
        )


@dataclass(frozen=True)
class TokenUsage:
    """Simulated token counts for one request.

    Counts produced by MockProvider are approximate (word-based), not the
    output of a real tokenizer.
    """

    input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        for name, value in (
            ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int, got {value!r}")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class ChatRequest:
    """One normalised chat request, independent of any provider."""

    prompt: str
    model: str
    max_tokens: int = 256
    temperature: float = 0.7

    def validate(self) -> None:
        """Raise InvalidRequestError if the request is not routable."""
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise InvalidRequestError("prompt must be a non-empty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise InvalidRequestError("model must be a non-empty string")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise InvalidRequestError("max_tokens must be an int")
        if self.max_tokens <= 0:
            raise InvalidRequestError("max_tokens must be > 0")
        if not 0.0 <= self.temperature <= 2.0:
            raise InvalidRequestError("temperature must be between 0.0 and 2.0")


@dataclass(frozen=True)
class ChatResponse:
    """One normalised response, whichever mock provider produced it."""

    text: str
    provider: str
    model: str
    usage: TokenUsage
    cost_usd: float
    simulated_latency_ms: float
    attempts: tuple[Attempt, ...] = field(default_factory=tuple)

    @property
    def used_fallback(self) -> bool:
        """True when at least one provider was tried before the winner."""
        return len(self.attempts) > 1
