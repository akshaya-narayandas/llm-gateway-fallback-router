"""The gateway/router.

Routing behaviour
-----------------
- Providers are tried in configured priority order, filtered to those
  that support the requested model (model-based routing).
- Before calling a provider, one token is taken from that provider's
  token bucket. A rate-limited provider is *skipped* (recorded as a
  ``rate_limited`` attempt) and the next provider is tried.
- A retryable ProviderError (timeout, server error, upstream rate
  limit) falls back to the next provider.
- A non-retryable ProviderError (invalid request, auth, content
  filter) aborts immediately and is re-raised — no fallback.
- If every eligible provider fails or is rate-limited,
  AllProvidersFailedError is raised with all attempts attached.

All providers are mock/simulated; no real LLM API is called.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable

from .costs import CostTracker
from .models import (
    AllProvidersFailedError,
    Attempt,
    ChatRequest,
    ChatResponse,
    ProviderError,
    UnknownModelError,
)
from .providers import MockProvider
from .rate_limit import TokenBucket


class LLMGateway:
    """Routes normalised requests across mock providers with fallback."""

    def __init__(
        self,
        providers: Iterable[MockProvider],
        *,
        rate_limits: dict[str, TokenBucket] | None = None,
        default_capacity: float = 60.0,
        default_refill_per_second: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self._providers = list(providers)
        if not self._providers:
            raise ValueError("at least one mock provider is required")
        names = [p.name for p in self._providers]
        if len(set(names)) != len(names):
            raise ValueError(f"provider names must be unique, got {names}")
        supplied = rate_limits or {}
        unknown = set(supplied) - set(names)
        if unknown:
            raise ValueError(f"rate limits for unknown providers: {sorted(unknown)}")
        self._buckets: dict[str, TokenBucket] = {
            p.name: supplied.get(
                p.name,
                TokenBucket(
                    capacity=default_capacity,
                    refill_per_second=default_refill_per_second,
                    clock=clock,
                ),
            )
            for p in self._providers
        }
        self.costs = cost_tracker if cost_tracker is not None else CostTracker()

    @property
    def providers(self) -> tuple[MockProvider, ...]:
        """Configured mock providers, in priority order."""
        return tuple(self._providers)

    def bucket_for(self, provider_name: str) -> TokenBucket:
        return self._buckets[provider_name]

    def eligible_providers(self, model: str) -> list[MockProvider]:
        """Providers supporting ``model``, in priority order."""
        return [p for p in self._providers if p.supports(model)]

    def known_models(self) -> list[str]:
        models: list[str] = []
        for provider in self._providers:
            for model in provider.models:
                if model not in models:
                    models.append(model)
        return models

    def send(self, request: ChatRequest) -> ChatResponse:
        """Route one request, falling back across mock providers."""
        request.validate()
        eligible = self.eligible_providers(request.model)
        if not eligible:
            raise UnknownModelError(
                f"no mock provider supports model {request.model!r}; "
                f"known models: {self.known_models()}"
            )

        attempts: list[Attempt] = []
        for provider in eligible:
            if not self._buckets[provider.name].try_acquire():
                attempts.append(
                    Attempt(provider.name, "rate_limited", "token bucket empty")
                )
                continue
            try:
                reply = provider.complete(request)
            except ProviderError as exc:
                attempts.append(
                    Attempt(provider.name, "failed", exc.kind.value)
                )
                if not exc.is_retryable:
                    raise
                continue
            attempts.append(Attempt(provider.name, "success"))
            cost = self.costs.record(provider.name, request.model, reply.usage)
            return ChatResponse(
                text=reply.text,
                provider=provider.name,
                model=request.model,
                usage=reply.usage,
                cost_usd=cost,
                simulated_latency_ms=reply.simulated_latency_ms,
                attempts=tuple(attempts),
            )
        raise AllProvidersFailedError(request.model, attempts)

    def send_prompt(
        self, prompt: str, model: str, **kwargs: object
    ) -> ChatResponse:
        """Convenience wrapper building a ChatRequest for ``send``."""
        return self.send(ChatRequest(prompt=prompt, model=model, **kwargs))  # type: ignore[arg-type]
