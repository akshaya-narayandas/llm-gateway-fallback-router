"""Simulated cost tracking.

Prices here are invented mock prices for demonstration and testing.
They are NOT real provider pricing. Cost is computed as
token counts multiplied by the mock price table, then accumulated
per provider and per model in memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import TokenUsage


@dataclass(frozen=True)
class ModelPrice:
    """Mock price for one model, in USD per 1,000 tokens."""

    input_per_1k_usd: float
    output_per_1k_usd: float

    def __post_init__(self) -> None:
        if self.input_per_1k_usd < 0 or self.output_per_1k_usd < 0:
            raise ValueError("mock prices must be >= 0")

    def cost_for(self, usage: TokenUsage) -> float:
        """Simulated cost in USD for the given token usage."""
        return (
            usage.input_tokens / 1000.0 * self.input_per_1k_usd
            + usage.output_tokens / 1000.0 * self.output_per_1k_usd
        )


# Invented, simulated prices — not real provider pricing.
DEFAULT_MOCK_PRICES: dict[str, ModelPrice] = {
    "mock-large": ModelPrice(input_per_1k_usd=0.010, output_per_1k_usd=0.030),
    "mock-small": ModelPrice(input_per_1k_usd=0.002, output_per_1k_usd=0.006),
    "mock-mini": ModelPrice(input_per_1k_usd=0.001, output_per_1k_usd=0.003),
}


@dataclass
class CostBucket:
    """Accumulated simulated cost and usage for one key."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class CostTracker:
    """Accumulates simulated costs per provider and per model."""

    prices: dict[str, ModelPrice] = field(
        default_factory=lambda: dict(DEFAULT_MOCK_PRICES)
    )
    _by_provider: dict[str, CostBucket] = field(default_factory=dict)
    _by_model: dict[str, CostBucket] = field(default_factory=dict)
    _total: CostBucket = field(default_factory=CostBucket)

    def price_for(self, model: str) -> ModelPrice:
        """Return the mock price for ``model`` or raise KeyError."""
        try:
            return self.prices[model]
        except KeyError:
            raise KeyError(f"no mock price configured for model {model!r}") from None

    def record(self, provider: str, model: str, usage: TokenUsage) -> float:
        """Record one completed request; return its simulated cost."""
        cost = self.price_for(model).cost_for(usage)
        for bucket in (
            self._by_provider.setdefault(provider, CostBucket()),
            self._by_model.setdefault(model, CostBucket()),
            self._total,
        ):
            bucket.requests += 1
            bucket.input_tokens += usage.input_tokens
            bucket.output_tokens += usage.output_tokens
            bucket.cost_usd += cost
        return cost

    @property
    def total(self) -> CostBucket:
        return self._total

    def by_provider(self) -> dict[str, CostBucket]:
        return dict(self._by_provider)

    def by_model(self) -> dict[str, CostBucket]:
        return dict(self._by_model)

    def summary_lines(self) -> list[str]:
        """Human-readable simulated-cost summary, one line per provider."""
        lines = [
            f"  {name}: {b.requests} request(s), "
            f"{b.input_tokens} in / {b.output_tokens} out tokens, "
            f"${b.cost_usd:.6f} (simulated)"
            for name, b in sorted(self._by_provider.items())
        ]
        lines.append(
            f"  TOTAL: {self._total.requests} request(s), "
            f"${self._total.cost_usd:.6f} (simulated mock pricing)"
        )
        return lines
