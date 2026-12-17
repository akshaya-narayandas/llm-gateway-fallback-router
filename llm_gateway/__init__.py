"""llm-gateway-fallback-router.

A unified LLM gateway over mock/simulated providers only. No real LLM
API is called and no API keys are used anywhere in this project.
"""

from .costs import DEFAULT_MOCK_PRICES, CostTracker, ModelPrice
from .gateway import LLMGateway
from .models import (
    AllProvidersFailedError,
    Attempt,
    ChatRequest,
    ChatResponse,
    ErrorKind,
    GatewayError,
    InvalidRequestError,
    ProviderError,
    TokenUsage,
    UnknownModelError,
)
from .providers import MockProvider, approximate_token_count
from .rate_limit import TokenBucket

__all__ = [
    "DEFAULT_MOCK_PRICES",
    "AllProvidersFailedError",
    "Attempt",
    "ChatRequest",
    "ChatResponse",
    "CostTracker",
    "ErrorKind",
    "GatewayError",
    "InvalidRequestError",
    "LLMGateway",
    "MockProvider",
    "ModelPrice",
    "ProviderError",
    "TokenBucket",
    "TokenUsage",
    "UnknownModelError",
    "approximate_token_count",
]
