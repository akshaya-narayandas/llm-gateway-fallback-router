"""Cost-tracking and MockProvider tests.

All prices are simulated mock prices, not real provider pricing, and
all providers are mock/simulated — no real LLM API is called.
"""

import unittest

from llm_gateway import (
    ChatRequest,
    CostTracker,
    ErrorKind,
    LLMGateway,
    MockProvider,
    ModelPrice,
    ProviderError,
    TokenUsage,
    approximate_token_count,
)


class TokenUsageTests(unittest.TestCase):
    def test_total_tokens(self):
        self.assertEqual(TokenUsage(3, 4).total_tokens, 7)

    def test_zero_tokens_allowed(self):
        usage = TokenUsage(0, 0)
        self.assertEqual(usage.total_tokens, 0)

    def test_negative_tokens_rejected(self):
        for args in ((-1, 0), (0, -1)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    TokenUsage(*args)

    def test_non_integer_tokens_rejected(self):
        for args in ((1.5, 0), (0, "3"), (True, 0)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    TokenUsage(*args)


class CostTests(unittest.TestCase):
    def test_model_price_math(self):
        price = ModelPrice(input_per_1k_usd=0.010, output_per_1k_usd=0.030)
        # 2000 in * $0.010/1k + 1000 out * $0.030/1k = $0.05
        self.assertAlmostEqual(price.cost_for(TokenUsage(2000, 1000)), 0.05)

    def test_zero_usage_costs_zero(self):
        price = ModelPrice(0.01, 0.03)
        self.assertEqual(price.cost_for(TokenUsage(0, 0)), 0.0)

    def test_negative_price_rejected(self):
        with self.assertRaises(ValueError):
            ModelPrice(-0.01, 0.03)

    def test_tracker_accumulates_per_provider_and_model(self):
        tracker = CostTracker()
        tracker.record("a", "mock-large", TokenUsage(1000, 1000))
        tracker.record("a", "mock-small", TokenUsage(1000, 0))
        tracker.record("b", "mock-large", TokenUsage(0, 1000))
        self.assertEqual(tracker.total.requests, 3)
        self.assertEqual(tracker.by_provider()["a"].requests, 2)
        self.assertEqual(tracker.by_model()["mock-large"].requests, 2)
        self.assertAlmostEqual(
            tracker.total.cost_usd,
            sum(b.cost_usd for b in tracker.by_provider().values()),
        )

    def test_tracker_unknown_model_price_raises(self):
        with self.assertRaises(KeyError):
            CostTracker().record("a", "unpriced-model", TokenUsage(1, 1))

    def test_gateway_accumulates_costs_across_requests(self):
        gw = LLMGateway([MockProvider("a", ["mock-large", "mock-mini"])])
        r1 = gw.send_prompt("hello world", "mock-large")
        r2 = gw.send_prompt("hello again world", "mock-mini")
        self.assertEqual(gw.costs.total.requests, 2)
        self.assertAlmostEqual(
            gw.costs.total.cost_usd, r1.cost_usd + r2.cost_usd
        )
        self.assertEqual(
            set(gw.costs.by_model()), {"mock-large", "mock-mini"}
        )

    def test_summary_lines_mention_simulated(self):
        tracker = CostTracker()
        tracker.record("a", "mock-mini", TokenUsage(10, 10))
        lines = tracker.summary_lines()
        self.assertTrue(any("TOTAL" in line for line in lines))
        self.assertTrue(all("simulated" in line for line in lines))


class MockProviderTests(unittest.TestCase):
    def test_deterministic_reply(self):
        provider = MockProvider("a", ["mock-large"])
        req = ChatRequest("same prompt", "mock-large")
        self.assertEqual(provider.complete(req).text,
                         provider.complete(req).text)

    def test_always_fail_raises_classified_error(self):
        provider = MockProvider(
            "a", ["mock-large"], always_fail=True,
            failure_kind=ErrorKind.TIMEOUT,
        )
        with self.assertRaises(ProviderError) as ctx:
            provider.complete(ChatRequest("hi", "mock-large"))
        self.assertTrue(ctx.exception.is_retryable)
        self.assertEqual(provider.call_count, 1)

    def test_error_kind_retryable_classification(self):
        retryable = {
            ErrorKind.TIMEOUT,
            ErrorKind.SERVER_ERROR,
            ErrorKind.UPSTREAM_RATE_LIMIT,
        }
        for kind in ErrorKind:
            with self.subTest(kind=kind):
                self.assertEqual(kind.is_retryable, kind in retryable)

    def test_supports_only_configured_models(self):
        provider = MockProvider("a", ["mock-large"])
        self.assertTrue(provider.supports("mock-large"))
        self.assertFalse(provider.supports("mock-mini"))

    def test_invalid_provider_configuration_rejected(self):
        with self.assertRaises(ValueError):
            MockProvider("", ["mock-large"])
        with self.assertRaises(ValueError):
            MockProvider("a", [])
        with self.assertRaises(ValueError):
            MockProvider("a", ["mock-large"], fail_first_n=-1)

    def test_approximate_token_count(self):
        self.assertEqual(approximate_token_count(""), 0)
        self.assertEqual(approximate_token_count("one"), 1)
        self.assertEqual(approximate_token_count("  a  b\tc\n"), 3)

    def test_simulated_latency_reported_without_sleeping(self):
        provider = MockProvider(
            "a", ["mock-large"], simulated_latency_ms=42.0
        )
        reply = provider.complete(ChatRequest("hi", "mock-large"))
        self.assertEqual(reply.simulated_latency_ms, 42.0)


if __name__ == "__main__":
    unittest.main()
