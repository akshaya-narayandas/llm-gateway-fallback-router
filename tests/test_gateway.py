"""Tests for routing, fallback, and failure classification.

All providers are mock/simulated; no real LLM API is called.
"""

import unittest

from llm_gateway import (
    AllProvidersFailedError,
    ChatRequest,
    ErrorKind,
    InvalidRequestError,
    LLMGateway,
    MockProvider,
    ProviderError,
    TokenBucket,
    UnknownModelError,
)


class ManualClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make_gateway(*providers, **kwargs):
    return LLMGateway(list(providers), **kwargs)


class HappyPathTests(unittest.TestCase):
    def test_primary_provider_answers(self):
        gw = make_gateway(
            MockProvider("a", ["mock-large"]),
            MockProvider("b", ["mock-large"]),
        )
        resp = gw.send_prompt("hello there", "mock-large")
        self.assertEqual(resp.provider, "a")
        self.assertFalse(resp.used_fallback)
        self.assertEqual(len(resp.attempts), 1)
        self.assertEqual(resp.attempts[0].outcome, "success")

    def test_response_is_normalised_across_providers(self):
        gw = make_gateway(MockProvider("only", ["mock-small"]))
        resp = gw.send(ChatRequest("count my words please", "mock-small"))
        self.assertEqual(resp.model, "mock-small")
        self.assertIn("mock reply", resp.text)
        self.assertEqual(resp.usage.input_tokens, 4)
        self.assertGreater(resp.usage.output_tokens, 0)
        self.assertGreater(resp.cost_usd, 0)

    def test_priority_order_is_respected(self):
        gw = make_gateway(
            MockProvider("first", ["mock-large"]),
            MockProvider("second", ["mock-large"]),
            MockProvider("third", ["mock-large"]),
        )
        self.assertEqual(
            [p.name for p in gw.eligible_providers("mock-large")],
            ["first", "second", "third"],
        )

    def test_model_based_routing_skips_unsupported_providers(self):
        gw = make_gateway(
            MockProvider("big", ["mock-large"]),
            MockProvider("tiny", ["mock-mini"]),
        )
        resp = gw.send_prompt("hi", "mock-mini")
        self.assertEqual(resp.provider, "tiny")
        self.assertEqual(gw.known_models(), ["mock-large", "mock-mini"])

    def test_send_prompt_passes_options(self):
        gw = make_gateway(MockProvider("a", ["mock-large"]))
        resp = gw.send_prompt("hi", "mock-large", max_tokens=3)
        self.assertLessEqual(resp.usage.output_tokens, 3)


class FallbackTests(unittest.TestCase):
    def test_retryable_failure_falls_back(self):
        gw = make_gateway(
            MockProvider("a", ["mock-large"], fail_first_n=1),
            MockProvider("b", ["mock-large"]),
        )
        resp = gw.send_prompt("hello", "mock-large")
        self.assertEqual(resp.provider, "b")
        self.assertTrue(resp.used_fallback)
        self.assertEqual(
            [(a.provider, a.outcome) for a in resp.attempts],
            [("a", "failed"), ("b", "success")],
        )

    def test_provider_recovers_after_fail_first_n(self):
        gw = make_gateway(
            MockProvider("a", ["mock-large"], fail_first_n=1),
            MockProvider("b", ["mock-large"]),
        )
        self.assertEqual(gw.send_prompt("one", "mock-large").provider, "b")
        self.assertEqual(gw.send_prompt("two", "mock-large").provider, "a")

    def test_timeout_and_upstream_rate_limit_are_retryable(self):
        for kind in (ErrorKind.TIMEOUT, ErrorKind.UPSTREAM_RATE_LIMIT):
            with self.subTest(kind=kind):
                gw = make_gateway(
                    MockProvider("a", ["mock-large"], always_fail=True,
                                 failure_kind=kind),
                    MockProvider("b", ["mock-large"]),
                )
                self.assertEqual(
                    gw.send_prompt("hi", "mock-large").provider, "b"
                )

    def test_non_retryable_failure_does_not_fall_back(self):
        backup = MockProvider("b", ["mock-large"])
        gw = make_gateway(
            MockProvider("a", ["mock-large"], always_fail=True,
                         failure_kind=ErrorKind.CONTENT_FILTER),
            backup,
        )
        with self.assertRaises(ProviderError) as ctx:
            gw.send_prompt("hi", "mock-large")
        self.assertEqual(ctx.exception.kind, ErrorKind.CONTENT_FILTER)
        self.assertFalse(ctx.exception.is_retryable)
        self.assertEqual(backup.call_count, 0)

    def test_all_providers_fail_raises_aggregated_error(self):
        gw = make_gateway(
            MockProvider("a", ["mock-large"], always_fail=True),
            MockProvider("b", ["mock-large"], always_fail=True,
                         failure_kind=ErrorKind.TIMEOUT),
        )
        with self.assertRaises(AllProvidersFailedError) as ctx:
            gw.send_prompt("hi", "mock-large")
        self.assertEqual(len(ctx.exception.attempts), 2)
        self.assertIn("a=failed", str(ctx.exception))
        self.assertIn("b=failed", str(ctx.exception))

    def test_failed_requests_do_not_record_cost(self):
        gw = make_gateway(
            MockProvider("a", ["mock-large"], always_fail=True)
        )
        with self.assertRaises(AllProvidersFailedError):
            gw.send_prompt("hi", "mock-large")
        self.assertEqual(gw.costs.total.requests, 0)
        self.assertEqual(gw.costs.total.cost_usd, 0.0)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.gw = make_gateway(MockProvider("a", ["mock-large"]))

    def test_empty_prompt_rejected(self):
        for prompt in ("", "   ", "\n\t"):
            with self.subTest(prompt=prompt):
                with self.assertRaises(InvalidRequestError):
                    self.gw.send_prompt(prompt, "mock-large")

    def test_unknown_model_rejected_with_known_models_listed(self):
        with self.assertRaises(UnknownModelError) as ctx:
            self.gw.send_prompt("hi", "no-such-model")
        self.assertIn("mock-large", str(ctx.exception))

    def test_non_positive_max_tokens_rejected(self):
        for value in (0, -5):
            with self.subTest(value=value):
                with self.assertRaises(InvalidRequestError):
                    self.gw.send(
                        ChatRequest("hi", "mock-large", max_tokens=value)
                    )

    def test_temperature_out_of_range_rejected(self):
        for value in (-0.1, 2.1):
            with self.subTest(value=value):
                with self.assertRaises(InvalidRequestError):
                    self.gw.send(
                        ChatRequest("hi", "mock-large", temperature=value)
                    )

    def test_empty_model_rejected(self):
        with self.assertRaises(InvalidRequestError):
            self.gw.send_prompt("hi", "  ")

    def test_gateway_requires_a_provider(self):
        with self.assertRaises(ValueError):
            LLMGateway([])

    def test_duplicate_provider_names_rejected(self):
        with self.assertRaises(ValueError):
            make_gateway(
                MockProvider("a", ["mock-large"]),
                MockProvider("a", ["mock-small"]),
            )

    def test_rate_limit_for_unknown_provider_rejected(self):
        with self.assertRaises(ValueError):
            make_gateway(
                MockProvider("a", ["mock-large"]),
                rate_limits={"ghost": TokenBucket(1, 1.0)},
            )


class GatewayRateLimitTests(unittest.TestCase):
    def test_rate_limited_provider_is_skipped_for_next(self):
        clock = ManualClock()
        gw = make_gateway(
            MockProvider("a", ["mock-large"]),
            MockProvider("b", ["mock-large"]),
            rate_limits={
                "a": TokenBucket(1, 0.0, clock=clock),
                "b": TokenBucket(10, 0.0, clock=clock),
            },
        )
        self.assertEqual(gw.send_prompt("one", "mock-large").provider, "a")
        resp = gw.send_prompt("two", "mock-large")
        self.assertEqual(resp.provider, "b")
        self.assertEqual(resp.attempts[0].outcome, "rate_limited")

    def test_all_rate_limited_raises_aggregated_error(self):
        clock = ManualClock()
        gw = make_gateway(
            MockProvider("a", ["mock-large"]),
            rate_limits={"a": TokenBucket(1, 0.0, clock=clock)},
        )
        gw.send_prompt("one", "mock-large")
        with self.assertRaises(AllProvidersFailedError) as ctx:
            gw.send_prompt("two", "mock-large")
        self.assertEqual(ctx.exception.attempts[0].outcome, "rate_limited")

    def test_bucket_refill_lets_provider_answer_again(self):
        clock = ManualClock()
        gw = make_gateway(
            MockProvider("a", ["mock-large"]),
            rate_limits={"a": TokenBucket(1, 1.0, clock=clock)},
        )
        gw.send_prompt("one", "mock-large")
        with self.assertRaises(AllProvidersFailedError):
            gw.send_prompt("two", "mock-large")
        clock.now += 1.0
        self.assertEqual(gw.send_prompt("three", "mock-large").provider, "a")


if __name__ == "__main__":
    unittest.main()
