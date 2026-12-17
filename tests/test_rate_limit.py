"""Token-bucket tests using an injected manual clock (no real sleeps)."""

import math
import unittest

from llm_gateway import TokenBucket


class ManualClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class TokenBucketTests(unittest.TestCase):
    def test_starts_full_and_drains(self):
        bucket = TokenBucket(3, 1.0, clock=ManualClock())
        self.assertTrue(bucket.try_acquire())
        self.assertTrue(bucket.try_acquire())
        self.assertTrue(bucket.try_acquire())
        self.assertFalse(bucket.try_acquire())

    def test_refills_over_injected_time(self):
        clock = ManualClock()
        bucket = TokenBucket(2, 1.0, clock=clock)
        bucket.try_acquire()
        bucket.try_acquire()
        self.assertFalse(bucket.try_acquire())
        clock.now += 1.0
        self.assertTrue(bucket.try_acquire())
        self.assertFalse(bucket.try_acquire())

    def test_refill_is_capped_at_capacity(self):
        clock = ManualClock()
        bucket = TokenBucket(2, 10.0, clock=clock)
        bucket.try_acquire()
        clock.now += 100.0
        self.assertEqual(bucket.available_tokens, 2.0)

    def test_fractional_refill(self):
        clock = ManualClock()
        bucket = TokenBucket(10, 2.0, clock=clock)
        for _ in range(10):
            bucket.try_acquire()
        clock.now += 0.25  # 0.5 tokens: not enough for one request
        self.assertFalse(bucket.try_acquire())
        clock.now += 0.25  # 1.0 token total
        self.assertTrue(bucket.try_acquire())

    def test_multi_token_acquire(self):
        bucket = TokenBucket(5, 0.0, clock=ManualClock())
        self.assertTrue(bucket.try_acquire(3))
        self.assertFalse(bucket.try_acquire(3))
        self.assertTrue(bucket.try_acquire(2))

    def test_time_until_available(self):
        clock = ManualClock()
        bucket = TokenBucket(2, 0.5, clock=clock)
        self.assertEqual(bucket.time_until_available(), 0.0)
        bucket.try_acquire()
        bucket.try_acquire()
        self.assertAlmostEqual(bucket.time_until_available(), 2.0)
        clock.now += 1.0
        self.assertAlmostEqual(bucket.time_until_available(), 1.0)

    def test_time_until_available_never_when_no_refill(self):
        bucket = TokenBucket(1, 0.0, clock=ManualClock())
        bucket.try_acquire()
        self.assertTrue(math.isinf(bucket.time_until_available()))

    def test_time_until_available_beyond_capacity_is_infinite(self):
        bucket = TokenBucket(2, 1.0, clock=ManualClock())
        self.assertTrue(math.isinf(bucket.time_until_available(3)))

    def test_clock_moving_backwards_grants_nothing(self):
        clock = ManualClock()
        bucket = TokenBucket(1, 1.0, clock=clock)
        bucket.try_acquire()
        clock.now -= 50.0
        self.assertFalse(bucket.try_acquire())
        self.assertEqual(bucket.available_tokens, 0.0)

    def test_invalid_configuration_rejected(self):
        for capacity, refill in ((0, 1.0), (-1, 1.0), (1, -0.5)):
            with self.subTest(capacity=capacity, refill=refill):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity, refill)

    def test_non_positive_acquire_rejected(self):
        bucket = TokenBucket(1, 1.0, clock=ManualClock())
        for tokens in (0, -1):
            with self.subTest(tokens=tokens):
                with self.assertRaises(ValueError):
                    bucket.try_acquire(tokens)


if __name__ == "__main__":
    unittest.main()
