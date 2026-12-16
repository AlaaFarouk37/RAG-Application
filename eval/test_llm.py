from types import SimpleNamespace

import pytest

from eval.llm import (
    CallCapReached,
    CallStats,
    FailFastRateLimiter,
    ProviderStopped,
    is_daily_quota_error,
)


def test_call_cap_blocks_network_request_before_counting_it():
    stats = CallStats(max_calls=1)
    stats.reserve_request()
    with pytest.raises(CallCapReached, match="cap reached"):
        stats.reserve_request()
    assert stats.calls == 1


@pytest.mark.parametrize(
    "message",
    ["daily quota exceeded", "RESOURCE_EXHAUSTED", "quota exceeded"],
)
def test_daily_quota_errors_are_detected(message):
    assert is_daily_quota_error(RuntimeError(message))


def test_provider_error_stops_before_rate_limiter_waits():
    stats = CallStats(max_calls=3)
    stats.observe_response(SimpleNamespace(status_code=400))
    limiter = FailFastRateLimiter(stats, requests_per_second=1)
    with pytest.raises(ProviderStopped, match="HTTP 400"):
        limiter.acquire()
