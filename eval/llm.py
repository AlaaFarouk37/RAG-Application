"""Rate-limited, cached generation models and local-only embeddings for evals."""

import atexit
import os
import threading
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from dotenv import load_dotenv
import httpx
from langchain_community.cache import SQLiteCache
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.globals import set_llm_cache
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class CallCapReached(RuntimeError):
    """Raised before sending a request beyond the configured run cap."""


class ProviderStopped(RuntimeError):
    """Raised after a provider error makes further calls unsafe."""


class CacheMiss(RuntimeError):
    """Raised when cache-only execution would otherwise send an HTTP request."""


class CallStats(BaseCallbackHandler):
    def __init__(self, max_calls):
        self.max_calls = max_calls
        self.calls = self.cache_hits = self.failures = self.retries = 0
        self.model_runs = 0
        self.transform_failures = 0
        self.fatal_error = None
        self._lock = threading.Lock()
        self._reported = False

    def reserve_request(self, request=None):
        with self._lock:
            if self.fatal_error:
                raise ProviderStopped(self.fatal_error)
            if self.calls >= self.max_calls:
                raise CallCapReached("cap reached, run again later")
            self.calls += 1

    async def reserve_async_request(self, request=None):
        self.reserve_request(request)

    def on_chat_model_start(self, serialized, messages, **kwargs):
        with self._lock:
            self.model_runs += 1

    def on_llm_error(self, error, **kwargs):
        with self._lock:
            self.failures += 1
            status = getattr(error, "status_code", None)
            if status in {400, 401, 403}:
                self.fatal_error = (
                    f"Provider rejected the request (HTTP {status}); "
                    "check the local endpoint, model, and API key."
                )
            elif is_daily_quota_error(error):
                self.fatal_error = "The provider's daily quota is exhausted."

    def observe_response(self, response):
        if response.status_code in {400, 401, 403}:
            with self._lock:
                self.fatal_error = (
                    f"Provider rejected the request (HTTP {response.status_code}); "
                    "check the local endpoint, model, and API key."
                )

    async def observe_async_response(self, response):
        self.observe_response(response)

    def ensure_active(self):
        with self._lock:
            if self.fatal_error:
                raise ProviderStopped(self.fatal_error)

    def report(self):
        with self._lock:
            if self._reported:
                return
            actual_runs = max(0, self.model_runs - self.cache_hits)
            self.retries = max(0, self.calls - actual_runs)
            self._reported = True
            print(
                f"LLM calls: {self.calls}; cache hits: {self.cache_hits}; "
                f"retries: {self.retries}; failures: {self.failures}"
            )


class CountingSQLiteCache(SQLiteCache):
    def __init__(self, database_path, stats):
        super().__init__(database_path=database_path)
        self.stats = stats

    def lookup(self, prompt, llm_string):
        result = super().lookup(prompt, llm_string)
        if result is not None:
            with self.stats._lock:
                self.stats.cache_hits += 1
        return result


class FailFastRateLimiter(InMemoryRateLimiter):
    def __init__(self, stats, requests_per_second):
        super().__init__(
            requests_per_second=requests_per_second,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        )
        self.stats = stats

    def acquire(self, *, blocking=True):
        self.stats.ensure_active()
        return super().acquire(blocking=blocking)

    async def aacquire(self, *, blocking=True):
        self.stats.ensure_active()
        return await super().aacquire(blocking=blocking)


def _required(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Set {name} in the environment or .env file.")
    return value


def _positive_int(name, default=None):
    value = os.getenv(name, str(default) if default is not None else "")
    try:
        parsed = int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive integer.") from exc
    if parsed < 1:
        raise RuntimeError(f"{name} must be a positive integer.")
    return parsed


def build_models(cache_only=False):
    model = _required("EVAL_LLM_MODEL")
    base_url = _required("EVAL_LLM_BASE_URL")
    api_key = _required("EVAL_LLM_API_KEY")
    rpm = _positive_int("EVAL_RPM")
    max_calls = _positive_int("EVAL_MAX_CALLS_PER_RUN")
    call_timeout = _positive_int("EVAL_CALL_TIMEOUT_SECONDS", default=60)
    max_retries = _positive_int("EVAL_MAX_RETRIES", default=2)
    _positive_int("EVAL_MAX_WORKERS", default=1)
    stats = CallStats(max_calls)

    def block_uncached_request(request):
        if cache_only:
            raise CacheMiss("cache miss; outbound request blocked")

    async def block_uncached_async_request(request):
        if cache_only:
            raise CacheMiss("cache miss; outbound request blocked")

    sync_client = httpx.Client(
        timeout=call_timeout,
        event_hooks={
            "request": [block_uncached_request, stats.reserve_request],
            "response": [stats.observe_response],
        },
    )
    async_client = httpx.AsyncClient(
        timeout=call_timeout,
        event_hooks={
            "request": [block_uncached_async_request, stats.reserve_async_request],
            "response": [stats.observe_async_response],
        },
    )
    limiter = FailFastRateLimiter(stats, requests_per_second=rpm / 60)
    cache_path = ROOT / "eval" / "data" / "llm_cache.sqlite"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    set_llm_cache(CountingSQLiteCache(str(cache_path), stats))
    atexit.register(stats.report)
    llm = ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        max_retries=max_retries,
        timeout=call_timeout,
        rate_limiter=limiter,
        callbacks=[stats],
        http_client=sync_client,
        http_async_client=async_client,
    )
    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv(
            "EVAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        model_kwargs={"local_files_only": True},
    )
    return llm, embeddings, stats


def is_daily_quota_error(error):
    message = str(error).casefold()
    return any(
        term in message
        for term in ("daily quota", "quota exceeded", "resource_exhausted")
    )
