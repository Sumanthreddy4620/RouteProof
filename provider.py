import json
import os
from asyncio import sleep, timeout
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from time import perf_counter
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from agent_demo import demo_agent_message


ATTEMPT_TIMEOUT_SECONDS = 10
RETRY_DELAYS = (0.25, 0.5)
MAX_RETRY_AFTER_SECONDS = 2
TokenCount = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]


class Usage(BaseModel):
    prompt_tokens: TokenCount
    completion_tokens: TokenCount


class ToolFunction(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=64)]
    arguments: Annotated[str, Field(max_length=2048)]


class ToolCall(BaseModel):
    id: Annotated[str, Field(min_length=1, max_length=128)]
    type: Literal["function"]
    function: ToolFunction


class Message(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class Choice(BaseModel):
    message: Message
    finish_reason: str | None = None


class Completion(BaseModel):
    model: Annotated[str, Field(min_length=1)]
    choices: Annotated[list[Choice], Field(min_length=1)]
    usage: Usage | None = None


@dataclass(frozen=True)
class ModelTarget:
    model: str
    url: httpx.URL
    api_key: str = field(repr=False)
    input_rate: Decimal | None
    output_rate: Decimal | None


@dataclass
class ProviderAttempt:
    model: str
    is_fallback: bool
    purpose: str = "completion"
    http_status: int | None = None
    latency_ms: float = 0
    error: str | None = None
    usage: Usage | None = None
    estimated_cost_usd: str | None = None


class ProviderError(Exception):
    def __init__(
        self, status_code: int, detail: str, *, retryable: bool = False, retry_after: float = 0
    ):
        super().__init__(detail)
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


def read_rate(name: str) -> Decimal | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        rate = Decimal(raw)
    except InvalidOperation:
        raise RuntimeError(f"{name} must be a nonnegative USD price") from None
    if not rate.is_finite() or rate < 0:
        raise RuntimeError(f"{name} must be a nonnegative USD price")
    return rate


def completion_url(name: str, base_url: str) -> httpx.URL:
    try:
        url = httpx.URL(base_url)
    except httpx.InvalidURL:
        raise RuntimeError(f"{name} is not a valid provider URL") from None
    local_http = url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}
    if not url.host or not (url.scheme == "https" or local_http):
        raise RuntimeError(f"{name} must use HTTPS or local HTTP")
    if url.userinfo or url.query or url.fragment:
        raise RuntimeError(f"{name} cannot contain credentials, a query, or a fragment")
    return url.copy_with(raw_path=url.raw_path.rstrip(b"/") + b"/chat/completions")


def read_target(prefix: str, primary: ModelTarget | None = None) -> ModelTarget | None:
    model = os.getenv(f"{prefix}_MODEL", "").strip()
    base_url = os.getenv(f"{prefix}_BASE_URL", "").strip()
    key = os.getenv(f"{prefix}_API_KEY", "").strip()
    input_rate = read_rate(f"{prefix}_INPUT_USD_PER_MILLION")
    output_rate = read_rate(f"{prefix}_OUTPUT_USD_PER_MILLION")
    if (input_rate is None) != (output_rate is None):
        raise RuntimeError(f"Set both {prefix} token prices or leave both unset")

    if primary is None:
        if not (base_url and model and key):
            raise RuntimeError("Live mode requires LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY")
        url = completion_url(f"{prefix}_BASE_URL", base_url)
    else:
        if not model:
            if base_url or key or input_rate is not None:
                raise RuntimeError(f"Set {prefix}_MODEL before its connection settings or prices")
            return None
        if bool(base_url) != bool(key):
            raise RuntimeError(f"Set both {prefix}_BASE_URL and {prefix}_API_KEY or neither")
        url = completion_url(f"{prefix}_BASE_URL", base_url) if base_url else primary.url
        key = key or primary.api_key
        if model == primary.model and url == primary.url:
            raise RuntimeError(f"{prefix}_MODEL must use a different model or provider URL than LLM_MODEL")

    return ModelTarget(model, url, key, input_rate, output_rate)


def retry_after_seconds(value: str | None) -> float:
    if not value:
        return 0
    if value.isascii() and value.isdecimal():
        return float(value)
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    return max(0, (retry_at - datetime.now(timezone.utc)).total_seconds())


async def fetch_completion(
    client: httpx.AsyncClient, target: ModelTarget, messages: list[dict[str, object]], attempt: ProviderAttempt,
    *, tools: list[dict[str, object]] | None, timeout_seconds: float,
) -> Completion:
    headers = {"Authorization": f"Bearer {target.api_key}"} if target.api_key else {}
    payload: dict[str, object] = {"model": target.model, "messages": messages}
    if attempt.purpose == "routing":
        payload["max_completion_tokens"] = 32
        if target.url.host == "api.groq.com" and target.model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
            # These models spend completion tokens on reasoning before emitting the label.
            payload["reasoning_effort"] = "low"
            payload["max_completion_tokens"] = 256
    if tools is not None:
        payload.update(tools=tools, tool_choice="auto", max_completion_tokens=1024)
    try:
        async with timeout(timeout_seconds):
            response = await client.post(target.url, headers=headers, json=payload)
        attempt.http_status = response.status_code
        response.raise_for_status()
        completion = Completion.model_validate_json(response.content)
        message = completion.choices[0].message
        if tools is None and (message.content is None or message.tool_calls):
            raise ProviderError(502, "Model provider returned an invalid chat response")
        return completion
    except (TimeoutError, httpx.TimeoutException):
        raise ProviderError(504, "Model provider timed out", retryable=True) from None
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        retryable = status in {408, 429} or 500 <= status <= 599
        retry_after = retry_after_seconds(exc.response.headers.get("Retry-After")) if retryable else 0
        if status == 429:
            raise ProviderError(503, "Model provider rate limit reached", retryable=True, retry_after=retry_after) from None
        raise ProviderError(502, "Model provider rejected the request", retryable=retryable, retry_after=retry_after) from None
    except httpx.RequestError as exc:
        retryable = isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError))
        raise ProviderError(502, "Could not contact the model provider", retryable=retryable) from None
    except ValidationError:
        raise ProviderError(502, "Model provider returned an invalid chat response") from None


async def call_provider(
    client: httpx.AsyncClient, target: ModelTarget, messages: list[dict[str, object]], attempt: ProviderAttempt,
    *, tools: list[dict[str, object]] | None = None, timeout_seconds: float = ATTEMPT_TIMEOUT_SECONDS,
) -> Completion:
    start = perf_counter()
    try:
        completion = await fetch_completion(
            client, target, messages, attempt, tools=tools, timeout_seconds=timeout_seconds
        )
        attempt.usage = completion.usage
        if attempt.usage is not None and target.input_rate is not None and target.output_rate is not None:
            cost = (
                attempt.usage.prompt_tokens * target.input_rate
                + attempt.usage.completion_tokens * target.output_rate
            ) / 1_000_000
            attempt.estimated_cost_usd = str(cost)
        return completion
    except ProviderError as exc:
        attempt.error = str(exc)
        raise
    finally:
        attempt.latency_ms = (perf_counter() - start) * 1000


async def request_completion(
    client: httpx.AsyncClient, messages: list[dict[str, object]], primary: ModelTarget,
    fallback: ModelTarget | None, attempts: list[ProviderAttempt],
    *, tools: list[dict[str, object]] | None = None,
) -> Completion:
    async def call(target: ModelTarget, is_fallback: bool) -> Completion:
        attempt = ProviderAttempt(model=target.model, is_fallback=is_fallback)
        attempts.append(attempt)
        return await call_provider(client, target, messages, attempt, tools=tools)

    for delay in (*RETRY_DELAYS, None):
        try:
            return await call(primary, False)
        except ProviderError as exc:
            if not exc.retryable:
                raise
            if delay is not None and exc.retry_after <= MAX_RETRY_AFTER_SECONDS:
                await sleep(max(delay, exc.retry_after))
                continue
            if fallback is None:
                raise
            return await call(fallback, True)


def demo_completion(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    model = payload["model"]
    messages = payload["messages"]
    if "tools" in payload:
        return httpx.Response(200, json={
            "model": model, "choices": [{"message": demo_agent_message(messages)}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        })
    prompt = messages[-1]["content"]
    if messages[0]["role"] == "system":
        answer = "strong" if prompt.casefold().startswith("put together a customer support assistant") else "cheap"
    elif model == "demo" and prompt == "demo:fail-primary":
        return httpx.Response(503)
    else:
        answer = {
            "demo": "This is a simulated reply from RouteProof.",
            "demo-strong": "This is a simulated reply from the strong model.",
            "demo-fallback": "This is a simulated reply from the fallback model.",
        }[model]
    return httpx.Response(200, json={
        "model": model,
        "choices": [{"message": {"content": answer}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    })
