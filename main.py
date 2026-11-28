import logging
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter
from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints, ValidationError


logger = logging.getLogger(__name__)
TokenCount = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]


class ChatRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(pattern=r"\S", max_length=16_000)]


class ChatResponse(BaseModel):
    request_id: str
    model: str
    answer: str
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: str | None


class Usage(BaseModel):
    prompt_tokens: TokenCount
    completion_tokens: TokenCount


class Message(BaseModel):
    content: str


class Choice(BaseModel):
    message: Message


class Completion(BaseModel):
    model: Annotated[str, Field(min_length=1)]
    choices: Annotated[list[Choice], Field(min_length=1)]
    usage: Usage | None = None


@dataclass
class ChatLog:
    request_id: str
    model: str | None = None
    provider_status: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: str | None = None


def init_db(db_path: Path) -> None:
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS chat_requests (
                request_id TEXT PRIMARY KEY NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                model TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                estimated_cost_usd TEXT,
                latency_ms REAL NOT NULL,
                status TEXT NOT NULL,
                http_status INTEGER NOT NULL,
                provider_status INTEGER
            )
        """)


def save_log(db_path: Path, log: ChatLog, http_status: int, latency_ms: float) -> None:
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(
            """
            INSERT INTO chat_requests (
                request_id, model, input_tokens, output_tokens, estimated_cost_usd,
                latency_ms, status, http_status, provider_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log.request_id, log.model, log.input_tokens, log.output_tokens,
                log.estimated_cost_usd, latency_ms,
                "success" if http_status < 400 else "error", http_status, log.provider_status,
            ),
        )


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


def demo_completion(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={
        "model": "demo",
        "choices": [{"message": {"content": "This is a simulated reply from RouteProof."}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    })


def create_app(transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        mode = os.getenv("ROUTEPROOF_MODE", "demo")
        if mode == "demo":
            base_url, model, headers = "http://demo.invalid", "demo", {}
            provider_transport = httpx.MockTransport(demo_completion)
            input_rate = output_rate = Decimal(0)
        elif mode == "live":
            base_url = os.getenv("LLM_BASE_URL", "").strip()
            model = os.getenv("LLM_MODEL", "").strip()
            key = os.getenv("LLM_API_KEY", "").strip()
            if not (base_url and model and key):
                raise RuntimeError("Live mode requires LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY")
            try:
                url = httpx.URL(base_url)
            except httpx.InvalidURL:
                raise RuntimeError("LLM_BASE_URL is not a valid provider URL") from None
            local_http = url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}
            if not url.host or not (url.scheme == "https" or local_http):
                raise RuntimeError("LLM_BASE_URL must use HTTPS or local HTTP")
            if url.userinfo or url.query or url.fragment:
                raise RuntimeError("LLM_BASE_URL cannot contain credentials, a query, or a fragment")
            headers = {"Authorization": f"Bearer {key}"}
            provider_transport = transport
            input_rate = read_rate("LLM_INPUT_USD_PER_MILLION")
            output_rate = read_rate("LLM_OUTPUT_USD_PER_MILLION")
            if (input_rate is None) != (output_rate is None):
                raise RuntimeError("Set both token prices or leave both unset")
        else:
            raise RuntimeError("ROUTEPROOF_MODE must be demo or live")

        app.state.db_path = Path(os.getenv("ROUTEPROOF_DB_PATH", "routeproof.sqlite3"))
        await run_in_threadpool(init_db, app.state.db_path)
        app.state.model = model
        app.state.input_rate = input_rate
        app.state.output_rate = output_rate
        async with httpx.AsyncClient(
            base_url=base_url, headers=headers, transport=provider_transport, timeout=15.0
        ) as client:
            app.state.provider = client
            yield

    app = FastAPI(title="RouteProof", lifespan=lifespan)

    @app.middleware("http")
    async def log_chat_request(request: Request, call_next):
        if request.method != "POST" or request.url.path.rstrip("/") != "/v1/chat":
            return await call_next(request)

        start = perf_counter()
        log = ChatLog(request_id=uuid4().hex)
        request.state.chat_log = log
        response = None
        try:
            response = await call_next(request)
        finally:
            latency_ms = (perf_counter() - start) * 1000
            status = response.status_code if response is not None else 500
            try:
                await run_in_threadpool(save_log, app.state.db_path, log, status, latency_ms)
            except sqlite3.Error:
                logger.exception("Failed to write chat log for %s", log.request_id)
                response = JSONResponse({"detail": "Request logging is unavailable"}, status_code=503)
            if response is not None:
                response.headers["X-Request-ID"] = log.request_id
        return response

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/chat")
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        log = request.state.chat_log
        log.model = app.state.model
        try:
            upstream = await app.state.provider.post(
                "chat/completions",
                json={"model": log.model, "messages": [{"role": "user", "content": body.prompt}]},
            )
            log.provider_status = upstream.status_code
            upstream.raise_for_status()
            completion = Completion.model_validate_json(upstream.content)
        except httpx.TimeoutException:
            raise HTTPException(504, "Model provider timed out") from None
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                raise HTTPException(503, "Model provider rate limit reached") from None
            raise HTTPException(502, "Model provider rejected the request") from None
        except httpx.RequestError:
            raise HTTPException(502, "Could not contact the model provider") from None
        except ValidationError:
            raise HTTPException(502, "Model provider returned an invalid chat response") from None

        log.model = completion.model
        if completion.usage is not None:
            log.input_tokens = completion.usage.prompt_tokens
            log.output_tokens = completion.usage.completion_tokens
            if app.state.input_rate is not None:
                cost = (
                    log.input_tokens * app.state.input_rate
                    + log.output_tokens * app.state.output_rate
                ) / 1_000_000
                log.estimated_cost_usd = str(cost)

        return ChatResponse(
            request_id=log.request_id, model=log.model, answer=completion.choices[0].message.content,
            input_tokens=log.input_tokens, output_tokens=log.output_tokens,
            estimated_cost_usd=log.estimated_cost_usd,
        )

    return app


app = create_app()
