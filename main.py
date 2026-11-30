import logging
import os
import sqlite3
from asyncio import timeout
from collections import OrderedDict
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from agent import AGENT_CONFIG_PATH, AGENT_PATH, AgentConfig, AgentPolicy, AgentResult, run_agent
from provider import (
    ATTEMPT_TIMEOUT_SECONDS,
    ModelTarget,
    ProviderAttempt,
    ProviderError,
    demo_completion,
    read_target,
    request_completion,
)
from router import CLASSIFIER_UNAVAILABLE, choose_route, classify_route


logger = logging.getLogger(__name__)
CACHE_TTL_SECONDS = 60
CACHE_MAX_ENTRIES = 128
AGENT_TIMEOUT_SECONDS = 60


class ChatRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(pattern=r"\S", max_length=16_000)]


class ChatResponse(BaseModel):
    request_id: str
    model: str
    answer: str
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: str | None


class AgentResponse(AgentResult):
    request_id: str
    estimated_cost_usd: str | None


class AgentRequest(ChatRequest):
    policy: AgentPolicy | None = None


@dataclass
class ChatLog:
    request_id: str
    model: str | None = None
    provider_status: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: str | None = None
    cache_status: str | None = None
    route_tier: str | None = None
    route_reason: str | None = None
    routed_model: str | None = None
    attempts: list[ProviderAttempt] = field(default_factory=list)


@dataclass(frozen=True)
class CachedChat:
    expires_at: float
    route_tier: str
    route_reason: str
    routed_model: str
    model: str
    answer: str


def init_db(db_path: Path) -> None:
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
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
                provider_status INTEGER,
                cache_hit INTEGER NOT NULL DEFAULT 0,
                route_tier TEXT,
                route_reason TEXT,
                routed_model TEXT
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS provider_attempts (
                request_id TEXT NOT NULL REFERENCES chat_requests(request_id),
                attempt_number INTEGER NOT NULL,
                model TEXT NOT NULL,
                is_fallback INTEGER NOT NULL,
                http_status INTEGER,
                latency_ms REAL NOT NULL,
                error TEXT,
                purpose TEXT NOT NULL DEFAULT 'completion',
                input_tokens INTEGER,
                output_tokens INTEGER,
                estimated_cost_usd TEXT,
                PRIMARY KEY (request_id, attempt_number)
            )
        """)
        for table, additions in {
            "chat_requests": {
                "cache_hit": "INTEGER NOT NULL DEFAULT 0",
                "route_tier": "TEXT",
                "route_reason": "TEXT",
                "routed_model": "TEXT",
            },
            "provider_attempts": {
                "purpose": "TEXT NOT NULL DEFAULT 'completion'",
                "input_tokens": "INTEGER",
                "output_tokens": "INTEGER",
                "estimated_cost_usd": "TEXT",
            },
        }.items():
            columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
            for name, definition in additions.items():
                if name not in columns:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def save_log(db_path: Path, log: ChatLog, http_status: int, latency_ms: float) -> None:
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(
            """
            INSERT INTO chat_requests (
                request_id, model, input_tokens, output_tokens, estimated_cost_usd,
                latency_ms, status, http_status, provider_status, cache_hit,
                route_tier, route_reason, routed_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log.request_id, log.model, log.input_tokens, log.output_tokens,
                log.estimated_cost_usd, latency_ms,
                "success" if http_status < 400 else "error", http_status, log.provider_status,
                log.cache_status == "HIT",
                log.route_tier, log.route_reason, log.routed_model,
            ),
        )
        db.executemany(
            """
            INSERT INTO provider_attempts (
                request_id, attempt_number, model, is_fallback, http_status, latency_ms, error,
                purpose, input_tokens, output_tokens, estimated_cost_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    log.request_id, number, a.model, a.is_fallback, a.http_status, a.latency_ms, a.error,
                    a.purpose, a.usage.prompt_tokens if a.usage else None,
                    a.usage.completion_tokens if a.usage else None, a.estimated_cost_usd,
                )
                for number, a in enumerate(log.attempts, start=1)
            ),
        )


def record_agent_usage(log: ChatLog) -> None:
    if not log.attempts:
        return
    log.provider_status = log.attempts[-1].http_status
    usage = [a.usage for a in log.attempts if a.usage is not None]
    if len(usage) == len(log.attempts):
        input_tokens = sum(u.prompt_tokens for u in usage)
        output_tokens = sum(u.completion_tokens for u in usage)
        if input_tokens <= 2**63 - 1 and output_tokens <= 2**63 - 1:
            log.input_tokens, log.output_tokens = input_tokens, output_tokens
    costs = [Decimal(a.estimated_cost_usd) for a in log.attempts if a.estimated_cost_usd is not None]
    if len(costs) == len(log.attempts):
        log.estimated_cost_usd = str(sum(costs, Decimal(0)))


def create_app(transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        mode = os.getenv("ROUTEPROOF_MODE", "demo")
        router_mode = os.getenv("ROUTEPROOF_ROUTER", "rules")
        if router_mode not in {"rules", "hybrid"}:
            raise RuntimeError("ROUTEPROOF_ROUTER must be rules or hybrid")
        if mode == "demo":
            demo_url = httpx.URL("http://demo.invalid/chat/completions")
            primary = ModelTarget("demo", demo_url, "", Decimal(0), Decimal(0))
            strong = ModelTarget("demo-strong", demo_url, "", Decimal(0), Decimal(0))
            fallback = ModelTarget("demo-fallback", demo_url, "", Decimal(0), Decimal(0))
            provider_transport = httpx.MockTransport(demo_completion)
        elif mode == "live":
            primary = read_target("LLM")
            strong = read_target("LLM_STRONG", primary)
            fallback = read_target("LLM_FALLBACK", primary)
            provider_transport = transport
        else:
            raise RuntimeError("ROUTEPROOF_MODE must be demo or live")

        app.state.db_path = Path(os.getenv("ROUTEPROOF_DB_PATH", "routeproof.sqlite3"))
        await run_in_threadpool(init_db, app.state.db_path)
        app.state.primary = primary
        app.state.strong = strong
        app.state.fallback = fallback
        app.state.router_mode = router_mode
        app.state.mode = mode
        # shortcut: cache is per process, use shared storage when running multiple workers.
        app.state.cache = OrderedDict()
        async with httpx.AsyncClient(
            transport=provider_transport, timeout=ATTEMPT_TIMEOUT_SECONDS
        ) as client:
            app.state.provider = client
            yield

    app = FastAPI(title="RouteProof", lifespan=lifespan)

    @app.middleware("http")
    async def log_chat_request(request: Request, call_next):
        if request.method != "POST" or request.url.path.rstrip("/") not in {"/v1/chat", AGENT_PATH}:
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
                if log.cache_status:
                    response.headers["X-Cache"] = log.cache_status
                if log.route_tier and log.route_reason:
                    response.headers["X-Route-Tier"] = log.route_tier
                    response.headers["X-Route-Reason"] = log.route_reason
        return response

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    async def select_models(
        prompt: str, log: ChatLog, policy: AgentPolicy | None = None,
    ) -> tuple[ModelTarget, ModelTarget | None]:
        primary = app.state.primary
        strong = app.state.strong

        if policy in {"cheap", "strong"}:
            selected = primary if policy == "cheap" else strong
            if selected is None:
                raise HTTPException(409, "Configure LLM_STRONG_MODEL to use the strong policy")
            log.route_tier, log.route_reason, log.routed_model = policy, f"policy_{policy}", selected.model
            return selected, None

        tier, reason = choose_route(prompt)
        if tier == "cheap" and strong is not None and app.state.router_mode == "hybrid":
            tier, reason = await classify_route(app.state.provider, primary, prompt, log.attempts)

        selected = primary
        if tier == "strong":
            if strong is None:
                tier, reason = "cheap", f"strong_unconfigured:{reason}"
            else:
                selected = strong
        log.route_tier, log.route_reason, log.routed_model = tier, reason, selected.model

        fallback = app.state.fallback if policy is None else None
        if fallback and fallback.model == selected.model and fallback.url == selected.url:
            fallback = None
        return selected, fallback

    @app.post("/v1/chat")
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        log = request.state.chat_log
        cache = app.state.cache
        # The routing policy and model configuration are fixed for this cache's lifetime.
        cache_key = body.prompt
        bypass_cache = any(
            directive.strip().lower() == "no-store"
            for header in request.headers.getlist("Cache-Control")
            for directive in header.split(",")
        )
        log.cache_status = "BYPASS" if bypass_cache else "MISS"
        if not bypass_cache and cache_key in cache:
            cached = cache[cache_key]
            if perf_counter() < cached.expires_at:
                cache.move_to_end(cache_key)
                log.cache_status = "HIT"
                log.route_tier, log.route_reason = cached.route_tier, cached.route_reason
                log.routed_model = cached.routed_model
                log.model, log.input_tokens, log.output_tokens = cached.model, 0, 0
                log.estimated_cost_usd = "0"
                return ChatResponse(
                    request_id=log.request_id, model=cached.model, answer=cached.answer,
                    input_tokens=0, output_tokens=0, estimated_cost_usd="0",
                )
            del cache[cache_key]

        selected, fallback = await select_models(body.prompt, log)
        try:
            completion = await request_completion(
                app.state.provider, [{"role": "user", "content": body.prompt}], selected, fallback, log.attempts
            )
        except ProviderError as exc:
            log.model = log.attempts[-1].model
            raise HTTPException(exc.status_code, str(exc)) from None
        finally:
            if log.attempts:
                log.provider_status = log.attempts[-1].http_status

        log.model = completion.model
        answer = completion.choices[0].message.content or ""
        if completion.usage is not None:
            log.input_tokens = completion.usage.prompt_tokens
            log.output_tokens = completion.usage.completion_tokens
        completion_attempt = log.attempts[-1]
        log.estimated_cost_usd = completion_attempt.estimated_cost_usd

        if not bypass_cache and not completion_attempt.is_fallback and log.route_reason != CLASSIFIER_UNAVAILABLE:
            cache[cache_key] = CachedChat(
                perf_counter() + CACHE_TTL_SECONDS, log.route_tier, log.route_reason, selected.model, log.model, answer
            )
            cache.move_to_end(cache_key)
            if len(cache) > CACHE_MAX_ENTRIES:
                cache.popitem(last=False)

        return ChatResponse(
            request_id=log.request_id, model=log.model, answer=answer,
            input_tokens=log.input_tokens, output_tokens=log.output_tokens,
            estimated_cost_usd=log.estimated_cost_usd,
        )

    @app.get(AGENT_CONFIG_PATH)
    async def agent_config() -> AgentConfig:
        return AgentConfig(
            mode=app.state.mode, router=app.state.router_mode, cheap_model=app.state.primary.model,
            strong_model=app.state.strong.model if app.state.strong else None,
        )

    @app.post(AGENT_PATH)
    async def agent(body: AgentRequest, request: Request) -> AgentResponse:
        log = request.state.chat_log
        log.cache_status = "BYPASS"
        try:
            async with timeout(AGENT_TIMEOUT_SECONDS):
                selected, fallback = await select_models(body.prompt, log, body.policy)
                result = await run_agent(app.state.provider, body.prompt, selected, fallback, log.attempts)
        except ProviderError as exc:
            log.model = log.attempts[-1].model
            raise HTTPException(exc.status_code, str(exc)) from None
        except TimeoutError:
            if log.attempts:
                last = log.attempts[-1]
                log.model = last.model
                if last.http_status is None and last.error is None:
                    last.error = "Agent deadline exceeded"
            raise HTTPException(504, "Agent deadline exceeded") from None
        finally:
            record_agent_usage(log)

        log.model = result.model
        return AgentResponse(
            **result.model_dump(), request_id=log.request_id, estimated_cost_usd=log.estimated_cost_usd
        )

    return app


app = create_app()
