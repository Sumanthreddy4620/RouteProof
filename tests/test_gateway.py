import json
import os
import sqlite3
import unittest
from contextlib import asynccontextmanager, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from main import create_app


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.db_path = Path(directory) / "requests.sqlite3"
        self.enterContext(patch.dict(os.environ, {
            "ROUTEPROOF_MODE": "live",
            "ROUTEPROOF_DB_PATH": str(self.db_path),
            "LLM_BASE_URL": "https://provider.test/openai/v1",
            "LLM_MODEL": "requested-model",
            "LLM_API_KEY": "test-key",
            "LLM_INPUT_USD_PER_MILLION": "2",
            "LLM_OUTPUT_USD_PER_MILLION": "10",
        }))

    @asynccontextmanager
    async def client(self, handler=None):
        transport = httpx.MockTransport(handler) if handler else None
        app = create_app(transport=transport)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client

    def logged_request(self, response):
        with closing(sqlite3.connect(self.db_path)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM chat_requests").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(response.headers["X-Request-ID"], rows[0]["request_id"])
        self.assertGreaterEqual(rows[0]["latency_ms"], 0)
        return rows[0]

    async def test_chat_calls_provider_and_logs_estimated_cost(self):
        def provider(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/openai/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            self.assertEqual(json.loads(request.content), {
                "model": "requested-model",
                "messages": [{"role": "user", "content": "  Hello"}],
            })
            return httpx.Response(200, json={
                "model": "reported-model",
                "choices": [{"message": {"content": "Hi there!"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            })

        async with self.client(provider) as client:
            response = await client.post("/v1/chat", json={"prompt": "  Hello"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "request_id": response.headers["X-Request-ID"],
            "model": "reported-model",
            "answer": "Hi there!",
            "input_tokens": 100,
            "output_tokens": 50,
            "estimated_cost_usd": "0.0007",
        })
        row = self.logged_request(response)
        self.assertEqual((row["status"], row["http_status"], row["provider_status"]), ("success", 200, 200))
        self.assertEqual((row["model"], row["input_tokens"], row["output_tokens"]), ("reported-model", 100, 50))
        self.assertEqual(row["estimated_cost_usd"], "0.0007")

    async def test_rate_limit_is_logged_without_exposing_provider_body(self):
        async with self.client(lambda _: httpx.Response(429, text="private provider details")) as client:
            response = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Model provider rate limit reached"})
        row = self.logged_request(response)
        self.assertEqual((row["status"], row["http_status"], row["provider_status"]), ("error", 503, 429))
        self.assertIsNone(row["estimated_cost_usd"])

    async def test_timeout_is_logged(self):
        def timeout(request):
            raise httpx.ReadTimeout("timed out", request=request)

        async with self.client(timeout) as client:
            response = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 504)
        row = self.logged_request(response)
        self.assertEqual(row["status"], "error")
        self.assertIsNone(row["provider_status"])

    async def test_invalid_prompt_is_logged_without_calling_provider(self):
        def unexpected_provider_call(_):
            self.fail("Invalid prompts must be rejected before contacting the provider")

        async with self.client(unexpected_provider_call) as client:
            response = await client.post("/v1/chat", json={"prompt": "  "})

        self.assertEqual(response.status_code, 422)
        self.assertIsNone(self.logged_request(response)["model"])

    async def test_invalid_provider_payload_is_logged_as_error(self):
        async with self.client(lambda _: httpx.Response(200, json={"choices": []})) as client:
            response = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.logged_request(response)["provider_status"], 200)

    async def test_missing_usage_leaves_tokens_and_cost_unknown(self):
        payload = {"model": "reported-model", "choices": [{"message": {"content": "Hi"}}]}
        async with self.client(lambda _: httpx.Response(200, json=payload)) as client:
            response = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 200)
        row = self.logged_request(response)
        for field in ("input_tokens", "output_tokens", "estimated_cost_usd"):
            self.assertIsNone(response.json()[field])
            self.assertIsNone(row[field])

    async def test_demo_works_without_credentials(self):
        with patch.dict(os.environ, {"ROUTEPROOF_MODE": "demo", "LLM_API_KEY": ""}):
            async with self.client() as client:
                self.assertEqual((await client.get("/health")).json(), {"status": "ok"})
                response = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model"], "demo")
        self.assertEqual(self.logged_request(response)["estimated_cost_usd"], "0")
