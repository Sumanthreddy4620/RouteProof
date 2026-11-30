import json
import os
import sqlite3
import unittest
from asyncio import Event
from contextlib import asynccontextmanager, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

import httpx

from main import create_app


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.db_path = Path(directory) / "requests.sqlite3"
        self.enterContext(patch.dict(os.environ, {
            "ROUTEPROOF_MODE": "live",
            "ROUTEPROOF_ROUTER": "rules",
            "ROUTEPROOF_DB_PATH": str(self.db_path),
            "LLM_BASE_URL": "https://provider.test/openai/v1",
            "LLM_MODEL": "requested-model",
            "LLM_API_KEY": "test-key",
            "LLM_INPUT_USD_PER_MILLION": "2",
            "LLM_OUTPUT_USD_PER_MILLION": "10",
            "LLM_STRONG_MODEL": "",
            "LLM_STRONG_BASE_URL": "",
            "LLM_STRONG_API_KEY": "",
            "LLM_STRONG_INPUT_USD_PER_MILLION": "",
            "LLM_STRONG_OUTPUT_USD_PER_MILLION": "",
            "LLM_FALLBACK_MODEL": "",
            "LLM_FALLBACK_BASE_URL": "",
            "LLM_FALLBACK_API_KEY": "",
            "LLM_FALLBACK_INPUT_USD_PER_MILLION": "",
            "LLM_FALLBACK_OUTPUT_USD_PER_MILLION": "",
        }))

    @asynccontextmanager
    async def client(self, handler=None):
        transport = httpx.MockTransport(handler) if handler else None
        app = create_app(transport=transport)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client

    def rows(self, query, parameters=()):
        with closing(sqlite3.connect(self.db_path)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(query, parameters).fetchall()

    def logged_request(self, response):
        rows = self.rows("SELECT * FROM chat_requests")
        self.assertEqual(len(rows), 1)
        self.assertEqual(response.headers["X-Request-ID"], rows[0]["request_id"])
        self.assertGreaterEqual(rows[0]["latency_ms"], 0)
        return rows[0]

    def attempts(self, response):
        return self.rows(
            "SELECT * FROM provider_attempts WHERE request_id = ? ORDER BY attempt_number",
            (response.headers["X-Request-ID"],),
        )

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
        self.assertEqual((row["route_tier"], row["route_reason"], row["routed_model"]),
                         ("cheap", "simple_prompt", "requested-model"))

    async def test_rate_limit_is_logged_without_exposing_provider_body(self):
        async with self.client(lambda _: httpx.Response(429, text="private provider details")) as client:
            response = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Model provider rate limit reached"})
        row = self.logged_request(response)
        self.assertEqual((row["status"], row["http_status"], row["provider_status"]), ("error", 503, 429))
        self.assertIsNone(row["estimated_cost_usd"])
        self.assertEqual([row["http_status"] for row in self.attempts(response)], [429, 429, 429])

    async def test_timeout_is_logged(self):
        def timeout(request):
            raise httpx.ReadTimeout("timed out", request=request)

        async with self.client(timeout) as client:
            response = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 504)
        row = self.logged_request(response)
        self.assertEqual(row["status"], "error")
        self.assertIsNone(row["provider_status"])
        attempts = self.attempts(response)
        self.assertEqual(len(attempts), 3)
        self.assertTrue(all(row["error"] == "Model provider timed out" for row in attempts))

    async def test_invalid_prompt_is_logged_without_calling_provider(self):
        def unexpected_provider_call(_):
            self.fail("Invalid prompts must be rejected before contacting the provider")

        async with self.client(unexpected_provider_call) as client:
            response = await client.post("/v1/chat", json={"prompt": "  "})

        self.assertEqual(response.status_code, 422)
        row = self.logged_request(response)
        self.assertIsNone(row["model"])
        self.assertIsNone(row["route_reason"])
        self.assertEqual(self.attempts(response), [])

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

    async def test_fallback_uses_its_own_provider_and_pricing(self):
        sent = []

        def provider(request):
            model = json.loads(request.content)["model"]
            sent.append((str(request.url), request.headers["Authorization"], model))
            if model == "requested-model":
                return httpx.Response(503)
            return httpx.Response(200, json={
                "model": "backup",
                "choices": [{"message": {"content": "Fallback reply"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            })

        with patch.dict(os.environ, {
            "LLM_FALLBACK_MODEL": "backup",
            "LLM_FALLBACK_BASE_URL": "https://backup.test/v1",
            "LLM_FALLBACK_API_KEY": "backup-test-key",
            "LLM_FALLBACK_INPUT_USD_PER_MILLION": "3",
            "LLM_FALLBACK_OUTPUT_USD_PER_MILLION": "12",
        }), patch("provider.sleep") as sleep:
            async with self.client(provider) as client:
                response = await client.post("/v1/chat", json={"prompt": "Hello"})
                repeat = await client.post("/v1/chat", json={"prompt": "Hello"})

        primary_call = ("https://provider.test/openai/v1/chat/completions", "Bearer test-key", "requested-model")
        backup_call = ("https://backup.test/v1/chat/completions", "Bearer backup-test-key", "backup")
        self.assertEqual(sent, ([primary_call] * 3 + [backup_call]) * 2)
        self.assertEqual(sleep.await_args_list, [call(0.25), call(0.5)] * 2)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["estimated_cost_usd"], "0.0009")
        self.assertEqual(repeat.headers["X-Cache"], "MISS")
        self.assertEqual(
            [(row["attempt_number"], row["http_status"], row["is_fallback"]) for row in self.attempts(response)],
            [(1, 503, 0), (2, 503, 0), (3, 503, 0), (4, 200, 1)],
        )

    async def test_retry_after_skips_wait_when_primary_asks_for_long_delay(self):
        def provider(request):
            if json.loads(request.content)["model"] == "requested-model":
                return httpx.Response(429, headers={"Retry-After": "30"})
            return httpx.Response(200, json={
                "model": "backup", "choices": [{"message": {"content": "Fallback reply"}}],
            })

        with patch.dict(os.environ, {"LLM_FALLBACK_MODEL": "backup"}), patch("provider.sleep") as sleep:
            async with self.client(provider) as client:
                response = await client.post("/v1/chat", json={"prompt": "Hello"})

        sleep.assert_not_awaited()
        self.assertEqual(response.status_code, 200)
        self.assertEqual([row["model"] for row in self.attempts(response)], ["requested-model", "backup"])

    async def test_primary_recovery_honors_short_retry_after_and_skips_fallback(self):
        responses = iter([
            httpx.Response(429, headers={"Retry-After": "1"}),
            httpx.Response(200, json={
                "model": "requested-model", "choices": [{"message": {"content": "Recovered"}}],
            }),
        ])
        with patch.dict(os.environ, {"LLM_FALLBACK_MODEL": "backup"}), patch("provider.sleep") as sleep:
            async with self.client(lambda _: next(responses)) as client:
                response = await client.post("/v1/chat", json={"prompt": "Hello"})

        sleep.assert_awaited_once_with(1)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Recovered")
        self.assertEqual([row["is_fallback"] for row in self.attempts(response)], [0, 0])

    async def test_authentication_error_does_not_retry_or_fall_back(self):
        with patch.dict(os.environ, {"LLM_FALLBACK_MODEL": "backup"}):
            async with self.client(lambda _: httpx.Response(401)) as client:
                response = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 502)
        self.assertEqual([row["model"] for row in self.attempts(response)], ["requested-model"])

    async def test_cache_hit_reuses_answer_with_no_provider_usage(self):
        count = 0

        def provider(_):
            nonlocal count
            count += 1
            return httpx.Response(200, json={
                "model": "requested-model",
                "choices": [{"message": {"content": f"Answer {count}"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            })

        async with self.client(provider) as client:
            first = await client.post("/v1/chat", json={"prompt": "Hello"})
            repeat = await client.post("/v1/chat", json={"prompt": "Hello"})
            bypass = await client.post("/v1/chat", json={"prompt": "Hello"}, headers={"Cache-Control": "no-store"})
            after_bypass = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(count, 2)
        self.assertEqual([r.headers["X-Cache"] for r in (first, repeat, bypass, after_bypass)],
                         ["MISS", "HIT", "BYPASS", "HIT"])
        self.assertNotEqual(first.json()["request_id"], repeat.json()["request_id"])
        self.assertEqual(repeat.json()["answer"], "Answer 1")
        self.assertEqual(bypass.json()["answer"], "Answer 2")
        self.assertEqual(after_bypass.json()["answer"], "Answer 1")
        self.assertEqual(repeat.json()["estimated_cost_usd"], "0")
        self.assertEqual((repeat.json()["input_tokens"], repeat.json()["output_tokens"]), (0, 0))
        self.assertEqual(self.attempts(repeat), [])
        row, = self.rows("SELECT * FROM chat_requests WHERE request_id = ?", (repeat.json()["request_id"],))
        self.assertEqual((row["cache_hit"], row["provider_status"]), (1, None))

    async def test_cache_expires_and_is_bounded(self):
        payload = {"model": "requested-model", "choices": [{"message": {"content": "Hi"}}]}
        with patch("main.CACHE_MAX_ENTRIES", 1):
            async with self.client(lambda _: httpx.Response(200, json=payload)) as client:
                await client.post("/v1/chat", json={"prompt": "First"})
                await client.post("/v1/chat", json={"prompt": "Second"})
                evicted = await client.post("/v1/chat", json={"prompt": "First"})
                with patch("main.CACHE_TTL_SECONDS", 0):
                    await client.post("/v1/chat", json={"prompt": "Expired"})
                    expired = await client.post("/v1/chat", json={"prompt": "Expired"})

        self.assertEqual(evicted.headers["X-Cache"], "MISS")
        self.assertEqual(expired.headers["X-Cache"], "MISS")

    async def test_strong_route_uses_its_own_connection_and_pricing_and_is_cached(self):
        calls = []

        def provider(request):
            calls.append((request.url.host, request.headers["Authorization"], json.loads(request.content)["model"]))
            return httpx.Response(200, json={
                "model": "reported-strong",
                "choices": [{"message": {"content": "Strong reply"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            })

        with patch.dict(os.environ, {
            "LLM_STRONG_MODEL": "strong-model",
            "LLM_STRONG_BASE_URL": "https://strong.test/v1",
            "LLM_STRONG_API_KEY": "strong-test-key",
            "LLM_STRONG_INPUT_USD_PER_MILLION": "5",
            "LLM_STRONG_OUTPUT_USD_PER_MILLION": "20",
        }):
            async with self.client(provider) as client:
                response = await client.post("/v1/chat", json={"prompt": "Debug this function"})
                repeat = await client.post("/v1/chat", json={"prompt": "Debug this function"})

        self.assertEqual(calls, [("strong.test", "Bearer strong-test-key", "strong-model")])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["estimated_cost_usd"], "0.0015")
        self.assertEqual(repeat.headers["X-Cache"], "HIT")
        self.assertEqual(repeat.json()["answer"], "Strong reply")
        for reply in (response, repeat):
            self.assertEqual((reply.headers["X-Route-Tier"], reply.headers["X-Route-Reason"]),
                             ("strong", "complex_keyword"))
        rows = self.rows("SELECT routed_model, model, route_reason FROM chat_requests")
        self.assertEqual([tuple(row) for row in rows], [("strong-model", "reported-strong", "complex_keyword")] * 2)

    async def test_complex_prompt_still_works_without_a_strong_model(self):
        def provider(request):
            self.assertEqual(json.loads(request.content)["model"], "requested-model")
            return httpx.Response(200, json={
                "model": "reported-model", "choices": [{"message": {"content": "Cheap reply"}}],
            })

        with patch.dict(os.environ, {"ROUTEPROOF_ROUTER": "hybrid"}):
            async with self.client(provider) as client:
                response = await client.post("/v1/chat", json={"prompt": "```python\nx = 1\n```"})
                simple = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Route-Tier"], "cheap")
        self.assertEqual(response.headers["X-Route-Reason"], "strong_unconfigured:code_present")
        self.assertEqual(simple.headers["X-Route-Reason"], "simple_prompt")
        self.assertEqual([row["purpose"] for row in self.attempts(simple)], ["completion"])

    async def test_hybrid_routes_by_model_label_and_logs_classification_cost(self):
        prompt = "Put together a customer support assistant using LangGraph"

        def provider(request):
            payload = json.loads(request.content)
            messages = payload["messages"]
            if messages[0]["role"] == "system":
                self.assertEqual(payload["model"], "requested-model")
                self.assertEqual(messages[-1], {"role": "user", "content": prompt})
                self.assertEqual(payload["max_completion_tokens"], 32)
                answer = "strong"
            else:
                self.assertEqual(payload["model"], "strong-model")
                answer = "A response from the strong model"
            return httpx.Response(200, json={
                "model": payload["model"], "choices": [{"message": {"content": answer}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 1},
            })

        with patch.dict(os.environ, {"ROUTEPROOF_ROUTER": "hybrid", "LLM_STRONG_MODEL": "strong-model"}):
            async with self.client(provider) as client:
                reply = await client.post("/v1/chat", json={"prompt": prompt})
                repeat = await client.post("/v1/chat", json={"prompt": prompt})
                known = await client.post("/v1/chat", json={"prompt": "Debug this function"})

        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.headers["X-Route-Tier"], "strong")
        self.assertEqual(reply.headers["X-Route-Reason"], "model_classification")
        self.assertEqual(reply.json()["answer"], "A response from the strong model")
        self.assertIsNone(reply.json()["estimated_cost_usd"])
        self.assertEqual(
            [(a["purpose"], a["model"], a["input_tokens"], a["output_tokens"], a["estimated_cost_usd"])
             for a in self.attempts(reply)],
            [("routing", "requested-model", 50, 1, "0.00011"),
             ("completion", "strong-model", 50, 1, None)],
        )
        self.assertEqual(repeat.headers["X-Cache"], "HIT")
        self.assertEqual(repeat.headers["X-Route-Reason"], "model_classification")
        self.assertEqual(self.attempts(repeat), [])
        self.assertEqual([a["purpose"] for a in self.attempts(known)], ["completion"])

    async def test_invalid_classifier_label_uses_rules_and_does_not_cache_the_reply(self):
        labels = iter(["my choice is strong", "cheap"])

        def provider(request):
            payload = json.loads(request.content)
            classifier = payload["messages"][0]["role"] == "system"
            self.assertEqual(payload["model"], "requested-model")
            answer = next(labels) if classifier else "Cheap reply"
            return httpx.Response(200, json={
                "model": payload["model"], "choices": [{"message": {"content": answer}}],
            })

        with patch.dict(os.environ, {"ROUTEPROOF_ROUTER": "hybrid", "LLM_STRONG_MODEL": "strong-model"}):
            async with self.client(provider) as client:
                first = await client.post("/v1/chat", json={"prompt": "What is a chatbot?"})
                repeat = await client.post("/v1/chat", json={"prompt": "What is a chatbot?"})

        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["answer"], "Cheap reply")
        self.assertEqual(first.headers["X-Route-Reason"], "classifier_unavailable:simple_prompt")
        self.assertEqual(self.attempts(first)[0]["error"], "Invalid classifier label")
        self.assertEqual(repeat.headers["X-Cache"], "MISS")
        self.assertEqual(repeat.headers["X-Route-Reason"], "model_classification")
        self.assertEqual(repeat.headers["X-Route-Tier"], "cheap")

    async def test_groq_gpt_oss_uses_low_effort_and_a_larger_budget_only_for_classification(self):
        requests = []

        def provider(request):
            payload = json.loads(request.content)
            requests.append(payload)
            answer = "cheap" if payload["messages"][0]["role"] == "system" else "Cheap reply"
            return httpx.Response(200, json={
                "model": payload["model"], "choices": [{"message": {"content": answer}}],
            })

        with patch.dict(os.environ, {
            "ROUTEPROOF_ROUTER": "hybrid",
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_MODEL": "openai/gpt-oss-20b",
            "LLM_STRONG_MODEL": "openai/gpt-oss-120b",
        }):
            async with self.client(provider) as client:
                response = await client.post("/v1/chat", json={"prompt": "What is a chatbot?"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Route-Reason"], "model_classification")
        classifier, completion = requests
        self.assertEqual(classifier["reasoning_effort"], "low")
        self.assertEqual(classifier["max_completion_tokens"], 256)
        self.assertNotIn("reasoning_effort", completion)
        self.assertNotIn("max_completion_tokens", completion)

    async def test_hybrid_classifier_timeout_still_returns_a_completion(self):
        async def provider(request):
            payload = json.loads(request.content)
            if payload["messages"][0]["role"] == "system":
                await Event().wait()
            return httpx.Response(200, json={
                "model": "requested-model", "choices": [{"message": {"content": "Cheap reply"}}],
            })

        with (
            patch.dict(os.environ, {"ROUTEPROOF_ROUTER": "hybrid", "LLM_STRONG_MODEL": "strong-model"}),
            patch("router.CLASSIFY_TIMEOUT_SECONDS", 0.01),
        ):
            async with self.client(provider) as client:
                reply = await client.post("/v1/chat", json={"prompt": "Hello"})

        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.headers["X-Route-Reason"], "classifier_unavailable:simple_prompt")
        self.assertEqual([(a["purpose"], a["error"]) for a in self.attempts(reply)],
                         [("routing", "Model provider timed out"), ("completion", None)])

    async def test_fallback_keeps_the_original_strong_route_in_the_log(self):
        def provider(request):
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            model = json.loads(request.content)["model"]
            if model == "strong-model":
                return httpx.Response(503)
            return httpx.Response(200, json={
                "model": "backup", "choices": [{"message": {"content": "Backup reply"}}],
            })

        with patch.dict(os.environ, {"LLM_STRONG_MODEL": "strong-model", "LLM_FALLBACK_MODEL": "backup"}), \
                patch("provider.sleep"):
            async with self.client(provider) as client:
                response = await client.post("/v1/chat", json={"prompt": "Please refactor this"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model"], "backup")
        self.assertEqual(response.headers["X-Route-Tier"], "strong")
        row = self.logged_request(response)
        self.assertEqual((row["route_tier"], row["route_reason"], row["routed_model"], row["model"]),
                         ("strong", "complex_keyword", "strong-model", "backup"))
        self.assertEqual([row["model"] for row in self.attempts(response)], ["strong-model"] * 3 + ["backup"])

    async def test_shared_strong_and_fallback_model_is_only_tried_as_the_route(self):
        with patch.dict(os.environ, {"LLM_STRONG_MODEL": "backup", "LLM_FALLBACK_MODEL": "backup"}), \
                patch("provider.sleep"):
            async with self.client(lambda _: httpx.Response(503)) as client:
                response = await client.post("/v1/chat", json={"prompt": "Please refactor this"})

        self.assertEqual(response.status_code, 502)
        self.assertEqual([(row["model"], row["is_fallback"]) for row in self.attempts(response)], [("backup", 0)] * 3)

    async def test_agent_feeds_tool_results_back_and_logs_all_model_turns(self):
        sequence = iter([("lookup", {"sku": "atlas", "field": "price"}),
                         ("calculator", {"operation": "multiply", "left": 12.5, "right": 4}), None])
        sent = []

        def provider(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "strong-model")
            self.assertEqual([tool["function"]["name"] for tool in payload["tools"]], ["calculator", "lookup"])
            sent.append(payload["messages"])
            call = next(sequence)
            message = {"content": "50"} if call is None else {"content": None, "tool_calls": [{
                "id": f"call_{len(sent)}", "type": "function",
                "function": {"name": call[0], "arguments": json.dumps(call[1])},
            }]}
            return httpx.Response(200, json={
                "model": "strong-model", "choices": [{"message": message}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            })

        with patch.dict(os.environ, {
            "LLM_STRONG_MODEL": "strong-model",
            "LLM_STRONG_INPUT_USD_PER_MILLION": "5",
            "LLM_STRONG_OUTPUT_USD_PER_MILLION": "20",
        }):
            async with self.client(provider) as client:
                response = await client.post("/v1/agent", json={"prompt": "Multi-step task. Find the cost of four ATLAS."})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Route-Tier"], "strong")
        self.assertEqual(response.headers["X-Cache"], "BYPASS")
        result = response.json()
        self.assertEqual((result["status"], result["steps"], result["answer"]), ("completed", 3, "50"))
        self.assertEqual([(event["step"], event["name"], event["result"]) for event in result["tool_calls"]],
                         [(1, "lookup", "12.5"), (2, "calculator", "50")])
        for step, value in enumerate(("12.5", "50"), start=1):
            message = sent[step][-1]
            self.assertEqual((message["role"], message["tool_call_id"], json.loads(message["content"])),
                             ("tool", f"call_{step}", {"value": value}))
            self.assertEqual(sent[step][-2]["tool_calls"][0]["id"], message["tool_call_id"])
        self.assertEqual(result["estimated_cost_usd"], "0.0045")
        row = self.logged_request(response)
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (300, 150))
        self.assertEqual(len(self.attempts(response)), 3)

    async def test_agent_returns_tool_errors_to_model_and_stops_at_step_limit(self):
        count = 0

        def provider(request):
            nonlocal count
            count += 1
            messages = json.loads(request.content)["messages"]
            if count > 1:
                self.assertEqual(json.loads(messages[-1]["content"]), {"error": "Cannot divide by zero"})
            return httpx.Response(200, json={
                "model": "requested-model", "choices": [{"message": {"tool_calls": [{
                    "id": f"call_{count}", "type": "function", "function": {
                        "name": "calculator", "arguments": '{"operation":"divide","left":1,"right":0}',
                    },
                }]}}],
            })

        async with self.client(provider) as client:
            response = await client.post("/v1/agent", json={"prompt": "Perform arithmetic"})

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual((result["status"], result["steps"], result["answer"]), ("step_limit", 5, None))
        self.assertEqual([event["error"] for event in result["tool_calls"]], ["Cannot divide by zero"] * 4)
        self.assertEqual(len(self.attempts(response)), 5)

    async def test_benchmark_policies_compare_both_tiers_and_charge_only_auto_for_routing(self):
        calls = []

        def provider(request):
            payload = json.loads(request.content)
            is_agent_turn = "tools" in payload
            calls.append((payload["model"], is_agent_turn))
            answer = "ready" if is_agent_turn else "strong"
            return httpx.Response(200, json={
                "model": payload["model"], "choices": [{"message": {"content": answer}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            })

        with patch.dict(os.environ, {
            "ROUTEPROOF_ROUTER": "hybrid", "LLM_STRONG_MODEL": "strong-model",
            "LLM_STRONG_INPUT_USD_PER_MILLION": "5", "LLM_STRONG_OUTPUT_USD_PER_MILLION": "20",
        }):
            async with self.client(provider) as client:
                config = (await client.get("/v1/agent/config")).json()
                cheap = await client.post("/v1/agent", json={"prompt": "Please debug this", "policy": "cheap"})
                strong = await client.post("/v1/agent", json={"prompt": "Reply with exactly ready", "policy": "strong"})
                auto = await client.post("/v1/agent", json={"prompt": "Reply with exactly ready", "policy": "auto"})

        self.assertEqual(config, {"mode": "live", "router": "hybrid",
                                  "cheap_model": "requested-model", "strong_model": "strong-model"})
        self.assertEqual([r.status_code for r in (cheap, strong, auto)], [200, 200, 200])
        self.assertEqual([r.headers["X-Route-Reason"] for r in (cheap, strong, auto)],
                         ["policy_cheap", "policy_strong", "model_classification"])
        self.assertEqual([r.headers["X-Cache"] for r in (cheap, strong, auto)], ["BYPASS"] * 3)
        self.assertEqual(calls, [("requested-model", True), ("strong-model", True),
                                 ("requested-model", False), ("strong-model", True)])
        self.assertEqual([r.json()["estimated_cost_usd"] for r in (cheap, strong, auto)],
                         ["0.00003", "0.00007", "0.00010"])

    async def test_benchmark_disables_cross_model_fallback_but_regular_agent_uses_it(self):
        def provider(request):
            model = json.loads(request.content)["model"]
            if model == "requested-model":
                return httpx.Response(503)
            return httpx.Response(200, json={"model": model, "choices": [{"message": {"content": "ready"}}]})

        with patch.dict(os.environ, {"LLM_FALLBACK_MODEL": "backup"}), patch("provider.sleep"):
            async with self.client(provider) as client:
                for policy in ("cheap", "auto"):
                    benchmark = await client.post("/v1/agent", json={"prompt": "Hello", "policy": policy})
                    self.assertEqual(benchmark.status_code, 502)
                    self.assertEqual([a["model"] for a in self.attempts(benchmark)], ["requested-model"] * 3)
                regular = await client.post("/v1/agent", json={"prompt": "Hello"})

        self.assertEqual(regular.status_code, 200)
        self.assertEqual(regular.json()["model"], "backup")

    async def test_startup_upgrades_existing_database_without_losing_rows(self):
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("""
                CREATE TABLE chat_requests (
                    request_id TEXT PRIMARY KEY NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    model TEXT, input_tokens INTEGER, output_tokens INTEGER, estimated_cost_usd TEXT,
                    latency_ms REAL NOT NULL, status TEXT NOT NULL, http_status INTEGER NOT NULL,
                    provider_status INTEGER
                )
            """)
            db.execute("""
                INSERT INTO chat_requests (request_id, model, latency_ms, status, http_status)
                VALUES ('old-request', 'demo', 30, 'success', 200)
            """)

        with patch.dict(os.environ, {"ROUTEPROOF_MODE": "demo"}):
            async with self.client() as client:
                response = await client.post("/v1/chat", json={"prompt": "Hello"})
            async with self.client():
                pass

        old, = self.rows("SELECT * FROM chat_requests WHERE request_id = 'old-request'")
        self.assertEqual((old["model"], old["latency_ms"], old["cache_hit"]), ("demo", 30, 0))
        self.assertEqual((old["route_tier"], old["route_reason"], old["routed_model"]), (None, None, None))
        self.assertEqual(len(self.attempts(response)), 1)
