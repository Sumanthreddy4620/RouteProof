import json
import unittest
from io import StringIO
from unittest.mock import patch

import httpx

from agent import MAX_STEPS, MAX_TOOL_CALLS, AgentResult, ToolEvent, execute_tool
from evals import EvalCase, answer_matches, load_suite, main, score
from provider import ToolCall


class AgentEvalTests(unittest.TestCase):
    def test_challenge_workflows_are_distinct_and_fit_the_agent_limits(self):
        _, core = load_suite("core")
        _, challenge = load_suite("challenge")
        self.assertEqual(len(core), 24)
        self.assertEqual(len(challenge), 12)
        self.assertEqual(len({case.id for case in core + challenge}), len(core) + len(challenge))
        workflows = [case for case in challenge if case.expected_tools]
        self.assertEqual(len(workflows), 6)
        for case in workflows:
            with self.subTest(case=case.id):
                self.assertEqual(len(case.expected_tools), MAX_TOOL_CALLS)
                self.assertLessEqual(len(case.expected_tools) + 1, case.max_steps)
                self.assertLessEqual(case.max_steps, MAX_STEPS)
                for step, expected in enumerate(case.expected_tools, start=1):
                    call = ToolCall.model_validate({
                        "id": f"call_{step}", "type": "function", "function": {
                            "name": expected.name, "arguments": json.dumps(expected.arguments),
                        },
                    })
                    event = execute_tool(call, step)
                    self.assertIsNone(event.error)
                self.assertTrue(answer_matches(event.result, case))

    def test_unreachable_gateway_stops_before_scoring_tasks(self):
        def unreachable(request):
            raise httpx.ConnectError("refused", request=request)

        client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(unreachable))
        with (
            patch("evals.httpx.Client", return_value=client),
            patch("evals.run_case") as run_case,
            patch("sys.argv", ["evals"]),
            patch("sys.stderr", new_callable=StringIO) as errors,
        ):
            self.assertEqual(main(), 2)

        run_case.assert_not_called()
        self.assertIn("Cannot reach the gateway", errors.getvalue())

    def test_old_gateway_stops_before_scoring_tasks(self):
        def older_gateway(request):
            self.assertEqual((request.method, request.url.path), ("GET", "/openapi.json"))
            return httpx.Response(200, json={"paths": {"/v1/chat": {"post": {}}}})

        client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(older_gateway))
        with (
            patch("evals.httpx.Client", return_value=client),
            patch("evals.run_case") as run_case,
            patch("sys.argv", ["evals"]),
            patch("sys.stderr", new_callable=StringIO) as errors,
        ):
            self.assertEqual(main(), 2)

        run_case.assert_not_called()
        self.assertIn("does not expose POST /v1/agent", errors.getvalue())

    def test_calculator_rejects_code_and_other_non_numeric_operands(self):
        for bad in ("print('hello')", True, float("inf")):
            with self.subTest(operand=bad):
                call = ToolCall.model_validate({
                    "id": "call_1", "type": "function", "function": {
                        "name": "calculator",
                        "arguments": json.dumps({"operation": "add", "left": bad, "right": 2}),
                    },
                })
                event = execute_tool(call, 1)
                self.assertIsNotNone(event.error)
                self.assertIsNone(event.result)

    def test_correct_answer_does_not_cover_missing_or_wrong_tool_arguments(self):
        case = EvalCase.model_validate({
            "id": "multiply", "prompt": "Use the calculator to compute 18 * 24",
            "expected_answer": 432, "max_steps": 2,
            "expected_tools": [{"name": "calculator", "arguments": {"operation": "multiply", "left": 18, "right": 24}}],
        })
        result = AgentResult(status="completed", model="demo", answer="432.0000", steps=2, tool_calls=[])
        self.assertTrue(score(case, result)["answer_pass"])
        self.assertFalse(score(case, result)["passed"])
        result.tool_calls = [ToolEvent(step=1, name="calculator", result="432",
                                       arguments={"operation": "multiply", "left": 12, "right": 36})]
        self.assertFalse(score(case, result)["tools_pass"])
        result.tool_calls[0].arguments = {"operation": "multiply", "left": 24, "right": 18}
        self.assertTrue(score(case, result)["passed"])
        result.steps = 3
        self.assertFalse(score(case, result)["steps_pass"])

    def test_uppercase_task_scores_case(self):
        case = EvalCase(id="case", prompt="Uppercase cedar", expected_answer="CEDAR",
                        case_sensitive=True, expected_tools=[], max_steps=1)
        result = AgentResult(status="completed", model="demo", answer="cedar", steps=1, tool_calls=[])
        self.assertFalse(score(case, result)["answer_pass"])
