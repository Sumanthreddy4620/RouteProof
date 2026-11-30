import hashlib
import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

import httpx

from agent import AgentConfig
from benchmark import auto_vs_strong, main, render_chart, summarize
from evals import load_suite


class BenchmarkTests(unittest.TestCase):
    def run_benchmark(self, answer_request, *options):
        def gateway(request):
            if request.url.path == "/openapi.json":
                return httpx.Response(200, json={"paths": {"/v1/agent": {"post": {}}}})
            if request.url.path == "/v1/agent/config":
                return httpx.Response(200, json={"mode": "live", "router": "hybrid",
                                                 "cheap_model": "cheap-model", "strong_model": "strong-model"})
            self.assertEqual((request.method, request.url.path), ("POST", "/v1/agent"))
            return httpx.Response(200, json=answer_request(json.loads(request.content)))

        client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(gateway))
        stdout = StringIO()
        with TemporaryDirectory() as directory:
            argv = ["benchmark", "--delay", "0", "--output-dir", directory, *options]
            with (
                patch("sys.argv", argv),
                patch("benchmark.httpx.Client", return_value=client),
                patch("sys.stdout", stdout),
            ):
                self.assertEqual(main(), 0)
            report = json.loads((Path(directory) / "benchmark.json").read_text(encoding="utf-8"))
            chart = (Path(directory) / "cost-vs-pass-rate.svg").read_text(encoding="utf-8")
        return report, chart, stdout.getvalue()

    def test_challenge_flag_sends_challenge_case_to_each_policy_and_labels_report(self):
        source, cases = load_suite("challenge")
        first = cases[0]
        submitted = []

        def answer_request(body):
            submitted.append(body)
            return {"model": "test", "status": "completed", "steps": 1,
                    "answer": str(first.expected_answer), "tool_calls": []}

        report, chart, _ = self.run_benchmark(answer_request, "--suite", "challenge", "--limit", "1")

        self.assertEqual(submitted, [{"prompt": first.prompt, "policy": policy} for policy in ("cheap", "strong", "auto")])
        self.assertEqual(report["suite"], "challenge")
        self.assertEqual(report["dataset_sha256"], hashlib.sha256(source).hexdigest())
        self.assertTrue(all(group["summary"]["passed"] == 1 for group in report["policies"].values()))
        self.assertIn("challenge suite", chart)

    def test_all_suite_reports_overall_and_per_suite_results(self):
        core_source, core = load_suite("core")
        challenge_source, challenge = load_suite("challenge")
        cases = {case.prompt: case for case in core + challenge}
        submitted = []

        def answer_request(body):
            case, policy = cases[body["prompt"]], body["policy"]
            submitted.append((case.id, policy))
            miss = policy == "auto" and case.id == "reason-05"
            tool_calls = [
                {**tool.model_dump(), "step": step, "result": "test"}
                for step, tool in enumerate(case.expected_tools, 1)
            ]
            return {
                "model": "test", "status": "completed", "steps": len(tool_calls) + 1,
                "answer": None if miss else str(case.expected_answer), "tool_calls": tool_calls,
                "estimated_cost_usd": None if miss else "0.01",
            }

        for limit, selected in ((None, core + challenge), (1, core[:1])):
            with self.subTest(limit=limit):
                submitted.clear()
                options = ["--suite", "all"]
                if limit is not None:
                    options.extend(["--limit", str(limit)])
                report, chart, stdout = self.run_benchmark(answer_request, *options)

                self.assertCountEqual(
                    submitted, [(case.id, policy) for case in selected for policy in ("cheap", "strong", "auto")],
                )
                self.assertEqual(report["suite"], "all")
                self.assertEqual(
                    report["dataset_sha256"], hashlib.sha256(b"\n".join((core_source, challenge_source))).hexdigest(),
                )
                auto = report["policies"]["auto"]
                self.assertEqual([row["id"] for row in auto["results"]], [case.id for case in selected])
                core_count = min(len(core), len(selected))
                self.assertEqual(
                    [row["suite"] for row in auto["results"]],
                    ["core"] * core_count + ["challenge"] * (len(selected) - core_count),
                )
                self.assertEqual(auto["suite_summaries"]["core"]["passed"], core_count)
                self.assertIn(f"{len(selected)} tasks per policy", chart)
                self.assertIn("median latency", stdout)
                if limit is None:
                    self.assertEqual(auto["summary"]["passed"], 35)
                    self.assertIsNone(auto["summary"]["estimated_cost_usd"])
                    self.assertEqual(auto["summary"]["reported_cost_subtotal_usd"], "0.35")
                    self.assertEqual(auto["suite_summaries"]["core"]["estimated_cost_usd"], "0.24")
                    self.assertEqual(auto["suite_summaries"]["challenge"]["passed"], 11)
                    self.assertIn("Challenge: 11/12 passed", stdout)
                else:
                    self.assertEqual(list(auto["suite_summaries"]), ["core"])

    def test_incomplete_costs_do_not_show_as_zero_or_inflate_savings(self):
        known = {"passed": True, "answer_pass": True, "tools_pass": True, "steps_pass": True,
                 "latency_ms": 200, "estimated_cost_usd": "0.02"}
        unknown = {"passed": False, "answer_pass": False, "tools_pass": False, "steps_pass": False,
                   "latency_ms": 50, "error": "Gateway returned HTTP 503"}
        auto = summarize([known, unknown])
        strong = summarize([known, known])
        self.assertEqual((auto["pass_rate_pct"], auto["costs_reported"], auto["errors"]), (50, 1, 1))
        self.assertIsNone(auto["estimated_cost_usd"])
        self.assertEqual(auto["reported_cost_subtotal_usd"], "0.02")
        self.assertEqual(strong["estimated_cost_usd"], "0.04")
        self.assertEqual(auto_vs_strong({"auto": auto, "strong": strong}),
                         {"cost_savings_pct": None, "pass_rate_gap_points": 50})
        self.assertEqual(auto_vs_strong({"auto": {**auto, "estimated_cost_usd": "0.01"}, "strong": strong}),
                         {"cost_savings_pct": 75, "pass_rate_gap_points": 50})

    def test_chart_labels_zero_cost_demo_and_handles_no_estimates(self):
        config = AgentConfig(mode="demo", router="rules", cheap_model="demo", strong_model="demo-strong")
        demo = {"tasks": 24, "pass_rate_pct": 100, "estimated_cost_usd": "0", "median_latency_ms": 20}
        zero_cost = {name: demo for name in ("cheap", "strong", "auto")}
        chart = render_chart(config, zero_cost)
        self.assertIsNotNone(ElementTree.fromstring(chart))
        self.assertIn("Simulated demo", chart)
        self.assertIn("$0.000000 estimated", chart)
        self.assertIsNone(auto_vs_strong(zero_cost)["cost_savings_pct"])
        unknown = {name: {**demo, "estimated_cost_usd": None} for name in zero_cost}
        self.assertIn("No complete cost estimates to plot", render_chart(config, unknown))
        unknown["cheap"].update(reported_cost_subtotal_usd="0.001", costs_reported=22)
        self.assertIn("$0.001000 subtotal (22/24)", render_chart(config, unknown))
