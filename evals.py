import argparse
import json
import math
import re
import sys
from decimal import Decimal
from pathlib import Path
from time import perf_counter, sleep

import httpx
from pydantic import BaseModel, TypeAdapter

from agent import AGENT_PATH, AgentPolicy, AgentResult, ToolEvent


CASES_PATH = Path(__file__).with_name("eval_cases.json")
SUITE_PATHS = {"core": CASES_PATH, "challenge": CASES_PATH.with_name("eval_cases_challenge.json")}
NUMERIC_ANSWER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)


class ExpectedTool(BaseModel):
    name: str
    arguments: dict[str, str | int | float]


class EvalCase(BaseModel):
    id: str
    prompt: str
    expected_answer: str | int | float
    case_sensitive: bool = False
    expected_tools: list[ExpectedTool]
    max_steps: int


def load_suite(suite: str) -> tuple[bytes, list[EvalCase]]:
    source = SUITE_PATHS[suite].read_bytes()
    return source, TypeAdapter(list[EvalCase]).validate_json(source)


def answer_matches(answer: str | None, case: EvalCase) -> bool:
    if answer is None:
        return False
    if isinstance(case.expected_answer, str):
        actual = " ".join(answer.split())
        expected = " ".join(case.expected_answer.split())
        return actual == expected if case.case_sensitive else actual.casefold() == expected.casefold()
    numeric = answer.strip()
    return NUMERIC_ANSWER.fullmatch(numeric) is not None and math.isclose(
        float(numeric), case.expected_answer, rel_tol=0, abs_tol=1e-6
    )


def tool_matches(event: ToolEvent, expected: ExpectedTool) -> bool:
    if event.name != expected.name or event.error is not None or event.arguments is None or event.result is None:
        return False
    if event.arguments == expected.arguments:
        return True
    operation = expected.arguments.get("operation")
    if expected.name == "calculator" and operation in {"add", "multiply"}:
        return event.arguments == {
            "operation": operation, "left": expected.arguments["right"], "right": expected.arguments["left"],
        }
    return False


def score(case: EvalCase, result: AgentResult | None) -> dict[str, bool]:
    if result is None:
        return {"answer_pass": False, "tools_pass": False, "steps_pass": False, "passed": False}

    answer_pass = answer_matches(result.answer, case)
    calls = result.tool_calls
    tool_steps = [event.step for event in calls]
    tools_pass = (
        len(calls) == len(case.expected_tools)
        and all(tool_matches(event, expected) for event, expected in zip(calls, case.expected_tools))
        and all(1 <= step < result.steps for step in tool_steps)
        and all(first < second for first, second in zip(tool_steps, tool_steps[1:]))
    )
    steps_pass = result.status == "completed" and 1 <= result.steps <= case.max_steps
    return {
        "answer_pass": answer_pass, "tools_pass": tools_pass, "steps_pass": steps_pass,
        "passed": answer_pass and tools_pass and steps_pass,
    }


def gateway_problem(client: httpx.Client) -> str | None:
    try:
        response = client.get("/openapi.json", timeout=3)
    except httpx.RequestError as exc:
        return f"Cannot reach the gateway at {client.base_url} ({type(exc).__name__}). Start Uvicorn or check --base-url."
    if not response.is_success:
        return f"Gateway schema returned HTTP {response.status_code}. Check --base-url and the running app."
    try:
        schema = response.json()
    except ValueError:
        return "The running server did not return a valid gateway schema. Check --base-url."
    paths = schema.get("paths") if isinstance(schema, dict) else None
    agent = paths.get(AGENT_PATH) if isinstance(paths, dict) else None
    if not isinstance(agent, dict) or "post" not in agent:
        return f"The running server does not expose POST {AGENT_PATH}. Restart Uvicorn from the current RouteProof folder."
    return None


def run_case(client: httpx.Client, case: EvalCase, policy: AgentPolicy | None = None) -> dict:
    result = None
    entry = {"id": case.id, "expected_answer": case.expected_answer}
    body = {"prompt": case.prompt}
    if policy is not None:
        body["policy"] = policy
    start = perf_counter()
    try:
        response = client.post(
            AGENT_PATH, json=body, headers={"Cache-Control": "no-store"}
        )
    except httpx.RequestError as exc:
        entry["error"] = type(exc).__name__
    else:
        entry["http_status"] = response.status_code
        entry["request_id"] = response.headers.get("X-Request-ID")
        entry["route_tier"] = response.headers.get("X-Route-Tier")
        entry["route_reason"] = response.headers.get("X-Route-Reason")
        if response.is_success:
            try:
                payload = response.json()
                result = AgentResult.model_validate(payload)
            except ValueError:
                entry["error"] = "Invalid agent response"
            else:
                entry.update(result.model_dump())
                entry["estimated_cost_usd"] = payload.get("estimated_cost_usd")
        else:
            entry["error"] = f"Gateway returned HTTP {response.status_code}"
    entry["latency_ms"] = round((perf_counter() - start) * 1000, 3)
    entry.update(score(case, result))
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the RouteProof agent evaluation against a running gateway.")
    parser.add_argument("--suite", choices=SUITE_PATHS, default="core", help="Fixed evaluation suite")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Gateway URL")
    parser.add_argument("--limit", type=int, help="Run only the first N cases")
    parser.add_argument("--delay", type=float, default=0, help="Seconds to wait between cases")
    parser.add_argument("--output", type=Path, help="Write summary and per-case results to this JSON file")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be a finite nonnegative number")

    _, cases = load_suite(args.suite)
    cases = cases[:args.limit]
    results = []
    with httpx.Client(base_url=args.base_url, timeout=70, trust_env=False) as client:
        if problem := gateway_problem(client):
            print(f"Cannot start evaluation. {problem}", file=sys.stderr)
            return 2
        for index, case in enumerate(cases):
            if index and args.delay:
                sleep(args.delay)
            result = run_case(client, case)
            results.append(result)
            if "error" in result:
                print(f"ERROR {case.id}: {result['error']}")
                continue
            outcome = "PASS" if result["passed"] else "FAIL"
            print(f"{outcome} {case.id}: answer={result['answer_pass']} tools={result['tools_pass']} "
                  f"steps={result['steps_pass']} ({result.get('steps', '-')}/{case.max_steps})")

    summary = {"tasks": len(results)}
    for check in ("answer_pass", "tools_pass", "steps_pass", "passed"):
        summary[check] = sum(result[check] for result in results)
    costs = [Decimal(result["estimated_cost_usd"]) for result in results if result.get("estimated_cost_usd") is not None]
    summary["estimated_cost_usd"] = str(sum(costs, Decimal(0))) if len(costs) == len(results) else None
    print(f"Passed {summary['passed']}/{summary['tasks']} tasks. "
          f"Answers {summary['answer_pass']}, tools {summary['tools_pass']}, steps {summary['steps_pass']}.")
    if args.output:
        report = {"suite": args.suite, "summary": summary, "results": results}
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if summary["passed"] == summary["tasks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
