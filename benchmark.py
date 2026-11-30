import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from html import escape
from pathlib import Path
from statistics import median
from time import sleep

import httpx

from agent import AGENT_CONFIG_PATH, AgentConfig, AgentPolicy
from evals import SUITE_PATHS, gateway_problem, load_suite, run_case


POLICIES: tuple[AgentPolicy, ...] = ("cheap", "strong", "auto")
POLICY_LABELS = {"cheap": "Always cheap", "strong": "Always strong", "auto": "Auto-routing"}
COLORS = {"cheap": "#1d4ed8", "strong": "#7e22ce", "auto": "#047857"}


def reported_cost(value: object) -> Decimal | None:
    if not isinstance(value, str):
        return None
    try:
        cost = Decimal(value)
    except InvalidOperation:
        return None
    return cost if cost.is_finite() and cost >= 0 else None


def summarize(results: list[dict]) -> dict:
    count = len(results)
    passed = sum(result["passed"] for result in results)
    costs = [reported_cost(result.get("estimated_cost_usd")) for result in results]
    known = [cost for cost in costs if cost is not None]
    subtotal = sum(known, Decimal(0))
    return {
        "tasks": count,
        "passed": passed,
        "pass_rate_pct": round(100 * passed / count, 2),
        "answer_pass": sum(result["answer_pass"] for result in results),
        "tools_pass": sum(result["tools_pass"] for result in results),
        "steps_pass": sum(result["steps_pass"] for result in results),
        "errors": sum("error" in result for result in results),
        "median_latency_ms": round(median(result["latency_ms"] for result in results), 2),
        "costs_reported": len(known),
        "reported_cost_subtotal_usd": str(subtotal) if known else None,
        "estimated_cost_usd": str(subtotal) if len(known) == count else None,
    }


def auto_vs_strong(summaries: dict[str, dict]) -> dict:
    auto, strong = summaries["auto"], summaries["strong"]
    auto_cost = reported_cost(auto["estimated_cost_usd"])
    strong_cost = reported_cost(strong["estimated_cost_usd"])
    savings = None
    if auto_cost is not None and strong_cost is not None and strong_cost > 0:
        savings = float(round(100 * (strong_cost - auto_cost) / strong_cost, 2))
    return {
        "cost_savings_pct": savings,
        "pass_rate_gap_points": round(strong["pass_rate_pct"] - auto["pass_rate_pct"], 2),
    }


def format_summary(label: str, row: dict, *, include_latency: bool = False) -> str:
    cost = row["estimated_cost_usd"]
    estimate = f"${Decimal(cost):.6f}" if cost is not None else "unknown"
    if cost is None and row["reported_cost_subtotal_usd"] is not None:
        subtotal = Decimal(row["reported_cost_subtotal_usd"])
        estimate += f" (${subtotal:.6f} subtotal for {row['costs_reported']}/{row['tasks']} tasks)"
    latency = f", median latency {row['median_latency_ms']:.0f} ms" if include_latency else ""
    return f"{label}: {row['passed']}/{row['tasks']} passed, estimate {estimate}, {row['errors']} errors{latency}."


def render_chart(config: AgentConfig, summaries: dict[str, dict], *, suite: str = "core") -> str:
    costs = {policy: reported_cost(row["estimated_cost_usd"]) for policy, row in summaries.items()}
    max_cost = max((cost for cost in costs.values() if cost is not None), default=Decimal(0))
    left, right, top, bottom = 76, 548, 100, 350
    chart = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="440" viewBox="0 0 920 440" role="img">',
        '<title>RouteProof cost versus pass rate</title>',
        '<rect width="920" height="440" fill="#f8fafc"/>',
        '<g font-family="system-ui, sans-serif" fill="#0f172a">',
        '<text x="36" y="38" font-size="24" font-weight="700">Cost versus pass rate</text>',
    ]
    mode = "Simulated demo" if config.mode == "demo" else "Live provider run"
    subtitle = f"{mode} | {suite} suite | {config.router} router | {summaries['auto']['tasks']} tasks per policy"
    chart.append(f'<text x="36" y="64" font-size="14">{escape(subtitle)}</text>')
    for percent in (0, 25, 50, 75, 100):
        y = bottom - (bottom - top) * percent / 100
        chart.append(f'<path d="M {left} {y} H {right}" stroke="#cbd5e1"/>')
        chart.append(f'<text x="{left - 10}" y="{y + 4}" text-anchor="end" font-size="12">{percent}%</text>')
    chart.append(f'<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#475569"/>')
    for fraction in (range(5) if max_cost else (0,)):
        x = left + (right - left) * fraction / 4
        tick = f"${max_cost * fraction / 4:.3g}" if fraction else "$0"
        chart.append(f'<text x="{x}" y="{bottom + 20}" text-anchor="middle" font-size="12">{tick}</text>')
    chart.append(f'<text x="{(left + right) / 2}" y="405" text-anchor="middle" font-size="14">Estimated total USD</text>')
    chart.append('<text x="20" y="225" text-anchor="middle" font-size="14" transform="rotate(-90 20 225)">Task pass rate</text>')

    for index, policy in enumerate(POLICIES):
        row, cost, color = summaries[policy], costs[policy], COLORS[policy]
        percent = row["pass_rate_pct"]
        legend_y = 112 + index * 74
        chart.append(f'<circle cx="598" cy="{legend_y - 5}" r="5" fill="{color}"/>')
        chart.append(f'<text x="611" y="{legend_y}" font-size="16" font-weight="700">{POLICY_LABELS[policy]}</text>')
        if cost is not None:
            cost_text = f"${cost:.6f} estimated"
        elif (subtotal := reported_cost(row.get("reported_cost_subtotal_usd"))) is not None:
            cost_text = f"${subtotal:.6f} subtotal ({row['costs_reported']}/{row['tasks']})"
        else:
            cost_text = "Cost unavailable"
        chart.append(f'<text x="611" y="{legend_y + 22}" font-size="13">{percent:.2f}% passed | {cost_text}</text>')
        chart.append(f'<text x="611" y="{legend_y + 40}" font-size="12">Median latency {row["median_latency_ms"]:.0f} ms</text>')
        if cost is not None:
            x = left + (right - left) * float(cost / max_cost) if max_cost else left
            y = bottom - (bottom - top) * percent / 100
            radius = 9 - index * 3
            chart.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}" stroke="#f8fafc" stroke-width="1"/>')

    if all(cost is None for cost in costs.values()):
        chart.append('<text x="312" y="222" text-anchor="middle" font-size="14">No complete cost estimates to plot</text>')
    chart.append('</g></svg>')
    return "\n".join(chart) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare RouteProof agent performance under three model policies.")
    parser.add_argument("--suite", choices=(*SUITE_PATHS, "all"), default="core", help="Fixed evaluation suite")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running gateway URL")
    parser.add_argument("--limit", type=int, help="Run the first N cases per policy")
    parser.add_argument("--delay", type=float, help="Seconds between requests. Defaults to 0 for demo and 6 for live.")
    parser.add_argument("--output-dir", type=Path, help="Directory for the report and chart")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.delay is not None and (not math.isfinite(args.delay) or args.delay < 0):
        parser.error("--delay must be a finite nonnegative number")

    combined = args.suite == "all"
    suite_names = tuple(SUITE_PATHS) if combined else (args.suite,)
    datasets = {suite: load_suite(suite) for suite in suite_names}
    source = b"\n".join(source for source, _ in datasets.values())
    cases = [(suite, case) for suite, (_, suite_cases) in datasets.items() for case in suite_cases][:args.limit]
    report_dir = "benchmark" if args.suite == "core" else f"benchmark-{args.suite}"
    output_dir = args.output_dir or Path("reports", report_dir)
    if not cases:
        parser.error("The evaluation dataset must contain at least one case")
    results: dict[str, list[dict]] = {policy: [] for policy in POLICIES}

    with httpx.Client(base_url=args.base_url, timeout=70, trust_env=False) as client:
        if problem := gateway_problem(client):
            print(problem, file=sys.stderr)
            return 2
        try:
            response = client.get(AGENT_CONFIG_PATH, timeout=3)
            response.raise_for_status()
            config = AgentConfig.model_validate_json(response.content)
        except httpx.HTTPError as exc:
            print(f"Could not read benchmark settings ({type(exc).__name__}). Restart the current gateway.", file=sys.stderr)
            return 2
        except ValueError:
            print("The gateway returned invalid benchmark settings.", file=sys.stderr)
            return 2
        if config.strong_model is None:
            print("Configure LLM_STRONG_MODEL before comparing the policies.", file=sys.stderr)
            return 2

        delay = args.delay if args.delay is not None else (6 if config.mode == "live" else 0)
        print(f"{config.mode.title()} {args.suite} benchmark using the {config.router} router, {len(cases)} tasks per policy.", flush=True)
        for index, (suite, case) in enumerate(cases):
            offset = index % len(POLICIES)
            for policy in POLICIES[offset:] + POLICIES[:offset]:
                if delay and any(results.values()):
                    sleep(delay)
                result = run_case(client, case, policy)
                if combined:
                    result["suite"] = suite
                results[policy].append(result)
                outcome = result.get("error") or ("PASS" if result["passed"] else "FAIL")
                print(f"{policy:6} {case.id:10} {outcome}", flush=True)

    summaries = {policy: summarize(rows) for policy, rows in results.items()}
    policy_reports = {policy: {"summary": summaries[policy], "results": rows} for policy, rows in results.items()}
    if combined:
        for policy, rows in results.items():
            by_suite = {suite: [] for suite in suite_names}
            for row in rows:
                by_suite[row["suite"]].append(row)
            policy_reports[policy]["suite_summaries"] = {
                suite: summarize(suite_rows) for suite, suite_rows in by_suite.items() if suite_rows
            }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite,
        "dataset_sha256": hashlib.sha256(source).hexdigest(),
        "gateway": config.model_dump(),
        "conditions": {"cache": "bypassed", "cross_model_fallback": "disabled", "delay_seconds": delay},
        "policies": policy_reports,
        "auto_vs_strong": auto_vs_strong(summaries),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "cost-vs-pass-rate.svg").write_text(render_chart(config, summaries, suite=args.suite), encoding="utf-8")
    for policy, row in summaries.items():
        print(format_summary(POLICY_LABELS[policy], row, include_latency=combined))
        for suite, suite_row in policy_reports[policy].get("suite_summaries", {}).items():
            print(format_summary(f"  {suite.title()}", suite_row, include_latency=True))
    print(f"Wrote {output_dir.resolve()}")
    if config.mode == "demo" and any(row["passed"] != row["tasks"] for row in summaries.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
