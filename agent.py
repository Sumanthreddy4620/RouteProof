import json
import operator
from decimal import Decimal
from typing import Literal

import httpx
from pydantic import BaseModel

from provider import ModelTarget, ProviderAttempt, ToolCall, request_completion


AgentPolicy = Literal["auto", "cheap", "strong"]
AGENT_PATH = "/v1/agent"
AGENT_CONFIG_PATH = f"{AGENT_PATH}/config"
MAX_STEPS = 5
MAX_TOOL_CALLS = 4
MAX_OPERAND = 1_000_000_000
OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}
CATALOG = {
    "ATLAS": {"price": "12.5", "stock": "18", "category": "notebooks"},
    "BEACON": {"price": "8", "stock": "25", "category": "pens"},
    "COVE": {"price": "6.75", "stock": "12", "category": "stickers"},
    "DELTA": {"price": "19.95", "stock": "9", "category": "backpacks"},
    "EMBER": {"price": "4.2", "stock": "40", "category": "markers"},
}
AGENT_INSTRUCTIONS = (
    "Answer the user's task. If the user explicitly asks for no tools, work without tools "
    "and prefer a short, exact method over exhaustive enumeration. "
    "Otherwise, use lookup for facts about a catalog SKU and calculator for arithmetic. "
    "Make every explicitly requested tool call in the specified order, even if you can infer the result. "
    "Call one tool at a time and wait for its result before using it in another call. "
    "After completing the requested tool calls, return only the answer in the requested format."
)


def tool_schema(name: str, description: str, properties: dict[str, object]) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool_schema("calculator", "Do one operation on two numbers. For subtraction use left - right, or left / right for division.", {
        "operation": {"type": "string", "enum": list(OPERATIONS)},
        "left": {"type": "number"},
        "right": {"type": "number"},
    }),
    tool_schema("lookup", "Find one field for a SKU in the local store catalog.", {
        "sku": {"type": "string"},
        "field": {"type": "string", "enum": ["price", "stock", "category"]},
    }),
]


class ToolEvent(BaseModel):
    step: int
    name: str
    arguments: dict[str, str | int | float] | None = None
    result: str | None = None
    error: str | None = None


class AgentResult(BaseModel):
    status: Literal["completed", "step_limit", "tool_limit", "invalid_reply"]
    model: str
    answer: str | None = None
    steps: int
    tool_calls: list[ToolEvent]


class AgentConfig(BaseModel):
    mode: Literal["demo", "live"]
    router: Literal["rules", "hybrid"]
    cheap_model: str
    strong_model: str | None


def execute_tool(call: ToolCall, step: int) -> ToolEvent:
    name = call.function.name
    try:
        args = json.loads(call.function.arguments)
        if not isinstance(args, dict):
            raise ValueError
    except (ValueError, RecursionError):
        return ToolEvent(step=step, name=name, error="Tool arguments must be a JSON object")

    if name == "calculator":
        operation, left, right = args.get("operation"), args.get("left"), args.get("right")
        if (
            set(args) != {"operation", "left", "right"}
            or not isinstance(operation, str)
            or operation not in OPERATIONS
            or any(type(n) not in (int, float) or not -MAX_OPERAND <= n <= MAX_OPERAND for n in (left, right))
        ):
            return ToolEvent(step=step, name=name, error="Calculator requires a supported operation and two finite numbers")
        if operation == "divide" and right == 0:
            return ToolEvent(step=step, name=name, error="Cannot divide by zero")
        value = OPERATIONS[operation](Decimal(str(left)), Decimal(str(right)))
        return ToolEvent(step=step, name=name, arguments=args, result=format(value.normalize(), "f"))

    if name == "lookup":
        sku, key = args.get("sku"), args.get("field")
        if set(args) != {"sku", "field"} or not isinstance(sku, str) or not isinstance(key, str):
            return ToolEvent(step=step, name=name, error="Lookup requires a SKU and a field")
        sku, key = sku.strip().upper(), key.strip().lower()
        if sku not in CATALOG or key not in CATALOG[sku]:
            return ToolEvent(step=step, name=name, error="Unknown catalog SKU or field")
        return ToolEvent(step=step, name=name, arguments={"sku": sku, "field": key}, result=CATALOG[sku][key])

    return ToolEvent(step=step, name=name, error="Unknown tool")


async def run_agent(
    client: httpx.AsyncClient, prompt: str, primary: ModelTarget,
    fallback: ModelTarget | None, attempts: list[ProviderAttempt],
) -> AgentResult:
    messages: list[dict[str, object]] = [
        {"role": "system", "content": AGENT_INSTRUCTIONS},
        {"role": "user", "content": prompt},
    ]
    trace: list[ToolEvent] = []
    for step in range(1, MAX_STEPS + 1):
        completion = await request_completion(client, messages, primary, fallback, attempts, tools=TOOLS)
        choice = completion.choices[0]
        message = choice.message
        result = AgentResult(status="invalid_reply", model=completion.model, steps=step, tool_calls=trace)
        if choice.finish_reason in {"length", "content_filter"}:
            return result
        calls = message.tool_calls
        if not calls:
            answer = (message.content or "").strip()
            if choice.finish_reason in {None, "stop"} and answer:
                result.status = "completed"
                result.answer = answer
            return result
        if step == MAX_STEPS:
            result.status = "step_limit"
            return result
        if len(trace) + len(calls) > MAX_TOOL_CALLS:
            result.status = "tool_limit"
            return result
        if len({call.id for call in calls}) != len(calls):
            return result

        messages.append({"role": "assistant", **message.model_dump(exclude_none=True)})
        for call in calls:
            event = execute_tool(call, step)
            trace.append(event)
            output = {"error": event.error} if event.error else {"value": event.result}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)})

    raise AssertionError("The agent loop must return at its step limit")
