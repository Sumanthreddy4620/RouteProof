import json
import re


NUMBER = r"-?\d{1,12}(?:\.\d{1,12})?"
LOOKUP = re.compile(r"\b(price|stock|category) of SKU ([a-z]+)\b", re.IGNORECASE)
CALCULATION = re.compile(rf"\bcompute ({NUMBER}|that value) ([+*/-]) ({NUMBER})\b", re.IGNORECASE)
WORD_TASK = re.compile(r"\bword ([a-z]+)\b", re.IGNORECASE)
OPERATORS = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}


def tool_message(name: str, arguments: dict[str, str | int | float], index: int) -> dict:
    return {"content": None, "tool_calls": [{
        "id": f"call_demo_{index}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


def parse_number(value: str) -> int | float:
    return float(value) if "." in value else int(value)


def demo_agent_message(messages: list[dict]) -> dict:
    """Simulate model turns for the supported demo prompt formats."""
    prompt = next(message["content"] for message in messages if message["role"] == "user")
    results = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
    if results and "error" in results[-1]:
        return {"content": "The tool could not complete the request."}

    lookup = LOOKUP.search(prompt)
    calculation = CALCULATION.search(prompt)
    if lookup and not results:
        field, sku = lookup.groups()
        return tool_message("lookup", {"sku": sku.upper(), "field": field.lower()}, 1)
    if calculation and len(results) == int(lookup is not None):
        left, symbol, right = calculation.groups()
        if left.casefold() == "that value" and results:
            left = results[-1]["value"]
        if re.fullmatch(NUMBER, left):
            return tool_message("calculator", {
                "operation": OPERATORS[symbol], "left": parse_number(left), "right": parse_number(right),
            }, len(results) + 1)
    if results:
        return {"content": results[-1]["value"]}

    exact = re.match(r"reply with exactly ([a-z]+)\b", prompt, re.IGNORECASE)
    if exact:
        return {"content": exact[1]}
    word = WORD_TASK.search(prompt)
    if word:
        value = word[1]
        choices = {
            "uppercase": value.upper(), "lowercase": value.lower(), "reverse": value[::-1],
            "how many letters": str(len(value)), "return the middle letter": value[len(value) // 2],
        }
        for prefix, answer in choices.items():
            if prompt.casefold().startswith(prefix):
                return {"content": answer}
    return {"content": "Demo mode supports sample arithmetic, catalog lookups, and word tasks."}
