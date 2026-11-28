"""Lesson 2 lab: working versions, used by resync() and by the first cell's demo.

Read these only after you have tried. The notebook builds the same code step by step.
Code licence: MIT.
"""
import copy
import json
import re

from helpers import recorded_model, show_check, show_reply

SYSTEM = "You are the assistant of a small shop. Use the tools to answer."
PRICES = {"notebook": 2.50, "pen": 1.20, "bag": 15.00}
STOCK = {"notebook": 40, "pen": 0, "bag": 7}


def get_price(item):
    if item not in PRICES:
        raise ValueError(f"we do not sell {item}; we sell {', '.join(PRICES)}")
    return PRICES[item]


def multiply(a, b):
    return round(a * b, 2)


def get_stock(item):
    if item not in STOCK:
        raise ValueError(f"we do not sell {item}; we sell {', '.join(STOCK)}")
    return STOCK[item]


GET_PRICE = {"type": "function", "function": {
    "name": "get_price",
    "description": "Price of one item in our shop, in euros.",
    "parameters": {"type": "object",
                   "properties": {"item": {"type": "string", "enum": ["notebook", "pen", "bag"],
                                           "description": "The item to look up."}},
                   "required": ["item"]}}}

MULTIPLY = {"type": "function", "function": {
    "name": "multiply",
    "description": "Multiply two numbers. Use it for any multiplication.",
    "parameters": {"type": "object",
                   "properties": {"a": {"type": "number", "description": "The first number."},
                                  "b": {"type": "number", "description": "The second number."}},
                   "required": ["a", "b"]}}}

GET_STOCK = {"type": "function", "function": {
    "name": "get_stock",
    "description": "How many of one item our shop has in stock right now.",
    "parameters": {"type": "object",
                   "properties": {"item": {"type": "string", "enum": ["notebook", "pen", "bag"],
                                           "description": "The item to check."}},
                   "required": ["item"]}}}

TOOLS = {"get_price": (GET_PRICE, get_price), "multiply": (MULTIPLY, multiply)}

GET_PRICE_NO_LIST = copy.deepcopy(GET_PRICE)
del GET_PRICE_NO_LIST["function"]["parameters"]["properties"]["item"]["enum"]
TOOLS_NO_LIST = {"get_price": (GET_PRICE_NO_LIST, get_price), "multiply": (MULTIPLY, multiply)}

CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def parse_tool_calls(text):
    calls = []
    for raw in CALL_RE.findall(text):
        try:
            call = json.loads(raw)
        except json.JSONDecodeError as exc:
            calls.append({"unreadable": f"could not read the tool call: it is not valid JSON "
                                        f"({exc.msg} at character {exc.pos})"})
            continue
        calls.append(call if isinstance(call, dict) else {"unreadable": "a tool call must be a JSON object"})
    return calls


def check_args(schema, args):
    params = schema["function"]["parameters"]
    props = params["properties"]
    for name in params["required"]:
        if name not in args:
            return f"missing argument {name}"
    for name, value in args.items():
        if name not in props:
            return f"unknown argument {name}; allowed: {', '.join(props)}"
        spec = props[name]
        if spec["type"] == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            return f"{name} must be a number, not {json.dumps(value)}"
        if spec["type"] == "string" and not isinstance(value, str):
            return f"{name} must be a string"
        if "enum" in spec and value not in spec["enum"]:
            return f"{name} must be one of {', '.join(spec['enum'])}"
    return None


def run_tool_call_v1(call, tools=TOOLS):
    """Milestone 3: our code acts (no check yet)."""
    name = call.get("name")
    if name not in tools:
        return {"error": f"no tool named {name}; tools: {', '.join(tools)}"}
    schema, fn = tools[name]
    args = call.get("arguments", {})
    return {"result": fn(**args)}


def run_tool_call_v2(call, tools=TOOLS):
    """Milestone 4a: the check stops a bad request before the function runs."""
    name = call.get("name")
    if name not in tools:
        return {"error": f"no tool named {name}; tools: {', '.join(tools)}"}
    schema, fn = tools[name]
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        return {"error": "arguments must be a JSON object"}
    problem = check_args(schema, args)
    if problem:
        return {"error": problem}
    try:
        return {"result": fn(**args)}
    except Exception as exc:
        return {"error": f"{name} failed: {exc}"}


def run_tool_call(call, tools=TOOLS):
    """The finished version: unreadable requests, unknown tools, the check, and the tool's own no."""
    if not isinstance(call, dict):
        return {"error": "a tool call must be a JSON object"}
    if "unreadable" in call:
        return {"error": call["unreadable"]}
    name = call.get("name")
    if not isinstance(name, str) or name not in tools:
        return {"error": f"no tool named {name}; tools: {', '.join(tools)}"}
    schema, fn = tools[name]
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        return {"error": "arguments must be a JSON object"}
    problem = check_args(schema, args)
    if problem:
        return {"error": problem}
    try:
        return {"result": fn(**args)}
    except Exception as exc:
        return {"error": f"{name} failed: {exc}"}


def run_agent(model, question, tools=TOOLS, max_steps=6, show=True):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    schemas = [schema for schema, fn in tools.values()]
    for step in range(1, max_steps + 1):
        reply = model.generate(messages, schemas)
        if show:
            show_reply(reply, model, step)
        messages.append({"role": "assistant", "content": reply})
        calls = parse_tool_calls(reply)
        if not calls:
            return reply
        for call in calls:
            answer = run_tool_call(call, tools)
            if show:
                show_check(call, answer)
            messages.append({"role": "tool", "content": json.dumps(answer)})
    return None


def demo():
    """Where the lab starts: the shop's real reply to a pencil question (with the list, recorded)."""
    question = "How much is a pencil?"
    answer = run_agent(recorded_model(), question, tools=TOOLS, show=False)
    print(f'customer:  "{question}"')
    print(f'the shop:  "{answer}"')
    print(f"           ({recorded_model().label})")


def _with_stock():
    import __main__
    tools = dict(getattr(__main__, "TOOLS", TOOLS))
    tools["get_stock"] = (GET_STOCK, get_stock)
    return {"get_stock": get_stock, "GET_STOCK": GET_STOCK, "STOCK": STOCK, "TOOLS": tools}


class _Lazy(dict):
    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        return value() if callable(value) else value


FOR_MILESTONE = _Lazy({
    "1": {"run_tool_call": run_tool_call_v1},
    "2": {"check_args": check_args, "run_tool_call": run_tool_call_v2},
    "3": {"parse_tool_calls": parse_tool_calls},
    "4": _with_stock,
})
