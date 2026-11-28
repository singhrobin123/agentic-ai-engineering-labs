"""CI for the lab's exercise checks: each one passes the right answer and catches the typical wrong ones.

  python test_checks.py      (needs the recordings; no model, no GPU, no network)
"""
import copy
import json

import helpers
import solutions as S
from helpers import NotYet, check_1, check_2, check_3, check_4

FAILS = []


def expect(name, fn, should_pass):
    try:
        fn()
        ok = should_pass
    except NotYet:
        ok = not should_pass
    print(f"{'ok ' if ok else 'BAD'}  {name}")
    if not ok:
        FAILS.append(name)


def run_v1_forgot_to_call(call, tools=S.TOOLS):
    schema, fn = tools[call["name"]]
    return {"result": fn}                              # returns the function, never calls it


def run_v1_no_spread(call, tools=S.TOOLS):
    schema, fn = tools[call["name"]]
    return {"result": fn(call["arguments"])}           # passes the dict, not the arguments


def run_v1_starter(call, tools=S.TOOLS):
    return {"result": ...}


def _check_with(enum_rule):
    """check_args as in the notebook, with the one TODO line replaced by enum_rule(spec, value)."""
    def check(schema, args):
        params = schema["function"]["parameters"]
        props = params["properties"]
        for name in params["required"]:
            if name not in args:
                return f"missing argument {name}"
        for name, value in args.items():
            if name not in props:
                return f"unknown argument {name}; allowed: {', '.join(props)}"
            spec = props[name]
            if enum_rule(spec, value):
                return f"{name} must be one of {', '.join(spec['enum'])}"
        return None
    return check


check_inverted = _check_with(lambda spec, value: "enum" in spec and value in spec["enum"])   # turned around
check_no_enum = _check_with(lambda spec, value: False)                                       # forgot the list


def parse_crashes(text):
    return [json.loads(raw) for raw in S.CALL_RE.findall(text)]


def parse_drops(text):
    out = []
    for raw in S.CALL_RE.findall(text):
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            pass                                       # silently drops the broken request
    return out


def parse_vague(text):
    out = []
    for raw in S.CALL_RE.findall(text):
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            out.append({"unreadable": "invalid input"})  # a vague message
    return out


expect("1 · the solution passes", lambda: check_1(S.run_tool_call_v1), True)
expect("1 · the starter's ... is caught", lambda: check_1(run_v1_starter), False)
expect("1 · forgetting to call fn is caught", lambda: check_1(run_v1_forgot_to_call), False)
expect("1 · fn(args) without ** is caught", lambda: check_1(run_v1_no_spread), False)

def run_no_gate(call, tools=S.TOOLS):
    """The starter's part 2 left empty: the check runs, but its answer is ignored."""
    schema, fn = tools[call["name"]]
    args = call.get("arguments", {})
    S.check_args(schema, args)
    try:
        return {"result": fn(**args)}
    except Exception as exc:
        return {"error": f"{call['name']} failed: {exc}"}


expect("2 · the solution passes", lambda: check_2(S.check_args, S.run_tool_call_v2, S.GET_PRICE), True)
expect("2 · an inverted condition is caught", lambda: check_2(check_inverted, S.run_tool_call_v2, S.GET_PRICE), False)
expect("2 · a missing list check is caught", lambda: check_2(check_no_enum, S.run_tool_call_v2, S.GET_PRICE), False)
expect("2 · a check that doesn't stop the function is caught", lambda: check_2(S.check_args, run_no_gate, S.GET_PRICE), False)

expect("3 · the solution passes", lambda: check_3(S.parse_tool_calls), True)
expect("3 · the starter's crash is caught", lambda: check_3(parse_crashes), False)
expect("3 · dropping the broken request is caught", lambda: check_3(parse_drops), False)
expect("3 · a vague message is caught", lambda: check_3(parse_vague), False)

stock_messages = [{"role": "system", "content": S.SYSTEM},
                  {"role": "user", "content": "Do you have pens and bags in stock?"}]
two = helpers.RecordedModel().generate(stock_messages, [S.GET_PRICE, S.MULTIPLY, S.GET_STOCK])
calls = S.parse_tool_calls(two)
print(f"     (the recorded stock reply has {len(calls)} requests: {[c.get('arguments') for c in calls]})")
if len(calls) < 2:
    FAILS.append("4 · the recorded stock reply must hold two requests")

good = dict(S.TOOLS, get_stock=(S.GET_STOCK, S.get_stock))
expect("4 · the solution passes", lambda: check_4(S.run_tool_call, good, two, S.parse_tool_calls), True)
expect("4 · get_stock missing from TOOLS is caught", lambda: check_4(S.run_tool_call, dict(S.TOOLS), two, S.parse_tool_calls), False)
no_list = copy.deepcopy(S.GET_STOCK)
del no_list["function"]["parameters"]["properties"]["item"]["enum"]
loose = dict(S.TOOLS, get_stock=(no_list, lambda item: S.STOCK.get(item, 0)))   # no check anywhere
expect("4 · a get_stock with no check is caught", lambda: check_4(S.run_tool_call, loose, two, S.parse_tool_calls), False)

for raw in ["null", "[]", "2", '{"name": []}', '{"name": {}}', '"get_price"']:
    reply = f"<tool_call>\n{raw}\n</tool_call>"
    try:
        answers = [S.run_tool_call(c) for c in S.parse_tool_calls(reply)]
        ok = len(answers) == 1 and "error" in answers[0]
    except Exception as exc:
        ok, answers = False, f"crashed: {type(exc).__name__}: {exc}"
    print(f"{'ok ' if ok else 'BAD'}  malformed request {raw:<14} -> {answers}")
    if not ok:
        FAILS.append(f"malformed {raw}")

print(f"\n{'OK' if not FAILS else 'FAILED'}: {len(FAILS)} problem(s)")
raise SystemExit(1 if FAILS else 0)
