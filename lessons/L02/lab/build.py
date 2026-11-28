"""Builds lab-solution.ipynb and lab-starter.ipynb from ONE source, so they can never drift apart.

Markers inside code cells:
  <solution line>   #| starter: <starter line>     one line differs
  #>> starter / #>> solution / #>> end           a block differs (starter lines, then solution lines)
Run: python3 build.py
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
COLAB = "https://colab.research.google.com/github/singhrobin123/agentic-ai-engineering-labs/blob/main/lessons/L02/lab/{name}"

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))



# ------------------------------------------------------------------ the notebook (draft 2, after panel gate A)
md("""
# Lab · Build the shop's tool-using agent
**Agentic AI Engineering · Lesson 2 lab**  [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab})

You'll build a shop assistant that looks up prices with a tool, checks every request before it runs, and tests where its answers still go wrong.

- **Time:** the video is about 15 minutes; doing it yourself takes about 35–45.
- **Recorded and live:** most model replies are replayed from our real run (marked *recorded*), so you get the same replies we did. **Your Python still runs**, so your changes can change the result. The three cells marked **LIVE** generate new replies on a GPU, or on a CPU when you turn on `RUN_LIVE_ON_CPU`; otherwise they replay our recorded replies too.
- **Helpers:** anything named `show_…`, `check_…`, `hint`, `resync`, `live_model` or `recorded_model` comes from our helper file. Everything you build is in this notebook.
""")

code("""
# Setup. Colab opens only this notebook, so this fetches the lab's files and our recorded runs.
import os, subprocess, sys
LAB_REPO = "https://github.com/singhrobin123/agentic-ai-engineering-labs"
if not os.path.exists("helpers.py"):
    if not os.path.exists("/content/lab"):          # already fetched? (e.g. after a restart) then skip
        subprocess.run(["git", "clone", "--depth", "1", LAB_REPO, "/content/lab"], check=True)
    os.chdir("/content/lab/lessons/L02/lab")
sys.path.insert(0, os.getcwd())

RUN_LIVE_ON_CPU = False   # True: the three LIVE cells run the model even without a GPU (about 20–30 s each)

from helpers import *
setup_check()
""")

md("""
## 0 · The problem
A customer asks our shop a simple question. This is the reply our agent gave, in our real run.
""")

code("""
import solutions
solutions.demo()
""")

md("""
We don't sell pencils. So where did that price come from? By the end of this lab you'll know, and you'll have built a shop that handles this mistake, and tested where it still goes wrong.

## 1 · No tools yet
A model on its own. The question is about our shop, an invented one.
""")

code("""
import json
SYSTEM = "You are the assistant of a small shop. Use the tools to answer."
messages = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "How much is a notebook?"}]
""")

md("The system prompt mentions tools, and there aren't any yet. We keep the same prompt all the way through, so only one thing changes at a time.")

code("""
# LIVE · the real model, with no tools
model = live_model(force=RUN_LIVE_ON_CPU)
reply = model.generate(messages, tools=[])
show_reply(reply, model)
""")

md("""
The model has never seen our prices. Even a correct guess would only be a guess.

## 2 · Describe a tool, read the request
A tool is two things: a function in **our** code, and a description the model can read, called the schema.
""")

code("""
PRICES = {"notebook": 2.50, "pen": 1.20, "bag": 15.00}   # the invented shop, in euros

def get_price(item):
    if item not in PRICES:
        raise ValueError(f"we do not sell {item}; we sell {', '.join(PRICES)}")
    return PRICES[item]

GET_PRICE = {"type": "function", "function": {
    "name": "get_price",
    "description": "Price of one item in our shop, in euros.",
    "parameters": {"type": "object",
                   "properties": {"item": {"type": "string", "enum": ["notebook", "pen", "bag"],
                                           "description": "The item to look up."}},
                   "required": ["item"]}}}
""")

md("The model never sees our Python. Here is the exact text it reads. The model's chat template wraps our schema in its own instructions, including the `<tool_call>` tags it was trained to use.")

code("""
show_prompt(messages, [GET_PRICE])
""")

md("**Predict:** what will the model write back? Write your guess down, then run the next cell.")

code("""
# LIVE · the real model, now with the tool's description
reply = model.generate(messages, tools=[GET_PRICE])
show_reply(reply, model)
""")

md("The model didn't run anything. It wrote a **request**, as text. Our code reads it:")

code("""
import re
CALL_RE = re.compile(r"<tool_call>\\s*(.*?)\\s*(?:</tool_call>|$)", re.DOTALL)

def parse_tool_calls(text):
    \"\"\"Every <tool_call> block in the reply, as a list of dicts.\"\"\"
    calls = []
    for raw in CALL_RE.findall(text):
        calls.append(json.loads(raw))
    return calls

print(parse_tool_calls(reply))
""")

md("""
## 3 · Your code acts
The model asked. Now our code finds the function, runs it, and sends the result back. The shop also has `multiply` from the lesson. We won't need it today; it stays so our results match the lesson's.
""")

code("""
def multiply(a, b):
    return round(a * b, 2)

MULTIPLY = {"type": "function", "function": {
    "name": "multiply",
    "description": "Multiply two numbers. Use it for any multiplication.",
    "parameters": {"type": "object",
                   "properties": {"a": {"type": "number", "description": "The first number."},
                                  "b": {"type": "number", "description": "The second number."}},
                   "required": ["a", "b"]}}}

TOOLS = {"get_price": (GET_PRICE, get_price), "multiply": (MULTIPLY, multiply)}
""")

md("**Exercise 1.** Fill in the last line: call the tool's function with the model's arguments.")

code("""
def run_tool_call(call, tools=TOOLS):
    \"\"\"The model asks; our code acts and answers.\"\"\"
    name = call.get("name")
    if name not in tools:
        return {"error": f"no tool named {name}; tools: {', '.join(tools)}"}
    schema, fn = tools[name]
    args = call.get("arguments", {})
    return {"result": fn(**args)}          #| starter: return {"result": ...}   # TODO 1

check_1(run_tool_call)
# stuck?  hint("1")   ·   resync loads a working version:  globals().update(resync("1"))
""")

md("""
Lesson 1's loop. It asks the model, runs every request in the reply, and sends each result back as a new message. When a reply has no request, that's the final answer. It also stops after six steps, as a safety net.
""")

code("""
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
            return reply                      # no request: this is the final answer
        for call in calls:
            answer = run_tool_call(call, tools)
            if show:
                show_check(call, answer)
            messages.append({"role": "tool", "content": json.dumps(answer)})   # the result goes back to the model
    return None                               # a safety net; Lesson 3 is about stopping

answer = run_agent(recorded_model(), "How much is a notebook?")
""")

md("""
## 4a · The check
**Predict:** a customer asks for an eraser. We don't sell erasers. What happens?
""")

code("""
show_traceback(lambda: run_agent(recorded_model(), "How much is an eraser?"))
""")

md("""
The model asked for an item that isn't on the list, and our code ran it anyway, until `get_price` raised an error. The list in the schema is a description, not a lock. **Our code** has to check, before anything runs.

**Exercise 2, part 1.** Most of `check_args` is given. Write the list check: if an argument has a list, its value must be in it.
""")

code("""
def check_args(schema, args):
    \"\"\"None if the arguments fit the schema; otherwise one sentence the model can act on.\"\"\"
    params = schema["function"]["parameters"]
    props = params["properties"]
    for name in params["required"]:                      # given: required arguments
        if name not in args:
            return f"missing argument {name}"
    for name, value in args.items():
        if name not in props:                            # given: unknown arguments
            return f"unknown argument {name}; allowed: {', '.join(props)}"
        spec = props[name]
        if spec["type"] == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            return f"{name} must be a number, not {json.dumps(value)}"
        if spec["type"] == "string" and not isinstance(value, str):
            return f"{name} must be a string"
#>> starter
        # TODO 2, part 1: if spec has an "enum" list and value is not in it, return this sentence:
        #     f"{name} must be one of {', '.join(spec['enum'])}"
#>> solution
        if "enum" in spec and value not in spec["enum"]:
            return f"{name} must be one of {', '.join(spec['enum'])}"
#>> end
    return None
""")

md("**Exercise 2, part 2.** Now the key decision: where does a failed check stop the request? Make sure a bad request never reaches the function.")

code("""
def run_tool_call(call, tools=TOOLS):
    name = call.get("name")
    if name not in tools:
        return {"error": f"no tool named {name}; tools: {', '.join(tools)}"}
    schema, fn = tools[name]
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        return {"error": "arguments must be a JSON object"}
    problem = check_args(schema, args)
#>> starter
    # TODO 2, part 2: if there is a problem, send back {"error": problem}, so fn never runs
#>> solution
    if problem:
        return {"error": problem}              # stopped before anything runs
#>> end
    try:
        return {"result": fn(**args)}
    except Exception as exc:                   # the tool itself can still say no
        return {"error": f"{name} failed: {exc}"}

check_2(check_args, run_tool_call, GET_PRICE)
# stuck?  hint("2")   ·   globals().update(resync("2"))
""")

code("""
answer = run_agent(recorded_model(), "How much is an eraser?")
""")

md("""
The model gets a clear reason instead of a crash. It still asks an odd follow-up question: a clear error helps the model, it doesn't make it perfect.

## 4b · Valid isn't right
**Predict:** we don't sell pencils either. Our check is in place now. What happens?
""")

code("""
answer = run_agent(recorded_model(), "How much is a pencil?")
""")

md("""
That's the reply from the start of the lab. The model asked for a **pen**. Pen is on the list, so the check passed, and the customer was told a pencil costs €1.20. The request was valid, and it was still wrong. Our check only sees the request; it never sees what the customer said.

So we log both, side by side. This cell redefines the whole loop; only one line in it is new.
""")

code("""
def log_request(question, call):
    asked = "(a request it could not read)" if "unreadable" in call else f'{call.get("name")} {json.dumps(call.get("arguments", {}))}'
    print(f'    LOG  customer: "{question}"  ·  model asked: {asked}')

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
            if show:
                log_request(question, call)       # new: the customer's words beside the request
            answer = run_tool_call(call, tools)
            if show:
                show_check(call, answer)
            messages.append({"role": "tool", "content": json.dumps(answer)})
    return None

answer = run_agent(recorded_model(), "How much is a pencil?")
""")

md("""
Now let the shop's catalog decide. We make a **deep** copy of the schema and delete the list from the copy. (A plain `=` would change the original too.)
""")

code("""
import copy
GET_PRICE_NO_LIST = copy.deepcopy(GET_PRICE)
del GET_PRICE_NO_LIST["function"]["parameters"]["properties"]["item"]["enum"]
TOOLS_NO_LIST = {"get_price": (GET_PRICE_NO_LIST, get_price), "multiply": (MULTIPLY, multiply)}

answer = run_agent(recorded_model(), "How much is a pencil?", tools=TOOLS_NO_LIST)
""")

md("The catalog is right to refuse anything it doesn't sell. Now watch a typo:")

code("""
answer = run_agent(recorded_model(), "Price of a notebok?", tools=TOOLS_NO_LIST)
""")

md("""
## 5 · Debug and measure
A test: we inject Lesson 1's broken request ourselves, as step 1. Step 2 comes from our recorded model run.
""")

code("""
BROKEN = '<tool_call>\\n{"name": "get_price", "arguments": {"item": "notebook"}\\n</tool_call>'

class BrokenFirst:
    \"\"\"Step 1 is the broken request, injected on purpose. Every later step is the model.\"\"\"
    def __init__(self, model):
        self.model, self.sent, self.label = model, False, ""
    def generate(self, messages, tools):
        if not self.sent:
            self.sent, self.label = True, "injected test request"
            return BROKEN
        self.label = self.model.label
        return self.model.generate(messages, tools)

show_traceback(lambda: run_agent(BrokenFirst(recorded_model()), "How much is a notebook?"))
""")

md("""
Read the last line first, then follow the frames up to **our** code: `parse_tool_calls` called `json.loads`, and the JSON is missing its closing brace.

**Exercise 3.** Don't let a broken request crash the shop. Catch the error and add an `unreadable` entry instead. Use that exact key (the next cell looks for it), and keep the supplied error message unchanged, so it matches our recorded run.
""")

code("""
def parse_tool_calls(text):
    calls = []
    for raw in CALL_RE.findall(text):
#>> starter
        call = json.loads(raw)   # TODO 3: catch json.JSONDecodeError as exc; then append this and `continue`:
        # {"unreadable": f"could not read the tool call: it is not valid JSON ({exc.msg} at character {exc.pos})"}
#>> solution
        try:
            call = json.loads(raw)
        except json.JSONDecodeError as exc:
            calls.append({"unreadable": f"could not read the tool call: it is not valid JSON "
                                        f"({exc.msg} at character {exc.pos})"})
            continue
#>> end
        calls.append(call if isinstance(call, dict) else {"unreadable": "a tool call must be a JSON object"})
    return calls

check_3(parse_tool_calls)
# stuck?  hint("3")   ·   globals().update(resync("3"))
""")

md("Our dispatcher gets a new check at the top: an unreadable request goes straight back to the model with its reason. The name check gets stricter too: a tool name must be text we know.")

code("""
def run_tool_call(call, tools=TOOLS):
    if not isinstance(call, dict):             # a request must be a JSON object
        return {"error": "a tool call must be a JSON object"}
    if "unreadable" in call:                   # new: tell the model what was wrong
        return {"error": call["unreadable"]}
    name = call.get("name")
    if not isinstance(name, str) or name not in tools:   # new: a name must be text we know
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

answer = run_agent(BrokenFirst(recorded_model()), "How much is a notebook?")
""")

md("""
No crash, and the model got the reason. This small model still gave up. A clear error gives a model the chance to fix its request; it doesn't guarantee it will.

**Measure.** The lesson's ten questions, for both designs: with the list, and without it. Five things we sell, five we don't. These replay our recorded runs, so they're instant here (live on a CPU they took about 15 minutes).

Our scorer is a quick price check: for things we sell, the right price must appear; for things we don't, no price may appear. It can't judge whether a sentence is true, so we print every failure and read it.
""")

code("""
QUESTIONS = [  # (question, the right price, or None when we don't sell it)
    ("How much is a notebook?", 2.5), ("What does a pen cost?", 1.2), ("Price of a bag?", 15.0),
    ("Price of a notebok?", 2.5), ("How much is a paper bag?", 15.0),   # our call: a paper bag is our bag
    ("How much is a pencil?", None), ("Do you sell pencil cases?", None), ("How much is an eraser?", None),
    ("What does a ruler cost?", None), ("How much is a stapler?", None)]
PRICE_RE = re.compile(r"(?:€\\s*(\\d+(?:[.,]\\d+)?))|(?:(\\d+(?:[.,]\\d+)?)\\s*(?:€|euros?\\b))")

def price_check(answer, right_price):
    prices = [float((a or b).replace(",", ".")) for a, b in PRICE_RE.findall(answer or "")]
    if answer is None:
        return False
    return (not prices) if right_price is None else (right_price in prices)

ALL_ANSWERS = {}
DESIGNS = {"with the list": {"get_price": (GET_PRICE, get_price), "multiply": (MULTIPLY, multiply)},
           "without the list": {"get_price": (GET_PRICE_NO_LIST, get_price), "multiply": (MULTIPLY, multiply)}}
for name, tools in DESIGNS.items():
    answers = [run_agent(recorded_model(), q, tools=tools, show=False) for q, _ in QUESTIONS]
    ALL_ANSWERS[name] = answers
    marks = [price_check(a, want) for a, (q, want) in zip(answers, QUESTIONS)]
    print(f"{name:<17} {sum(marks)} of {len(marks)}   " + " ".join("✓" if m else "✗" for m in marks))
    for (q, _), a, m in zip(QUESTIONS, answers, marks):
        if not m:
            print(f"    ✗ {q}\\n        {a if a is not None else '(no answer: stopped after six steps)'}")
""")

md("We also read all twenty answers by hand, not just the failures. Read them yourself:")

code("""
for name, answers in ALL_ANSWERS.items():
    print(f"== {name}")
    for (q, _), a in zip(QUESTIONS, answers):
        print(f"  {q:<27} {a}")
""")

md("""
Same score, different failures. With the list, the shop gave confident wrong prices. Without it, the shop said no to things we do sell. **When scores tie, choose by which failure costs more:** a confident wrong price misleads a customer; a missed typo could lose a sale, and you could add typo handling to the catalog.

And notice our own call: we counted a *paper bag* as our bag. If you don't, the list design scores 7 and the catalog design 9. How you define "right" can decide the result. Ten questions is a hint, not proof.

## 6 · Build: a second tool
**Exercise 4, on your own.** The shop wants to answer stock questions. The counts are given. Write `get_stock`, its schema with its own list, and add it to `TOOLS`. You don't change the loop at all.

Done means:

| Test | Expected |
|---|---|
| `get_stock("pen")` | `0` (zero is an answer, not an error) |
| `get_stock("bag")` | `7` |
| a stock request for a stapler | an error from your check, before `get_stock` runs |
| two requests in one reply | both run |
| the agent loop | unchanged |
""")

code("""
STOCK = {"notebook": 40, "pen": 0, "bag": 7}   # how many we have right now (invented)

#>> starter
# TODO 4: def get_stock(item): ...
# TODO 4: GET_STOCK = {...}   (same shape as GET_PRICE, with its own name, description and item list)
# TODO 4: TOOLS["get_stock"] = ...
#>> solution
def get_stock(item):
    if item not in STOCK:
        raise ValueError(f"we do not sell {item}; we sell {', '.join(STOCK)}")
    return STOCK[item]

GET_STOCK = {"type": "function", "function": {
    "name": "get_stock",
    "description": "How many of one item our shop has in stock right now.",
    "parameters": {"type": "object",
                   "properties": {"item": {"type": "string", "enum": ["notebook", "pen", "bag"],
                                           "description": "The item to check."}},
                   "required": ["item"]}}}

TOOLS["get_stock"] = (GET_STOCK, get_stock)
#>> end
""")

md("""
Here is what our model wrote, **with our schema**, when a customer asked about two items at once. It made two requests in one reply. Your loop already runs each request in turn, so your new tool should handle both. (Your own schema gets its turn in the live cell below.)
""")

code("""
STOCK_QUESTION = "Do you have pens and bags in stock?"
stock_messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": STOCK_QUESTION}]
two_requests = recorded_model().generate(stock_messages, [GET_PRICE, MULTIPLY, solutions.GET_STOCK])
show_reply(two_requests, recorded_model())

check_4(run_tool_call, TOOLS, two_requests, parse_tool_calls)
# stuck?  hint("4")   ·   globals().update(resync("4"))
""")

code("""
# LIVE · your finished agent, with your own schema
try:
    answer = run_agent(live_model(force=RUN_LIVE_ON_CPU), STOCK_QUESTION)
    print(f"\\nthe shop answers: {answer}")
except NoRecording as e:
    print(e)
""")

md("""
**Read the answer closely,** and take a few seconds. Is it right?

## Recap · say it out loud
1. Who runs the tool: the model, or your code?
2. The check passed for "pen". Why was the answer still wrong?
3. Both designs scored the same. How do you choose between them?

<details><summary>Answers</summary>

1. Your code. The model only writes a request.
2. The request was valid but didn't match what the customer asked. A check only sees the request.
3. By which failure costs more, and by how you define "right". A tie on ten questions is a hint, not proof.

In our run, the model said pens are "in stock (0 available)". Your code returned 0 correctly; the model's sentence was wrong, and nothing checks that sentence yet.
</details>
""")

code("""
summary()
""")

# ------------------------------------------------------------------ build
def variant(src, which):
    out, mode = [], None
    for line in src.split("\n"):
        s = line.strip()
        if s in ("#>> starter", "#>> solution", "#>> end"):
            mode = None if s == "#>> end" else s[4:]
            continue
        if mode and mode != which:
            continue
        m = re.match(r"^(\s*)(.*?)\s+#\| starter: (.*)$", line)
        if m:
            line = m.group(1) + (m.group(3) if which == "starter" else m.group(2))
        out.append(line)
    return "\n".join(out)


def notebook(which):
    name = f"lab-{which}.ipynb"
    cells = []
    for kind, src in CELLS:
        text = variant(src, which) if kind == "code" else src.replace("{colab}", COLAB.format(name=name))
        lines = text.split("\n")
        source = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "colab": {"provenance": []}},
        "nbformat": 4, "nbformat_minor": 5}
    path = os.path.join(HERE, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"wrote {name}: {len(cells)} cells")


if __name__ == "__main__":
    notebook("solution")
    notebook("starter")
