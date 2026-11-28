"""Lesson 2 lab helpers (Agentic AI Engineering). Boilerplate only.

What lives here: loading the model, replaying our recorded runs, printing, and the checks.
What does NOT live here: anything the lab teaches. The request, the dispatch, the check,
the clear errors and the loop are all written in the notebook, where you can read them.

The model: Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0), pinned revision, greedy decoding.
Code licence: MIT (see LICENSE). Narration, video and visuals: all rights reserved.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import traceback

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
HERE = os.path.dirname(os.path.abspath(__file__))
RECORDINGS = os.path.join(HERE, "recordings", "qwen2.5-1.5b-instruct.json")

# ---------------------------------------------------------------- recorded or live

def conversation_key(messages, tools):
    """One fingerprint per exact conversation: every message and every tool schema the model saw."""
    blob = json.dumps({"messages": messages, "tools": tools}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


class NoRecording(Exception):
    pass


class RecordedModel:
    """Gives back what the real model wrote in our live run, for the exact same conversation.

    It never makes anything up: a conversation we did not record raises NoRecording.
    """
    kind = "recorded"

    def __init__(self, path=RECORDINGS):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.meta = data["meta"]
        self.replies = data["replies"]

    @property
    def label(self):
        return f"recorded, our live run on {self.meta['recorded_on']}"

    def generate(self, messages, tools, max_new_tokens=160):
        key = conversation_key(messages, tools)
        if key not in self.replies:
            raise NoRecording(
                "We never recorded this exact conversation, so there is no real answer to replay.\n"
                "That is expected when you change a question, a schema or an error text.\n"
                "Run it live instead: model = live_model(force=True)")
        return self.replies[key]["reply"]


class LiveModel:
    """The real model, running in this notebook, with greedy decoding (always the most likely next token).
    That is usually repeatable, but not always: tiny numeric differences (threads, GPU, precision) can
    change the wording, and now and then a request. In our own check, live CPU vs our CPU recording,
    5 of 6 replies were identical and the sixth changed only its wording."""
    kind = "live"

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(0)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        if os.environ.get("LAB_DTYPE"):           # the gate tests other precisions: LAB_DTYPE=float32
            dtype = getattr(torch, os.environ["LAB_DTYPE"])
        self.dtype = str(dtype).replace("torch.", "")
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=dtype)
        self.model.to(self.device).eval()
        self.load_secs = time.time() - t0
        self.label = f"live, {self.device}, {self.dtype}"

    def generate(self, messages, tools, max_new_tokens=160):
        import torch
        enc = self.tok.apply_chat_template(messages, tools=tools or None, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, enc["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip()


class RecordingModel(LiveModel):
    """Used only to make the recordings: runs live and saves every exact conversation."""
    kind = "recording"

    def __init__(self, path=RECORDINGS):
        super().__init__()
        self.path = path
        self.replies = {}
        self.label = "live (recording)"

    def generate(self, messages, tools, max_new_tokens=160):
        t0 = time.time()
        reply = super().generate(messages, tools, max_new_tokens)
        self.replies[conversation_key(messages, tools)] = {
            "reply": reply, "secs": round(time.time() - t0, 1),
            "question": next((m["content"] for m in messages if m["role"] == "user"), None),
            "step": sum(m["role"] == "assistant" for m in messages) + 1,
            "messages": json.loads(json.dumps(messages)), "tools": json.loads(json.dumps(tools))}
        return reply

    def save(self):
        import torch
        import transformers
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        meta = {"model": MODEL_ID, "revision": REVISION, "device": self.device,
                "dtype": "float16" if self.device == "cuda" else "float32", "decoding": "greedy",
                "torch": torch.__version__, "transformers": transformers.__version__,
                "recorded_on": time.strftime("%Y-%m-%d"), "conversations": len(self.replies)}
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "replies": self.replies}, f, ensure_ascii=False, indent=1, sort_keys=True)
        print(f"saved {len(self.replies)} recorded replies to {self.path}")


_SHARED = {}


def _recording():
    if "rec" not in _SHARED:
        _SHARED["rec"] = RecordingModel()
    return _SHARED["rec"]


def recorded_model():
    """The model used by the exercises: our real model's replies, replayed exactly."""
    if os.environ.get("LAB_RECORD"):
        return _recording()
    if "recorded" not in _SHARED:
        _SHARED["recorded"] = RecordedModel()
    return _SHARED["recorded"]


def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def live_model(force=False):
    """The real model. With a GPU it loads and answers in seconds. On a CPU each answer takes about
    20–30 s on Colab, so a live cell shows our recorded run instead, unless you pass force=True."""
    if os.environ.get("LAB_RECORD"):
        return _recording()
    if not (has_gpu() or force):
        print("No GPU here, so this LIVE cell shows what the model wrote in our live run (recorded).\n"
              "To run it live on the CPU: set RUN_LIVE_ON_CPU = True in the setup cell and run that cell again.\n"
              "(about 1 minute to download and load the model once, then about 20–30 s per answer on Colab)\n")
        return recorded_model()
    if "live" not in _SHARED:
        print(f"Loading {MODEL_ID} ...")
        _SHARED["live"] = LiveModel()
        print(f"Loaded in {_SHARED['live'].load_secs:.0f} s on {_SHARED['live'].device}.")
    return _SHARED["live"]


def save_recordings():
    if os.environ.get("LAB_RECORD") and "rec" in _SHARED:
        _SHARED["rec"].save()

# ---------------------------------------------------------------- printing


def show_prompt(messages, tools):
    """The exact text the model reads: our messages and schemas, put into the model's chat template."""
    from transformers import AutoTokenizer
    if "tok" not in _SHARED:
        _SHARED["tok"] = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    print(_SHARED["tok"].apply_chat_template(messages, tools=tools or None, add_generation_prompt=True,
                                             tokenize=False))


def show_reply(reply, model, step=None):
    head = f"step {step} · " if step else ""
    print(f"{head}the model wrote ({model.label}):")
    for line in reply.splitlines() or [""]:
        print(f"    | {line}")


def show_check(call, answer):
    shown = call if "unreadable" not in call else {"unreadable": "..."}
    print(f"    -> our code gets  {json.dumps(shown)}")
    print(f"    -> and sends back {json.dumps(answer)}")


def show_traceback(fn):
    """Runs fn and prints the real error, keeping only the frames from the notebook's own code,
    without stopping 'Run all'. (Frames from this helper file and from Python's libraries are hidden.)"""
    try:
        fn()
    except Exception as exc:
        frames = [f for f in traceback.extract_tb(exc.__traceback__)
                  if os.path.abspath(f.filename) != os.path.abspath(__file__)
                  and "site-packages" not in f.filename and "/lib/python" not in f.filename
                  and f.name != "<lambda>"]
        print("Traceback (our code only, most recent call last):")
        print("".join(traceback.format_list(frames)), end="")
        print(f"{type(exc).__module__}.{type(exc).__name__}: {exc}" if type(exc).__module__ != "builtins"
              else f"{type(exc).__name__}: {exc}")
        return
    print("(no error)")


def setup_check():
    import importlib
    print(f"python       {platform.python_version()}")
    for mod in ("torch", "transformers"):
        try:
            m = importlib.import_module(mod)
            print(f"{mod:<12} {m.__version__}")
        except Exception:
            print(f"{mod:<12} not installed")
    print(f"GPU          {'yes' if has_gpu() else 'no (fine: the exercises do not need one)'}")
    if os.environ.get("LAB_RECORD"):
        print("recordings   RECORDING NOW: every reply below comes from the live model and is saved")
    else:
        rec = RecordedModel()
        print(f"recordings   {rec.meta['conversations']} conversations from {rec.meta['model']}, "
              f"recorded {rec.meta['recorded_on']} ({rec.meta['device']}, {rec.meta['dtype']}, greedy)")
    print("ready.")

# ---------------------------------------------------------------- progress, hints, checks

PROGRESS = {}
HINTS = {
    "1": "The model's request is a dict like {'name': 'get_price', 'arguments': {'item': 'pen'}}.\n"
         "You already looked up the function in FUNCTIONS. Call it with the arguments spread out: fn(**args).",
    "2": "Part 1: spec is the schema of one argument, e.g. {'type': 'string', 'enum': ['notebook', 'pen', 'bag']}.\n"
          "If the spec has an 'enum', the value must be one of the items in it.\n"
          "Part 2: check_args returns None when all is well, or a sentence. If you got a sentence, return\n"
          "{'error': problem} right away, before the line that calls fn(**args).",
    "3": "json.loads raises json.JSONDecodeError when the text is not valid JSON.\n"
         "Wrap the json.loads line in try/except json.JSONDecodeError as exc; on error append the dict below and continue\n"
         "{'unreadable': f'could not read the tool call: it is not valid JSON ({exc.msg} at character {exc.pos})'}.",
    "4": "get_stock(item) returns STOCK[item]. Its schema looks like GET_PRICE's, with its own name and description.\n"
         "Then add it to TOOLS: TOOLS['get_stock'] = (GET_STOCK, get_stock).",
}


def hint(milestone):
    milestone = str(milestone)
    print(HINTS[milestone])
    if PROGRESS.get(milestone) != "skipped (resync)":
        PROGRESS[milestone] = "with a hint"


def _passed(milestone):
    PROGRESS.setdefault(milestone, "on your own")
    print(f"✓ exercise {milestone} works ({PROGRESS[milestone]}).")


class NotYet(Exception):
    """Raised by a check, so 'Run all' stops at the first exercise that isn't done yet."""

    def _render_traceback_(self):              # Jupyter/Colab: show one clear line, not a traceback into this file
        return [f"NotYet: {self}"]


def _fail(milestone, msg):
    print(f"✗ not yet: {msg}\n  Stuck? hint('{milestone}'), or globals().update(resync('{milestone}')) "
          f"to load a working version.")
    raise NotYet(f"exercise {milestone} isn't working yet (see the message above)")


def _try(milestone, fn, what):
    """Runs the learner's code; a crash becomes a clear message instead of a traceback from inside the check."""
    try:
        return fn()
    except Exception as exc:
        _fail(milestone, f"your code crashed on {what}: {type(exc).__name__}: {exc}")


def check_1(run_tool_call):
    got = _try("1", lambda: run_tool_call({"name": "get_price", "arguments": {"item": "notebook"}}),
               'get_price(item="notebook")')
    if got != {"result": 2.5}:
        return _fail("1", f'for get_price(item="notebook") your code sent back {got!r}, expected {{"result": 2.5}}')
    _passed("1")
    return True


def check_2(check_args, run_tool_call, schema):
    cases = [({"item": "pen"}, None), ({"item": "eraser"}, "item must be one of notebook, pen, bag"),
             ({}, "missing argument item"), ({"item": "pen", "colour": "red"}, "unknown argument colour; allowed: item")]
    for args, want in cases:
        got = _try("2", lambda: check_args(schema, args), f"check_args(GET_PRICE, {args})")
        if got != want:
            return _fail("2", f"check_args(GET_PRICE, {args}) returned {got!r}, expected {want!r}")
    calls = []
    spy = lambda **kw: calls.append(kw) or 99.0      # a stand-in tool that records whether it ran
    got = _try("2", lambda: run_tool_call({"name": "get_price", "arguments": {"item": "eraser"}},
                                           {"get_price": (schema, spy)}), 'run_tool_call for get_price(item="eraser")')
    if calls:
        return _fail("2", "the eraser request still reached the function: stop it before fn(**args) runs")
    if not (isinstance(got, dict) and got.get("error") == "item must be one of notebook, pen, bag"):
        return _fail("2", f'expected {{"error": "item must be one of notebook, pen, bag"}}, got {got!r}')
    print("  a stand-in get_price was never called for the eraser request: the check stopped it first")
    _passed("2")
    return True


def check_3(parse_tool_calls):
    broken = '<tool_call>\n{"name": "get_price", "arguments": {"item": "notebook"}\n</tool_call>'
    try:
        got = parse_tool_calls(broken)
    except Exception as exc:
        return _fail("3", f"parse_tool_calls still crashes on broken JSON ({type(exc).__name__})")
    if len(got) != 1 or "unreadable" not in got[0]:
        return _fail("3", f"expected one {{'unreadable': ...}} entry, got {got!r}")
    if not got[0]["unreadable"].startswith("could not read the tool call: it is not valid JSON ("):
        return _fail("3", "keep the error text exactly as given, so the model gets the same clear message")
    _passed("3")
    return True


def check_4(run_tool_call, tools, two_calls_reply, parse_tool_calls):
    if "get_stock" not in tools:
        return _fail("4", "TOOLS has no get_stock yet")
    schema = tools["get_stock"][0]
    if schema.get("function", {}).get("name") != "get_stock":
        return _fail("4", "the schema's function name must be get_stock")
    answers = _try("4", lambda: [run_tool_call(c, tools) for c in parse_tool_calls(two_calls_reply)],
                   "the model's two get_stock requests")
    if len(answers) < 2 or any("result" not in a for a in answers):
        return _fail("4", f"expected two results from the model's two requests, got {answers!r}")
    bad = _try("4", lambda: run_tool_call({"name": "get_stock", "arguments": {"item": "stapler"}}, tools),
               'get_stock(item="stapler")')
    if "error" not in bad:
        return _fail("4", f"get_stock(item='stapler') should be refused by a check, but sent back {bad!r}")
    print(f"  the check also tried get_stock(item='stapler'): refused with {bad['error']!r}")
    _passed("4")
    return True


def resync(milestone):
    """Loads a working version for this milestone, so you can carry on. It is recorded as skipped."""
    import solutions
    PROGRESS[str(milestone)] = "skipped (resync)"
    print(f"Loaded a working version for exercise {milestone}. Read it, then carry on.")
    return solutions.FOR_MILESTONE[str(milestone)]


def summary():
    print("Your lab:")
    for m in ("1", "2", "3", "4"):
        print(f"  exercise {m}  {PROGRESS.get(m, 'not done')}")
    print("Finishing is not the same as mastering. Anything with a hint or a resync: try it again tomorrow, from empty.")
