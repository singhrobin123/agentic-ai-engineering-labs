"""The reproducibility gate: does the live model here write what our recorded run wrote?

For every recorded conversation, the live model gets the exact same messages and schemas, and we compare:
  same text       the reply is identical, character for character
  same requests   the text differs, but the tool requests (names + arguments) are identical
  both answers    neither reply has requests; the final answer is worded differently
  different       the requests differ, or one reply has requests and the other doesn't

  python compare_live.py              # all recorded conversations (about 45)
  python compare_live.py --limit 10
Prints a table and a JSON summary on the last line.
"""
import json
import re
import sys
import time

import helpers

CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def requests_in(text):
    out = []
    for raw in CALL_RE.findall(text):
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            out.append({"unreadable": raw})
    return out


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    rec = helpers.RecordedModel()
    t0 = time.time()
    live = helpers.LiveModel()
    print(f"live model: {live.label}, loaded in {live.load_secs:.0f} s; recordings: {rec.meta['device']} "
          f"{rec.meta['dtype']}, {rec.meta['recorded_on']}\n")
    counts = {"same text": 0, "same requests": 0, "both answers": 0, "different": 0}
    secs = []
    items = sorted(rec.replies.items(), key=lambda kv: (kv[1]["question"] or "", kv[1]["step"]))[:limit]
    for key, r in items:
        s0 = time.time()
        got = live.generate(r["messages"], r["tools"])
        secs.append(time.time() - s0)
        if got == r["reply"]:
            verdict = "same text"
        elif requests_in(got) == requests_in(r["reply"]) and requests_in(got):
            verdict = "same requests"
        elif not requests_in(got) and not requests_in(r["reply"]):
            verdict = "both answers"
        else:
            verdict = "different"
        counts[verdict] += 1
        print(f"{verdict:<14} step {r['step']}  {r['question'][:40]:<40} {secs[-1]:5.1f} s")
        if verdict in ("different", "both answers"):
            print(f"    recorded: {r['reply'][:150]!r}\n    live:     {got[:150]!r}")
    n = sum(counts.values())
    print(f"\n{n} conversations: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    print(f"median seconds per reply: {sorted(secs)[len(secs) // 2]:.1f}; total {time.time() - t0:.0f} s")
    print(json.dumps({"device": live.device, "n": n, **counts, "median_s": round(sorted(secs)[len(secs) // 2], 1),
                      "load_s": round(live.load_secs, 1)}))


if __name__ == "__main__":
    main()
