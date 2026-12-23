#!/usr/bin/env python3
"""text_check.py URL N [N...]: is the text right with N requests generating at the same time?

Each request counts 40 integers from a different number. Run it after any change to the exchange between the cards: comparing next-token probabilities a few
requests at a time missed a fault here that only corrupted text when many ran together. Exits with 1 if anything is wrong."""
import json, re, sys, threading, time, urllib.request as R
URL = sys.argv[1]; bad = 0


def ask(i, out):
    a = 100 + 37 * i
    q = f"Write the 40 consecutive integers starting at {a}, separated by spaces, and nothing else."
    c = {"model": "mistral5-nano", "messages": [{"role": "user", "content": q}], "max_tokens": 700, "min_p": .05, "reasoning_effort": "low"}
    try: t = json.load(R.urlopen(R.Request(URL + "/v1/chat/completions", json.dumps(c).encode(), {"Content-Type": "application/json"}), timeout=120))["choices"][0]["message"].get("content") or ""
    except Exception as e: t = "ERROR " + repr(e)[:80]
    out[i] = ([int(x) for x in re.findall(r"\d+", t)][:40] == list(range(a, a + 40)), t[:80])


for n in map(int, sys.argv[2:]):
    out = [None] * n; t0 = time.time(); ts = [threading.Thread(target=ask, args=(i, out)) for i in range(n)]
    [t.start() for t in ts]; [t.join() for t in ts]
    wrong = [t for ok, t in out if not ok]; bad += len(wrong)
    print(f"{n} at once: {n - len(wrong)} right, {len(wrong)} wrong in {time.time() - t0:.0f} s {wrong[:2] or ''}", flush=True)
sys.exit(bad > 0)
