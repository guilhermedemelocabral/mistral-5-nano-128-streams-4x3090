#!/usr/bin/env python3
"""long_prompts.py URL OUT.json [clients=64] [words_per_prompt=5000] [answer_tokens=400] [warmup_s=20] [window_s=45]: throughput while long prompts keep coming.

First, one prompt of ~17,000 tokens on an idle server, three times (prefill speed). Then the clients, in a closed loop: every prompt is new (nothing in the
prefix cache) and every answer has exactly answer_tokens, except the first of each client, whose random length keeps the prompts from arriving in waves.
Tokens per second come from the server's own counters over the window.
RUN=name fixes the prompts, so two servers get the same ones; use each name once per server, or its prefix cache will answer."""
import json, os, random, statistics as st, sys, threading, time, urllib.request as R
URL, OUT = sys.argv[1], sys.argv[2]; A = [int(v) for v in sys.argv[3:]]; N, P, S, W, J = A + [64, 5000, 400, 20, 45][len(A):]
WORDS = "river bridge field market boat school beach wind night book stone house window train corn letter paper bell road garden".split()
RUN = os.environ.get("RUN") or str(time.time_ns())
COUNTERS = ("generation_tokens_total", "prompt_tokens_total", "request_success_total", "num_requests_running", "num_requests_waiting", "num_preemptions_total")


def text(g, words): return f"[{g.random()}] " + " ".join(g.choice(WORDS) for _ in range(words))


def post(path, body): return R.urlopen(R.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600)


def metrics():
    d = dict.fromkeys(COUNTERS, 0.0)
    for l in R.urlopen(URL + "/metrics", timeout=20).read().decode().splitlines():
        for k in COUNTERS:
            if l.startswith("vllm:" + k + "{"): d[k] += float(l.rsplit(" ", 1)[1])
    return d


def client(i, stop, seen, errors):
    first, g = True, random.Random(f"{RUN}.{i}")
    while not stop.is_set():
        c = {"model": "mistral5-nano", "messages": [{"role": "user", "content": text(g, P) + "\nWrite a long story using some of these words."}], "stream": True,
             "max_tokens": g.randint(20, S) if first else S, "ignore_eos": True, "min_p": .05, "reasoning_effort": "low"}
        first, t0, m = False, time.time(), []
        try:
            with post("/v1/chat/completions", c) as r:
                for l in r:
                    if l.startswith(b"data: {"): m.append(time.time())
                    if stop.is_set(): break
        except Exception as e: errors.append(repr(e)[:100]); time.sleep(.5)
        seen.append((t0, m))


g, alone = random.Random(RUN), []
for _ in range(3):
    t = time.time(); n = json.load(post("/v1/completions", {"model": "mistral5-nano", "prompt": text(g, 17000), "max_tokens": 1}))["usage"]["prompt_tokens"]; d = time.time() - t
    alone.append({"prompt_tokens": n, "seconds": round(d, 2), "tok_s": round(n / d)}); print(alone[-1], flush=True)
stop, seen, errors = threading.Event(), [], []; ts = [threading.Thread(target=client, args=(i, stop, seen, errors), daemon=True) for i in range(N)]; [t.start() for t in ts]
time.sleep(W); a, ta, v = metrics(), time.time(), []
while time.time() < ta + J: time.sleep(1); v.append(metrics())
b, tb = metrics(), time.time(); stop.set(); [t.join(20) for t in ts]
rate = lambda k: (b[k] - a[k]) / (tb - ta); first = [m[0] - t for t, m in seen if m and ta <= m[0] <= tb]
r = {"one_prompt_alone": alone, "clients": N, "words_per_prompt": P, "answer_tokens": S, "window_s": round(tb - ta, 1), "prompt_tok_s": round(rate("prompt_tokens_total")),
     "answer_tok_s": round(rate("generation_tokens_total")), "running": round(st.mean(x["num_requests_running"] for x in v), 1), "waiting": round(st.mean(x["num_requests_waiting"] for x in v), 1),
     "first_token_s_median": round(st.median(first), 1) if first else None, "preemptions": b["num_preemptions_total"] - a["num_preemptions_total"], "errors": len(errors)}
print(json.dumps(r), errors[:2] or ""); json.dump(r, open(OUT, "w"), indent=1)
