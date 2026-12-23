#!/usr/bin/env python3
"""record.py URL OUT.json [terminals=128] [seconds=75]: N terminals at the same time, each with a different prompt; when an answer ends, its terminal
takes the next one. Keeps every piece of text with its arrival time and the server's token count for that request, the server's own counters and the
four cards, sampled during the run."""
import http.client, json, os, subprocess, sys, threading, time, urllib.parse as P, urllib.request as R
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import prompts
U, OUT = sys.argv[1], sys.argv[2]; N = int((sys.argv[3:] or ["128"])[0]); S = float((sys.argv[4:] or ["75"])[0]); H = P.urlparse(U)
queue = prompts(426); lock = threading.Lock(); events, errors = [], []; stop = threading.Event(); ready = threading.Barrier(N + 1)


def metrics():
    t = R.urlopen(U + "/metrics", timeout=10).read().decode().splitlines(); s = lambda k: sum(float(l.split()[-1]) for l in t if l.startswith(k + "{"))
    return s("vllm:generation_tokens_total"), s("vllm:num_requests_running")


def terminal(i):
    ready.wait()
    while not stop.is_set():
        with lock: q = queue.pop(0) if queue else None
        if q is None: errors.append((i, "no prompts left")); return
        c = {"model": "mistral5-nano", "messages": [{"role": "user", "content": q}], "max_tokens": 1100, "min_p": .05, "reasoning_effort": "low", "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
        events.append((time.perf_counter(), i, "p", q, 0))
        try:
            h = http.client.HTTPConnection(H.hostname, H.port, timeout=60); h.request("POST", "/v1/chat/completions", json.dumps(c), {"Content-Type": "application/json"}); r = h.getresponse()
            if r.status != 200: raise RuntimeError(f"HTTP {r.status} {r.read()[:200]}")
            for l in r:
                if not l.startswith(b"data: {"): continue
                d = json.loads(l[6:]); t = time.perf_counter(); n = (d.get("usage") or {}).get("completion_tokens", 0); e = d["choices"][0] if d["choices"] else {}; x = e.get("delta") or {}
                a = x.get("reasoning") or x.get("reasoning_content"); b = x.get("content")
                if a: events.append((t, i, "r", a, n))
                if b or (n and not a): events.append((t, i, "c", b or "", n))
                if e.get("finish_reason"): events.append((t, i, "f", e["finish_reason"], n))
                if stop.is_set(): break
            h.close()
        except Exception as x: errors.append((i, repr(x)[:300])); time.sleep(.5)


def gpus():
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,clocks.sm,power.draw.instant,temperature.gpu,utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, text=True)
    for l in p.stdout:
        samples.append((time.perf_counter(), *[float(v) for v in l.split(",")]))
        if stop.is_set(): break
    p.kill()


samples, counts = [], []; ts = [threading.Thread(target=terminal, args=(i,), daemon=True) for i in range(N)]; [t.start() for t in ts]; threading.Thread(target=gpus, daemon=True).start(); time.sleep(1.2)
counts.append((time.perf_counter(), *metrics())); ready.wait(); t0 = time.perf_counter()
while time.perf_counter() - t0 < S: time.sleep(1 - (time.perf_counter() - t0) % 1); counts.append((time.perf_counter(), *metrics()))
stop.set(); [t.join(8) for t in ts]
z = lambda v: [(round(e[0] - t0, 4), *e[1:]) for e in sorted(v, key=lambda e: e[0])]
json.dump({"terminals": N, "seconds": S, "events": z(events), "counter": z(counts), "gpus": z(samples), "errors": errors}, open(OUT, "w"), ensure_ascii=False)
m = {}; tot = 0
for t, i, k, x, n in z(events):
    if k == "p": m[i] = 0
    elif n > m.get(i, 0) and t <= S: tot += n - m[i]; m[i] = n
c = [v for v in z(counts) if 5 <= v[0]]
print(f"{len(events)} pieces, {sum(e[2] == 'p' for e in events)} requests, {sum(e[2] == 'f' for e in events)} finished, {len(errors)} errors {errors[:2]}; tokens at the client {tot}, at the server {z(counts)[-1][1] - z(counts)[0][1]:.0f}; {(c[-1][1] - c[0][1]) / (c[-1][0] - c[0][0]):.0f} tok/s after second 5; running {min(v[2] for v in c):.0f} to {max(v[2] for v in c):.0f}")
