#!/usr/bin/env python3
"""closed_loop.py URL OUT.json N [N ...]: throughput with N clients in a closed loop: each one sends its next request as soon as the last one ends.

Requests are short prompts of four kinds (code, prose, reasoning, editing a file with or without a tool), at most 700 tokens each, temperature 1 and
top_p 1 (server defaults), min_p 0.05. Every prompt starts with a mark that changes with the run, the client and the request, so the prefix cache does
not help. The first request of each client gets a random limit between 20 and 700 tokens, so that from then on requests end, and new prompts are
read, all the time and not in waves. The window (default 90 s) opens after a warm-up (default 45 s, longer than one full request at 128 clients) and is
read from the server's own counters. Change them with WARM and WINDOW. Results are a list: the same N can be given more than once.
RUN=name fixes the marks and the first limits, so two servers get the same requests in the same order: how much of a window goes to reading prompts changes the
result. Use each name once per server, or its prefix cache will answer."""
import json, os, pathlib, random, statistics as st, sys, threading, time, urllib.request as R

URL, OUT, NS = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
WARM, WINDOW = float(os.environ.get("WARM", 45)), float(os.environ.get("WINDOW", 90))
HERE = pathlib.Path(__file__).parent
SOURCE = (HERE / "sample_file.py.txt").read_text()
TOOL = [{"type": "function", "function": {"name": "edita_arquivo", "description": "Troca um trecho de um arquivo", "parameters": {"type": "object",
        "properties": {"caminho": {"type": "string"}, "antigo": {"type": "string"}, "novo": {"type": "string"}}, "required": ["caminho", "antigo", "novo"]}}}]
PROMPTS = {
    "code": ["Escreva em Python um analisador de expressões aritméticas com parênteses, com testes.",
             "Write a Rust LRU cache with tests and explain the ownership choices.",
             "Crie uma página HTML com CSS e JS que desenhe um relógio analógico animado em SVG.",
             "Implement a bounded thread pool in C++17 with futures, and unit tests using only assert."],
    "prose": ["Escreva um ensaio em português, em prosa corrida e sem listas, sobre como a chegada das ferrovias mudou a vida nas cidades do interior do Brasil no começo do século XX.",
              "Conte uma história curta sobre um pescador de Olinda que encontra uma garrafa com um mapa.",
              "Write a reflective essay about how silence works in films, with concrete examples."],
    "reasoning": ["Quantos números de 1 a 1000 não são divisíveis por 2, 3, 5 nem 7? Mostre o raciocínio.",
                  "Three switches control three bulbs in another room; you may enter once. Then generalise to 9 bulbs with two visits, proving the bound.",
                  "Um trem sai às 8h a 60 km/h e outro às 9h30 a 90 km/h no mesmo sentido. Quando se encontram? E se o segundo parar 10 min a cada hora?"],
    "edit": [f"Arquivo estresse.py:\n```python\n{SOURCE}\n```\nAcrescente um contador de tokens gerados ao resultado e mostre o arquivo inteiro atualizado.",
             f"Arquivo estresse.py:\n```python\n{SOURCE}\n```\nUse a ferramenta edita_arquivo para trocar o número de clientes de 16 para um argumento de linha de comando."],
}
TASKS = [(kind, text) for kind, texts in PROMPTS.items() for text in texts]
COUNTERS = ("generation_tokens_total", "prompt_tokens_total", "request_success_total", "num_requests_running", "num_preemptions_total", "kv_cache_usage_perc")


def metrics():
    d = {}
    for line in R.urlopen(URL + "/metrics", timeout=10).read().decode().splitlines():
        for k in COUNTERS:
            if line.startswith("vllm:" + k + "{"): d[k] = d.get(k, 0) + float(line.rsplit(" ", 1)[1])
    return d


def client(run, i, stop, log, errors):
    j, first = 0, random.Random(f"{run}.{i}").randint(20, 700)
    while not stop.is_set():
        kind, text = TASKS[(i * 5 + j) % len(TASKS)]; j += 1
        body = {"model": "mistral5-nano", "messages": [{"role": "user", "content": f"[{run}.{i}.{j}] {text}"}], "max_tokens": first if j == 1 else 700, "stream": True, "seed": 1000 * i + j,
                "min_p": 0.05, "reasoning_effort": "high" if kind == "reasoning" else "low"}
        if "ferramenta" in text: body["tools"] = TOOL
        t0, stamps = time.time(), []
        try:
            with R.urlopen(R.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120) as r:
                for line in r:
                    if line.startswith(b"data: {"): stamps.append(time.time())
                    if stop.is_set(): break
        except Exception as e: errors.append(repr(e)[:120]); time.sleep(0.5)
        log.append((t0, stamps))


out = []
for turn, n in enumerate(NS):
    run = f"{os.environ['RUN']}{turn}" if "RUN" in os.environ else f"{time.time_ns() // 1_000_000:x}"
    stop, log, errors = threading.Event(), [], []
    threads = [threading.Thread(target=client, args=(run, i, stop, log, errors), daemon=True) for i in range(n)]
    [t.start() for t in threads]; time.sleep(WARM)
    a, ta, seen = metrics(), time.time(), []
    while time.time() < ta + WINDOW: time.sleep(1); seen.append(metrics())
    b, tb = metrics(), time.time(); stop.set(); [t.join(30) for t in threads]
    total = (b["generation_tokens_total"] - a["generation_tokens_total"]) / (tb - ta); running = st.mean(m["num_requests_running"] for m in seen)
    first = [s[0] - t0 for t0, s in log if s and ta <= t0 <= tb]; gaps = [1000 * (y - x) for _, s in log for x, y in zip(s, s[1:]) if ta <= x and y <= tb and y - x > 0.001]
    out.append({"clients": n, "warmup_s": WARM, "window_s": round(tb - ta, 1), "total_tok_s": round(total), "prompt_tok_s": round((b["prompt_tokens_total"] - a["prompt_tokens_total"]) / (tb - ta)),
              "requests_finished": round(b["request_success_total"] - a["request_success_total"]), "running": round(running, 1), "per_request_tok_s": round(total / running, 1), "interval_ms": round(st.median(gaps), 2),
              "first_token_ms_median": round(1000 * st.median(first)) if first else None, "first_token_ms_worst": round(1000 * max(first)) if first else None,
              "preemptions": b["num_preemptions_total"] - a["num_preemptions_total"], "kv_cache_peak": round(max(m["kv_cache_usage_perc"] for m in seen), 4), "errors": len(errors)})
    print(json.dumps(out[-1]), errors[:2] or "", flush=True)
json.dump(out, open(OUT, "w"), indent=1)
