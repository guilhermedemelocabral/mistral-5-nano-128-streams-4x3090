#!/usr/bin/env python3
"""render.py RECORDING.json OUT.mp4 [--frames T1,T2,...] [--proc 8]: draws the recording in 4K at 30 frames/s in real time (1 s of video = 1 s of server).
Every character shows up in the first frame after its piece of text arrived. Texts, token counts, running requests and card readings all come from the file.
With --frames it only saves those instants as PNG. Needs ffmpeg, Pillow, fontTools and the DejaVu Sans Mono fonts."""
import argparse, bisect, json, math, os, re, subprocess, sys
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

A = argparse.ArgumentParser(); A.add_argument("recording"); A.add_argument("out"); A.add_argument("--frames"); A.add_argument("--proc", type=int, default=8); A.add_argument("--dur", type=float, default=62); A = A.parse_args()
W, H, FPS, HUD = 3840, 2160, 30, 120; NC, NL = 16, 8; CW, CH = W // NC, (H - HUD) // NL; ADV, LH, TIT = 7, 14, 19; COLS, LIN = (CW - 14) // ADV, (CH - TIT - 9) // LH
MONO, NEG = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
TEM = set(TTFont(MONO).getBestCmap()); BACK, BOX, BAR, EDGE = (9, 12, 18), (15, 19, 28), (27, 33, 46), (40, 48, 66)
COLORS = {"p": (255, 176, 84), "r": (134, 148, 174), "c": (222, 230, 240), "f": (92, 200, 140)}; GREEN, ORANGE, GREY, WHITE = (92, 220, 150), (255, 176, 84), (140, 152, 174), (240, 244, 250)
G = json.load(open(A.recording)); N = G["terminals"]; assert N == NC * NL
_f = {}


def font(tam, neg=False): return _f.setdefault((round(tam, 2), neg), ImageFont.truetype(NEG if neg else MONO, tam, layout_engine=ImageFont.Layout.BASIC))


class Terminal:
    """A terminal's whole text, already wrapped; lines(t) gives what is on its screen at time t."""

    def __init__(s): s.txt, s.cor, s.t, s.n, s.tn, s.tot, s.ini = [], [], [], [], [], 0, [0]

    def add(s, t, cor, texto):
        for c in texto.replace("\t", "    "):
            if c == "\n" or ord(c) in TEM: s.txt.append(c); s.cor.append(cor); s.t.append(t)

    def wrap(s):
        """Wraps the complete text, never at the end of a piece: a word that does not fit starts on the next line."""
        s.ini, col, a = [0], 0, 0; T = "".join(s.txt)
        for m in re.finditer(r"\n|[^\S\n]+|[^\s]+", T):
            p, i = m.group(), m.start()
            if p == "\n": s.ini.append(m.end()); col = 0; continue
            if p.isspace():
                col += len(p)
                if col >= COLS: s.ini.append(m.end()); col = 0
                continue
            if col and col + len(p) > COLS: s.ini.append(i); col = 0
            while col + len(p) > COLS: i += COLS - col; p = p[COLS - col:]; s.ini.append(i); col = 0
            col += len(p)

    def lines(s, t):
        k = bisect.bisect_right(s.t, t); u = bisect.bisect_left(s.ini, k) if k else 0; a = max(0, u - LIN); r = []
        for j in range(a, u):
            i, f = s.ini[j], min(k, s.ini[j + 1] if j + 1 < len(s.ini) else k); seg, x = [], 0
            while i < f:
                q = i
                while q < f and s.cor[q] == s.cor[i]: q += 1
                w = "".join(s.txt[i:q]).replace("\n", "")[:COLS - x]; w and seg.append((x, s.cor[i], w)); x += len(w); i = q
            r.append(seg)
        return r

    def tokens(s, t): k = bisect.bisect_right(s.tn, t); return s.n[k - 1] if k else 0


TS = [Terminal() for _ in range(N)]; ARRIVED, TOTAL = [], []; ult = [0] * N
for t, i, k, x, n in G["events"]:
    T = TS[i]
    if k == "p": T.txt and T.add(t, "p", "\n" if T.txt[-1] == "\n" else "\n\n"); T.add(t, "p", "$ ask \"" + x + "\"\n"); ult[i] = 0; continue
    if n > ult[i]: T.tot += n - ult[i]; T.tn.append(t); T.n.append(T.tot); ARRIVED.append(t); TOTAL.append((TOTAL[-1] if TOTAL else 0) + n - ult[i]); ult[i] = n
    if k == "f": T.add(t, "f", f"\n[{'done' if x == 'stop' else x}: {n} tokens]\n")
    elif x:
        if k == "c" and T.cor and T.cor[-1] == "r": T.add(t, "r", "\n")
        T.add(t, k, x)
for T in TS: T.wrap()
tot = lambda t: TOTAL[k - 1] if (k := bisect.bisect_right(ARRIVED, t)) else 0
CT = [c[0] for c in G["counter"]]; PL = [[p for p in G["gpus"] if p[1] == g] for g in range(4)]


def smooth(x): x = min(1, max(0, x)); return x * x * x * (x * (6 * x - 15) + 10)


def camera(t):
    """(scale, x, y) of the view over the grid: close to one terminal, out to all 128, a closer pass, and out again."""
    LV, AV = W, H - HUD; STOPS = [(0, 8., 5.5, 3.5), (4.5, 8., 5.5, 3.5), (9.5, 1., 8, 4), (30, 1., 8, 4), (33.5, 4., 3, 2), (43, 4., 13, 6), (46.5, 1., 8, 4), (999, 1., 8, 4)]
    for a, b in zip(STOPS, STOPS[1:]):
        if t <= b[0]:
            u = smooth((t - a[0]) / (b[0] - a[0])); e = math.exp(math.log(a[1]) * (1 - u) + math.log(b[1]) * u)
            # the centre moves along with the size of the view, so that the zoom does not slide
            v = u if a[1] == b[1] else (1 / e - 1 / a[1]) / (1 / b[1] - 1 / a[1]); cx, cy = [(a[j] * (1 - v) + b[j] * v) for j in (2, 3)]; break
    lv, av = LV / e, AV / e; return e, min(max(0, cx * CW - lv / 2), W - lv), min(max(0, cy * CH - av / 2), AV - av)


def grid(t):
    e, vx, vy = camera(t); z = next(z for z in (1, 2, 4, 8) if z >= e - 1e-6); lv, av = W / e, (H - HUD) / e
    im = Image.new("RGB", (round(lv * z), round(av * z)), BACK); d = ImageDraw.Draw(im); f, fb = font(ADV / .60205 * z), font(10.5 * z, True); m = 2 * z
    for i in range(N):
        x, y = (i % NC * CW - vx) * z, (i // NC * CH - vy) * z
        if x + CW * z < 0 or y + CH * z < 0 or x > im.width or y > im.height: continue
        T = TS[i]; k = bisect.bisect_right(T.tn, t); alive = k and t - T.tn[k - 1] < .25
        d.rounded_rectangle((x + m, y + m, x + CW * z - m, y + CH * z - m), 4 * z, BOX, EDGE, z); d.rounded_rectangle((x + m, y + m, x + CW * z - m, y + TIT * z), 4 * z, BAR)
        r = 3 * z; d.ellipse((x + 8 * z, y + 10.5 * z - r, x + 8 * z + 2 * r, y + 10.5 * z + r), GREEN if alive else ORANGE)
        d.text((x + 18 * z, y + 10.5 * z), f"terminal {i + 1:03d}", GREY, fb, "lm"); d.text((x + (CW - 8) * z, y + 10.5 * z), f"{T.tokens(t)} tok", WHITE, fb, "rm"); L = T.lines(t)
        for j, seg in enumerate(L):
            for c, cor, w in seg: d.text((x + (7 + c * ADV) * z, y + (TIT + 4 + j * LH) * z), w, COLORS[cor], f)
        if L and k: c = sum(len(w) for _, _, w in L[-1]); c < COLS and d.rectangle((x + (7 + c * ADV) * z, y + (TIT + 5 + (len(L) - 1) * LH) * z, x + (6 + (c + 1) * ADV) * z, y + (TIT + 3 + len(L) * LH) * z), GREEN)
    return im if im.size == (W, H - HUD) else im.resize((W, H - HUD), Image.LANCZOS)


def frame(t):
    im = Image.new("RGB", (W, H), (4, 6, 10)); im.paste(grid(t), (0, HUD)); d = ImageDraw.Draw(im); j = max(0, t - 2); v = (tot(t) - tot(j)) / (t - j) if t > .5 else 0; c = G["counter"][max(0, bisect.bisect_right(CT, t) - 1)]
    d.text((30, 38), "Mistral 5 Nano 95B-A7B, up to 1M context per request", WHITE, font(30, True), "lm"); d.text((30, 84), "3x RTX 3090 + 1x RTX 3090 Ti, 24 GB each, vLLM. Real time, 1x.", GREY, font(26), "lm")
    for x, a, b, cor in ((1330, f"{c[2]:.0f}", "requests running (server)", GREEN), (1880, f"{v:,.0f}", "tokens/s, last 2 s", ORANGE), (2370, f"{tot(t):,}", "tokens so far", WHITE), (2760, f"{t:4.1f} s", "elapsed", WHITE)):
        d.text((x, 44), a, cor, font(60, True), "mm"); d.text((x, 98), b, GREY, font(22), "mm")
    for g, P in enumerate(PL):
        p = P[max(0, bisect.bisect_right([q[0] for q in P], t) - 1)]; d.text((W - 30, 20 + g * 27), f"GPU{g} {'3090 Ti' if g == 3 else '3090   '} {p[2]:4.0f} MHz {p[3]:3.0f} W {p[4]:2.0f} C {p[6] / 1024:4.1f} GiB", GREY, font(22), "rm")
    if t > A.dur - 6:
        a = smooth((t - A.dur + 6) / .8); im = Image.blend(im, Image.new("RGB", im.size, (4, 6, 10)), .80 * a)
        if a > .5:
            d = ImageDraw.Draw(im); s = G["counter"]; q = [x for x in s if 5 <= x[0] <= A.dur]; vz = (q[-1][1] - q[0][1]) / (q[-1][0] - q[0][0])
            for y, tx, tam, cor in ((760, f"{N} requests at the same time", 150, WHITE), (960, f"{vz:,.0f} tokens/s", 200, ORANGE), (1150, f"average from second 5 to {A.dur:.0f}, server counter", 52, GREY), (1330, "four 24 GB cards, 8.5M-token KV pool, up to 1M context per request", 64, WHITE), (1480, "patches and recipe: github.com/guilhermedemelocabral/mistral-5-nano-128-streams-4x3090", 56, GREEN)): d.text((W // 2, y), tx, cor, font(tam, tam > 60), "mm")
    return im


def part(a):
    k, ini, fim = a; s = f"{A.out}.{k:03d}.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-g", "60", "-threads", "2", s], stdin=subprocess.PIPE)
    for q in range(ini, fim): p.stdin.write(frame(q / FPS).tobytes())
    p.stdin.close(); assert p.wait() == 0; return s


if __name__ == "__main__":
    if A.frames:
        for t in A.frames.split(","): frame(float(t)).save(f"{A.out}-{t}.png")
        sys.exit()
    T = round(A.dur * FPS); P = 60; L = [(k, a, min(T, a + P)) for k, a in enumerate(range(0, T, P))]; os.nice(10)
    with Pool(A.proc) as p: S = p.map(part, L, 1)
    open(A.out + ".txt", "w").write("".join(f"file '{os.path.abspath(s)}'\n" for s in S)); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", A.out + ".txt", "-c", "copy", "-movflags", "+faststart", A.out], check=True); [os.unlink(s) for s in [*S, A.out + ".txt"]]
