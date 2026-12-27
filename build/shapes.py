"""Points of the page: one cloud of N points, arranged once per project, mostly from the data of the project.
Writes ../shapes.bin (N records per shape: x, y, z as int16 / 8192, colour, size) and ../shapes.json (labels).
Usage: python shapes.py path/to/repositories"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE, REPOS, N = Path(__file__).resolve().parent, Path(sys.argv[1]).resolve(), 9000
GREY, EMBER, ICE, WHITE, HIDDEN = range(5)
rng = np.random.default_rng(0)
shapes, labels = [], {}


class Cloud:
    def __init__(self):
        self.p, self.c, self.s = [], [], []

    def add(self, xyz, colour, size):
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        self.p.append(xyz); self.c.append(np.full(len(xyz), colour)); self.s.append(np.full(len(xyz), size))

    def line(self, a, b, colour, size, n):
        self.add(np.linspace(a, b, n), colour, size)

    def done(self, name, *lab):
        p, c, s = np.vstack(self.p), np.concatenate(self.c), np.concatenate(self.s)
        assert len(p) <= N, (name, len(p))
        k = N - len(p)                                    # points without a role wait, invisible, on a visible one
        i = rng.integers(len(p), size=k)
        p, c, s = np.vstack([p, p[i]]), np.r_[c, np.full(k, HIDDEN)], np.r_[s, np.zeros(k)]
        o = rng.permutation(N)
        shapes.append((name, p[o], c[o], s[o])); labels[name] = [dict(at=list(np.round(a, 3)), en=e, fr=f) for a, e, f in lab]
        print(name, N - k, "points, radius", np.round(np.abs(p).max(0), 2))


# 0. noise
g = Cloud()
g.add(rng.normal(0, [1.05, 0.8, 1.0], (7600, 3)), GREY, 9); g.add(rng.normal(0, [1.05, 0.8, 1.0], (800, 3)), ICE, 12); g.add(rng.normal(0, [1.05, 0.8, 1.0], (600, 3)), EMBER, 12)
g.p = [np.clip(p, -3.5, 3.5) for p in g.p]
g.done("noise")

# 1. EpiChron: real age and predicted age of the people never seen in training
g = Cloud()
at = lambda v: (np.asarray(v, float) - 55) / 45 * 1.45
for data, colour, z in (("GSE87571", ICE, 0.16), ("GSE40279", EMBER, -0.16)):
    rows = [r for r in csv.DictReader(open(REPOS / "akhdjoudi/epichron/app/public/data/predictions.csv")) if r["dataset"] == data and r["split"] != "train"]
    x, y = np.array([[float(r["age"]), float(r["predicted_age"])] for r in rows]).T
    print(data, len(x), "MAE", np.abs(x - y).mean().round(2))
    g.add(np.c_[at(x), at(y), z + rng.normal(0, 0.05, len(x))], colour, 24)
for v in (10, 40, 70, 100):
    g.line([at(v), at(10), 0], [at(v), at(100), 0], GREY, 5, 90); g.line([at(10), at(v), 0], [at(100), at(v), 0], GREY, 5, 90)
g.line([at(10), at(10), 0], [at(100), at(100), 0], WHITE, 7, 220)
g.done("epichron", *[([at(v), at(10) - 0.14, 0], str(v), str(v)) for v in (10, 40, 70, 100)], ([at(55), at(10) - 0.34, 0], "real age", "âge réel"), *[([at(10) - 0.14, at(v), 0], str(v), str(v)) for v in (40, 70, 100)], ([at(10) + 0.1, at(100) + 0.16, 0], "predicted age", "âge prédit"))

# 2. averaged SGD: level lines, 300 runs after 5,000 observations
d = json.loads(subprocess.run(["node", HERE / "sgd.mjs", REPOS / "averaged-sgd"], capture_output=True, text=True, check=True).stdout)
f = lambda a: np.c_[np.array(a)[:, 0], np.array(a)[:, 2] * 7.2 / 0.68 - 1.0, -np.array(a)[:, 1]] * 0.68
g = Cloud()
g.add(f(d["dust"]), GREY, 6); g.add(f(d["rings"]), GREY, 8); g.add(f(d["path"]), EMBER, 7); g.add(f(d["pathAvg"]), ICE, 9); g.add(f(d["last"]), EMBER, 18); g.add(f(d["avg"]), ICE, 20)
g.done("sgd", (f([[-1.41, 1.41, 0.0996]])[0] + [0, 0.12, 0], "start", "départ"), ([0, -1.2, 0], "minimum", "minimum"))

# 3. reservoir: 160 neurons placed on three arms, strongest random connections
g, k = Cloud(), 160
i = np.arange(k); q = np.sqrt((i + 0.5) / k); r = 0.16 + 1.75 * q; a = i % 3 * 2.0944 + r * 1.75 + np.sin(i * 127.1) * 0.5 * (0.75 - 0.3 * q)
P = np.c_[r * np.cos(a), np.sin(i * 311.7) * 0.3 * (1.05 - q), r * np.sin(a)]
W = np.abs(rng.normal(size=(k, k))); np.fill_diagonal(W, 0)
for n, e in enumerate(np.argsort(-W, axis=None)[:200]):
    A, B = P[e // k], P[e % k]; t = np.linspace(0, 1, 42)[:, None]; M = (A + B) * 0.3 + [0, 0.21 * np.linalg.norm(A - B) * (1 if A[0] > B[0] else -1), 0]
    g.add((1 - t) ** 2 * A + 2 * t * (1 - t) * M + t**2 * B, EMBER if n % 4 == 0 else GREY, 5)
g.add(P, EMBER, 46)
g.done("reservoir")

# 4. chess: the position of the demo, Black to move, and the knight move preferred for Tal and for Petrosian
g, cell = Cloud(), 0.44
sq = lambda c, r: np.array([(c - 3.5) * cell, -0.55, (3.5 - r) * cell])                       # column 0-7, rank 0-7
for c in range(8):
    for r in range(8):
        n = 7 if (c + r) % 2 == 0 else 14; xy = rng.uniform(-0.47, 0.47, (n, 2)) * cell; g.add(sq(c, r) + np.c_[xy[:, 0], np.zeros(n), xy[:, 1]], GREY, 6)
for v in range(9):
    e = (v - 4) * cell; g.line([e, -0.55, -4 * cell], [e, -0.55, 4 * cell], GREY, 5, 60); g.line([-4 * cell, -0.55, e], [4 * cell, -0.55, e], GREY, 5, 60)
LATHE = {"p": [(0, .30), (.08, .30), (.14, .17), (.42, .11), (.5, .19), (.56, .12), (.68, .19), (.8, .15), (.88, 0)], "r": [(0, .34), (.1, .34), (.18, .22), (.7, .18), (.78, .27), (1.0, .27), (1.0, .16), (.94, 0)],
         "b": [(0, .33), (.1, .33), (.18, .19), (.68, .11), (.76, .21), (.84, .13), (1.0, .2), (1.18, .13), (1.3, 0)], "q": [(0, .36), (.1, .36), (.2, .22), (.85, .13), (.95, .24), (1.05, .15), (1.4, .28), (1.4, .1), (1.5, 0)], "k": [(0, .37), (.1, .37), (.2, .23), (.95, .15), (1.05, .26), (1.15, .17), (1.5, .24), (1.58, .06), (1.8, .05), (1.8, 0)]}
HORSE = np.array([(-.24, .12), (.24, .12), (.2, .45), (.06, .62), (.3, .62), (.38, .74), (.2, .98), (.06, 1.2), (-.02, 1.05), (-.2, .92), (-.27, .6), (-.17, .35), (-.24, .12)])


def piece(kind, n):
    if kind == "n":
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(HORSE, axis=0), axis=1))]; t = rng.uniform(0, L[-1], n)
        a = np.c_[np.interp(t, L, HORSE[:, 0]), np.interp(t, L, HORSE[:, 1]), rng.choice([-.09, .09], n) + rng.normal(0, .02, n)]
        a[: n // 4] = np.c_[(b := rng.uniform(0, 6.283, n // 4)) * 0 + .33 * np.cos(b), rng.uniform(0, .1, n // 4), .33 * np.sin(b)]
        return a
    prof = np.array(LATHE[kind]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    t = np.linspace(0, L[-1], 26 if kind == "p" else 34)[:-1]; rad = np.interp(t, L, prof[:, 1]); m = np.maximum(3, np.round(n * rad / rad.sum())).astype(int)   # rings, denser where they are wider
    return np.vstack([np.c_[q * np.cos(a := 6.283 * np.arange(k) / k + j * .4), 0 * a + np.interp(u, L, prof[:, 0]), q * np.sin(a)] for j, (u, q, k) in enumerate(zip(t, rad, m))])


for r, row in enumerate("r1bqr1k1/1p3pbp/2pp1np1/p1n5/2PNP3/2N1BPPP/PP4B1/R2QR1K1".split("/")):
    c = 0
    for ch in row:
        if ch.isdigit():
            c += int(ch); continue
        white = ch.isupper(); p = piece(ch.lower(), 150 if ch.lower() == "p" else 280) * cell
        if not white: p[:, 0] *= -1
        moving = (c, 7 - r) == (5, 5); g.add(sq(c, 7 - r) + p, WHITE if white or moving else GREY, 10 if moving else 8); c += 1
A = sq(5, 5) + [0, 0.5, 0]
for (c, r), colour in (((7, 4), EMBER), ((3, 6), ICE)):
    B = sq(c, r) + [0, 0.05, 0]; t = np.linspace(0, 1, 90)[:, None]; g.add((1 - t) ** 2 * A + 2 * t * (1 - t) * ((A + B) / 2 + [0, 0.75, 0]) + t**2 * B, colour, 13)
    b = np.linspace(0, 6.283, 60); g.add(sq(c, r) + np.c_[np.cos(b), 0 * b + 0.02, np.sin(b)] * 0.42 * cell, colour, 13)
g.done("chess", (sq(7, 4) + [0.1, -0.02, 0.3], "Tal", "Tal"), (sq(3, 6) + [-0.28, 0.42, 0], "Petrosian", "Petrosian"))

# 5. extremes: survival function of 500 GPD(0.5, 1) excesses of which 5% are replaced as in check_contamination.py
sys.path.insert(0, str(REPOS / "robust-gpd-estimation/checks"))
from scipy.stats import genpareto  # noqa: E402
from gpd import fit_median, fit_mle  # noqa: E402

x = genpareto.rvs(0.5, size=500, random_state=np.random.default_rng(1004)); x[:25] = 20 * x.max()
m, e = fit_median(x), fit_mle(x); print("true (0.5, 1), median", np.round(m, 2), "maximum likelihood", np.round(e, 2))
s = np.sort(x); surv = 1 - (np.arange(500) + 0.5) / 500; lo, hi = np.log10(0.02), np.log10(s[-1] * 1.3)
X = lambda v: (np.log10(v) - lo) / (hi - lo) * 3.3 - 1.65
Y = lambda v: 1.1 + np.log10(v) / 3 * 2.3
g = Cloud()
ok = s > 0.02; bad = s == s[-1]
g.add(np.c_[X(s), Y(surv), 0 * s][ok & ~bad], WHITE, 17); g.add(np.c_[X(s), Y(surv), 0 * s][bad], WHITE, 26)
v = np.logspace(lo, hi, 700)
for (xi, sg), colour in ((m, ICE), (e, EMBER)):
    y = genpareto.sf(v, xi, scale=sg); k = y > 1e-3; g.add(np.c_[X(v), Y(np.maximum(y, 1e-3)), 0 * v][k], colour, 10)
for p in (1, .1, .01, .001):
    g.line([-1.65, Y(p), 0], [1.65, Y(p), 0], GREY, 5, 150)
g.add(np.c_[rng.uniform(-1.65, 1.65, 900), rng.uniform(-1.2, 1.1, 900), rng.normal(0, .5, 900)], GREY, 4)
j = np.searchsorted(-genpareto.sf(v, *[m[0]], scale=m[1]), -3e-3)
g.done("extremes", ([X(v[j]) - 0.34, Y(3e-3) - 0.02, 0], "median", "médiane"), ([0.72, 0.42, 0], "maximum likelihood", "max. de vraisemblance"), ([X(s[-1]) - 0.02, Y(0.05) + 0.14, 0], "wrong data", "données fausses"), ([0, -1.38, 0], "size of the event, log scale", "taille de l’événement, échelle log"))

# 6. skin lesions: the 2,298 photos of PAD-UFES-20, by the score of the photo and the score of the answers
rng = np.random.default_rng(6)
rows = list(csv.DictReader(open(REPOS / "skin-lesion-study/experiences/scores_pad.csv")))
g, at = Cloud(), lambda v: float(v) * 2.9 - 1.45
for group, colour, size in (("non malin", ICE, 17), ("autre cancer", EMBER, 17), ("melanome", WHITE, 34)):
    q = np.array([[at(r["photo"]), at(r["reponses"])] for r in rows if r["groupe"] == group]); print(group, len(q))
    g.add(np.c_[q, rng.normal(0, 0.12, len(q)) ], colour, size)
for v in (0, .25, .5, .75, 1):
    g.line([at(v), at(0), 0], [at(v), at(1), 0], GREY, 5, 90); g.line([at(0), at(v), 0], [at(1), at(v), 0], GREY, 5, 90)
g.done("skin", ([0, at(0) - 0.16, 0], "photo score: more suspicious →", "score de la photo : plus suspect →"), ([at(0) + 0.42, at(1) + 0.14, 0], "score of the answers ↑", "score des réponses ↑"))

rec = np.dtype([("p", "<i2", 3), ("c", "u1"), ("s", "u1")])
with open(HERE.parent / "shapes.bin", "wb") as out:
    for _, p, c, s in shapes:
        a = np.zeros(N, rec); a["p"] = np.round(np.clip(p, -3.99, 3.99) * 8192); a["c"] = c; a["s"] = s; out.write(a.tobytes())
(HERE.parent / "shapes.json").write_text(json.dumps({"points": N, "names": [n for n, *_ in shapes], "labels": labels}, ensure_ascii=False) + "\n")
