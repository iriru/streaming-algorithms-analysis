import gc
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sketches import BloomFilterPy, CountMinSketchPy, HyperLogLogPy

RATINGS, OUT = sys.argv[1], sys.argv[2]
REPS_MAIN, REPS_PARAM, N_PARAM = 5, 3, 200_000
BF_B, BF_K, CMS_W, CMS_D, HLL_P = 8, 6, 1024, 5, 12


def stream_lines(path):
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            u, m, _, _ = line.split("::")
            yield int(u), int(m)


def timed(fn, reps):
    ts = []
    for _ in range(reps):
        gc.collect(); gc.disable()
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
        gc.enable()
    return ts


N = sum(1 for _ in stream_lines(RATINGS)); SPLIT = int(N * 0.8)
res = {"N": N, "split": SPLIT, "reps_main": REPS_MAIN, "gc_disabled": True, "main": {}, "param": {}}


def run_set_train():
    s = set()
    for i, (u, m) in enumerate(stream_lines(RATINGS)):
        if i >= SPLIT: break
        s.add(u * 10000 + m)


def run_bloom():
    bf = BloomFilterPy(BF_B * SPLIT, BF_K, 0)
    for i, (u, m) in enumerate(stream_lines(RATINGS)):
        if i >= SPLIT: break
        bf.add(u * 10000 + m)


def run_dict():
    d = Counter()
    for u, m in stream_lines(RATINGS):
        d[m] += 1


def run_cms():
    c = CountMinSketchPy(CMS_W, CMS_D, 0)
    for u, m in stream_lines(RATINGS):
        c.add(m)


def run_set_all():
    s = set()
    for u, m in stream_lines(RATINGS):
        s.add(u * 10000 + m)


def run_hll():
    h = HyperLogLogPy(HLL_P, 1)
    for u, m in stream_lines(RATINGS):
        h.add(u * 10000 + m)


timed(lambda: sum(1 for _ in stream_lines(RATINGS)), 1) 
res["read_parse_only_s"] = float(np.median(timed(lambda: sum(1 for _ in stream_lines(RATINGS)), REPS_MAIN)))
for name, fn, n in [("Bloom 정확(set)", run_set_train, SPLIT), ("Bloom Python", run_bloom, SPLIT), ("CMS 정확(dict)", run_dict, N),
                    ("CMS Python", run_cms, N), ("HLL 정확(set)", run_set_all, N), ("HLL Python", run_hll, N)]:
    ts = timed(fn, REPS_MAIN)
    res["main"][name] = {"time_s": float(np.median(ts)), "min_s": min(ts), "max_s": max(ts), "all": ts, "records": n, "rec_per_s": n / float(np.median(ts))}
    print("main", name, [round(t, 2) for t in ts], flush=True)

# 파라미터별 시간
data = []
for i, (u, m) in enumerate(stream_lines(RATINGS)):
    if i >= N_PARAM: break
    data.append((u, m))
keys = [u * 10000 + m for u, m in data]; movies = [m for u, m in data]
res["param"]["records"] = N_PARAM


def per_s(ts):
    return N_PARAM / float(np.median(ts))


def bloom_run(k):
    def f():
        bf = BloomFilterPy(BF_B * N_PARAM, k, 0)
        for x in keys: bf.add(x)
    return f


def cms_run(w, d):
    def f():
        c = CountMinSketchPy(w, d, 0)
        for x in movies: c.add(x)
    return f


def hll_run(p):
    def f():
        h = HyperLogLogPy(p, 1)
        for x in keys: h.add(x)
    return f


def set_run():
    s = set()
    for x in keys: s.add(x)


def dict_run():
    d = Counter()
    for x in movies: d[x] += 1


res["param"]["set_baseline"] = per_s(timed(set_run, REPS_PARAM)); res["param"]["dict_baseline"] = per_s(timed(dict_run, REPS_PARAM))
res["param"]["bloom_k"] = {str(k): per_s(timed(bloom_run(k), REPS_PARAM)) for k in [1, 2, 3, 4, 6, 8, 12, 16]}
print("bloom k", res["param"]["bloom_k"], flush=True)
res["param"]["cms_depth"] = {str(d): per_s(timed(cms_run(1024, d), REPS_PARAM)) for d in [1, 2, 4, 5, 8, 16]}
print("cms d", res["param"]["cms_depth"], flush=True)
res["param"]["cms_width"] = {str(w): per_s(timed(cms_run(w, 5), REPS_PARAM)) for w in [64, 1024, 16384]}
print("cms w", res["param"]["cms_width"], flush=True)
res["param"]["hll_p"] = {str(p): per_s(timed(hll_run(p), REPS_PARAM)) for p in [4, 8, 12, 16]}
print("hll p", res["param"]["hll_p"], flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DONE")
