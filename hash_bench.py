import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sketches import sha_int

M64 = (1 << 64) - 1
GOLD = 0x9E3779B97F4A7C15


def mix_py(x, seed=0):
    z = (x + (seed + 1) * GOLD) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


N, BUCKETS = 1_000_000, 1000
keys = [u * 10000 + (i % 3952) for i, u in enumerate(range(1, N + 1))]
out = {}
for name, fn in [("SHA-256", sha_int), ("splitmix64 (비암호)", mix_py)]:
    best = 1e9
    for _ in range(3):
        t = time.perf_counter()
        for x in keys:
            fn(x, 3)
        best = min(best, time.perf_counter() - t)
    h0 = np.array([fn(x, 0) % BUCKETS for x in keys[:200_000]])
    h1 = np.array([fn(x, 1) % BUCKETS for x in keys[:200_000]])
    cnt = np.bincount(h0, minlength=BUCKETS)
    exp = len(h0) / BUCKETS
    chi2 = float(((cnt - exp) ** 2 / exp).sum())
    out[name] = {"us_per_hash": best / N * 1e6, "hash_per_s": N / best, "chi2_uniform_df999": chi2,
                 "bucket_min": int(cnt.min()), "bucket_max": int(cnt.max()), "bucket_expected": exp,
                 "seed_corr": float(((h0 - h0.mean()) * (h1 - h1.mean())).mean() / (h0.std() * h1.std()))}
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
