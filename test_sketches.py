
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sketches import *

rng = np.random.default_rng(1)
keys = rng.integers(0, 10**9, 6000).tolist()
keys = keys + keys[:2000]  # 중복 포함
neg = rng.integers(10**9, 2 * 10**9, 2000).tolist()
kb, nb = key_bytes(keys), key_bytes(neg)

# (1) sha256
for x, s in [(12345, 0), ("user_101", 3), (987654321, 41)]:
    assert sha_int(x, s) == int(hashlib.sha256((str(x) + str(s)).encode()).hexdigest(), 16)
for m in (1000, 6_400_000, 16_000_033):
    L = sha_limbs(kb[:50], 7)
    assert mod_limbs(L, m).tolist() == [sha_int(k, 7) % m for k in keys[:50]], m
print("hash ok")

# (2) Bloom
m, k, base = 40000, 5, 2
a, b = BloomFilterPy(m, k, base), BloomFilter(m, k)
for x in keys:
    a.add(x)
b.add_many([sha_limbs(kb, base * 1000 + i) for i in range(k)])
assert bytes(a.bits) == b.bits.tobytes(), "bloom bits differ"
assert all(x in a for x in keys)  # 위음성 없음
fp_py = [x in a for x in neg]
fp_np = b.contains_many([sha_limbs(nb, base * 1000 + i) for i in range(k)]).tolist()
assert fp_py == fp_np
print("bloom ok; fpr", np.mean(fp_np), "theory", bloom_theory_fpr(len(set(keys)), m, k))

# CMS (키별 횟수로 반영)
w, d, base = 128, 4, 1
a, b = CountMinSketchPy(w, d, base), CountMinSketch(w, d)
for x in keys:
    a.add(x)
uk, cnt = np.unique(np.array(keys), return_counts=True)
ul = [sha_limbs(key_bytes(uk.tolist()), base * 1000 + j) for j in range(d)]
b.add_counts(ul, cnt)
for j in range(d):
    assert list(a.rows[j]) == b.table[j].tolist(), "cms differ"
est = b.query_many(ul)
assert (est >= cnt).all() and [a.query(int(x)) for x in uk[:200]] == est[:200].tolist()
cu = CountMinSketchPy(w, d, base, conservative=True)
for x in keys:
    cu.add(x)
est_cu = np.array([cu.query(int(x)) for x in uk[:500]])
assert (est_cu >= cnt[:500]).all() and (est_cu <= est[:500]).all()
print("cms ok")

# HLL
for p in (4, 10, 14):
    a, b = HyperLogLogPy(p, 5), HyperLogLog(p)
    for x in keys:
        a.add(x)
    b.add_hashes(sha_limbs(kb, 5)[:, 0])
    assert bytes(a.reg) == b.reg.tobytes(), "hll differ"
    print("hll p", p, "est", round(b.estimate()), "true", len(uk))
print("ALL OK")
