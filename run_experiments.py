import gc
import json
import math
import os
import sys
import time
import tracemalloc
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sketches import *

RATINGS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
BLOOM_BASES = [0, 1, 2]
CMS_BASES = [0, 1, 2, 3, 4]
HLL_SEEDS = list(range(1, 11))


def stream_lines(path):
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            u, m, _, _ = line.split("::")
            yield int(u), int(m)


def pair_key(u, m):
    return u * 10000 + m


U, M = [], []
for u, m in stream_lines(RATINGS):
    U.append(u); M.append(m)
U = np.array(U, dtype=np.int64); M = np.array(M, dtype=np.int64)
P = U * 10000 + M
N = len(P)
SPLIT = int(N * 0.8)
print("records", N, "train(insert)", SPLIT, "heldout", N - SPLIT, flush=True)
R = {"N": N, "split": SPLIT}

gt_pairs_train = set(P[:SPLIT].tolist())
gt_pairs_all = set(P.tolist())
gt_users = set(U.tolist()); gt_movies = set(M.tolist())
movie_counts = Counter(M.tolist())
R["gt"] = {"uniq_pairs": len(gt_pairs_all), "uniq_users": len(gt_users), "uniq_movies": len(gt_movies),
           "train_pairs": len(gt_pairs_train), "top_movie_count": movie_counts.most_common(1)[0][1]}
print("GT", R["gt"], flush=True)
neg_keys = P[SPLIT:]
assert not any(x in gt_pairs_train for x in neg_keys.tolist()[:20000])
pos_idx = np.random.default_rng(0).choice(SPLIT, 200_000, replace=False)

# Bloom
n_ins = SPLIT
KB_P = key_bytes(P.tolist())
BITS = [2, 3, 4, 6, 8, 10, 12, 16, 20]
KMAX = 16
bits_res = {b: [] for b in BITS}
k_res = {k: [] for k in range(1, KMAX + 1)}
bloom_np_bits_base0 = None


def bloom_eval(cache, m, k):
    bf = BloomFilter(m, k)
    bf.add_many([cache[i][:SPLIT] for i in range(k)])
    fpr = bf.contains_many([cache[i][SPLIT:] for i in range(k)]).mean()
    fnr = 1 - bf.contains_many([cache[i][:SPLIT][pos_idx] for i in range(k)]).mean()
    fill = float(np.unpackbits(bf.bits).sum()) / m
    return fpr, fnr, fill, bf


for base in BLOOM_BASES:
    t0 = time.perf_counter()
    cache = [sha_limbs(KB_P, base * 1000 + i) for i in range(KMAX)]
    print(f"bloom base {base}: hashes computed in {time.perf_counter()-t0:.1f}s", flush=True)
    for b in BITS:
        k = max(1, round(b * math.log(2)))
        fpr, fnr, fill, bf = bloom_eval(cache, int(b * n_ins), k)
        bits_res[b].append((fpr, fnr, fill, k))
        if base == 0 and b == 8:
            bloom_np_bits_base0 = bf.bits.tobytes()
    for k in range(1, KMAX + 1):
        fpr, fnr, fill, _ = bloom_eval(cache, int(8 * n_ins), k)
        k_res[k].append((fpr, fnr, fill))
    del cache; gc.collect()

bl = {"bits_sweep": [], "k_sweep": []}
for b in BITS:
    rs = bits_res[b]; k = rs[0][3]
    bl["bits_sweep"].append({"bits_per_elem": b, "k": k, "mem_bytes": int(b * n_ins / 8),
                             "fpr_mean": float(np.mean([r[0] for r in rs])), "fpr_std": float(np.std([r[0] for r in rs])),
                             "fnr_max": float(max(r[1] for r in rs)), "fill": float(np.mean([r[2] for r in rs])),
                             "theory": bloom_theory_fpr(n_ins, b * n_ins, k)})
    print("bloom b", b, bl["bits_sweep"][-1], flush=True)
for k in range(1, KMAX + 1):
    rs = k_res[k]
    bl["k_sweep"].append({"k": k, "fpr_mean": float(np.mean([r[0] for r in rs])), "fpr_std": float(np.std([r[0] for r in rs])),
                          "fill": float(np.mean([r[2] for r in rs])), "theory": bloom_theory_fpr(n_ins, 8 * n_ins, k)})
    print("bloom k", k, bl["k_sweep"][-1], flush=True)
R["bloom"] = bl

# Count-Min
mv_ids = sorted(movie_counts)
true_c = np.array([movie_counts[x] for x in mv_ids], dtype=np.int64)
KB_M = key_bytes(mv_ids)
top100 = np.argsort(-true_c)[:100]
top20 = set(np.argsort(-true_c)[:20].tolist())
MAXD = 64
cms_cache = {base: [sha_limbs(KB_M, base * 1000 + j) for j in range(MAXD)] for base in CMS_BASES}


def cms_metrics(est, w):
    err = est - true_c
    assert (err >= 0).all(), "CMS는 과소추정하면 안 된다"
    rel = err / true_c
    bound = math.e / w * N
    top20_est = set(np.argsort(-est, kind="stable")[:20].tolist())
    return {"rel_all": float(rel.mean()), "rel_top100": float(rel[top100].mean()), "mae": float(err.mean()),
            "max_err": float(err.max()), "bound": bound, "viol": float((err > bound).mean()),
            "top20_recall": len(top20 & top20_est) / 20}


def cms_run(w, d, base):
    c = CountMinSketch(w, d)
    lim = cms_cache[base][:d]
    c.add_counts(lim, true_c.astype(np.float64))
    return cms_metrics(c.query_many(lim), w)


def avg(rs):
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}


cm = {"width": [], "depth": [], "fixmem": [], "cu": []}
for w in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
    r = avg([cms_run(w, 4, s) for s in CMS_BASES]); r.update(w=w, d=4, mem=w * 4 * 4); cm["width"].append(r); print("cms w", r, flush=True)
for d in [1, 2, 3, 4, 5, 6, 8, 10, 12]:
    r = avg([cms_run(256, d, s) for s in CMS_BASES]); r.update(w=256, d=d, mem=256 * d * 4); cm["depth"].append(r); print("cms d", r, flush=True)
for d in [1, 2, 4, 8, 16, 32, 64]:  # 총 셀 수 1024 고정
    w = 1024 // d
    r = avg([cms_run(w, d, s) for s in CMS_BASES]); r.update(w=w, d=d, mem=1024 * 4); cm["fixmem"].append(r); print("cms fixmem", r, flush=True)
# Conservative update: 스트림(100만 건)을 순서대로 1건씩 처리 (해시 인덱스는 영화별로 미리 계산해 조회)
mv_pos = {x: i for i, x in enumerate(mv_ids)}
M_pos = np.array([mv_pos[x] for x in M.tolist()], dtype=np.int64).tolist()
for w in [64, 128, 256, 512]:
    d = 4
    idx = [mod_limbs(cms_cache[0][j], w).tolist() for j in range(d)]
    per_movie = [[idx[j][i] for j in range(d)] for i in range(len(mv_ids))]
    rows = [[0] * w for _ in range(d)]
    for pos in M_pos:
        ii = per_movie[pos]
        mn = min(rows[j][ii[j]] for j in range(d)) + 1
        for j in range(d):
            if rows[j][ii[j]] < mn:
                rows[j][ii[j]] = mn
    est = np.array([min(rows[j][per_movie[i][j]] for j in range(d)) for i in range(len(mv_ids))], dtype=np.int64)
    r = cms_metrics(est, w); std = cms_run(w, 4, 0)
    cm["cu"].append({"w": w, "cu_rel_all": r["rel_all"], "std_rel_all": std["rel_all"],
                     "cu_rel_top100": r["rel_top100"], "std_rel_top100": std["rel_top100"]}); print("cms cu", cm["cu"][-1], flush=True)
R["cms"] = cm

# ================================================================ 3) HyperLogLog
# HLL 은 같은 키를 여러 번 넣어도 레지스터(max)가 같으므로 users/movies 는 서로 다른 값만 넣어도 결과가 동일하다.
sets = {"pairs": (P.tolist(), KB_P), "users": (sorted(gt_users), None), "movies": (mv_ids, KB_M)}
sets["users"] = (sets["users"][0], key_bytes(sets["users"][0]))
hl = {}
h64 = {}  # (name, seed) -> 상위 64비트 해시
for name, (vals, kb) in sets.items():
    for s in HLL_SEEDS:
        h64[(name, s)] = sha_limbs(kb, s)[:, 0].copy()
    print("hll hashes", name, flush=True)


def hll_est(name, p, s):
    h = HyperLogLog(p); h.add_hashes(h64[(name, s)]); return h.estimate()


for name in ["pairs", "users", "movies"]:
    truth = len(sets[name][0]); rows = []
    for p in range(4, 17):
        est = np.array([hll_est(name, p, s) for s in HLL_SEEDS])
        rel = np.abs(est - truth) / truth
        rows.append({"p": p, "m": 1 << p, "mem": 1 << p, "rel_mean": float(rel.mean()), "rel_std": float(rel.std()),
                     "rel_max": float(rel.max()), "bias": float(((est - truth) / truth).mean()), "theory": 1.04 / math.sqrt(1 << p)})
        print("hll", name, rows[-1], flush=True)
    hl[name] = {"truth": truth, "rows": rows}
a, b, full = HyperLogLog(12), HyperLogLog(12), HyperLogLog(12)  # 병합 검증
hh = h64[("pairs", 1)]
a.add_hashes(hh[: N // 2]); b.add_hashes(hh[N // 2:]); full.add_hashes(hh); a.merge(b)
hl["merge_equal"] = bool((a.reg == full.reg).all())
R["hll"] = hl
del h64; gc.collect()

# ================================================================ 4) 메모리 / 시간 (기본 설정, 강의식 순수 Python 1건씩 처리)
BF_B, BF_K, CMS_W, CMS_D, HLL_P = 8, 6, 1024, 5, 12
R["cfg"] = {"bloom_bits_per_elem": BF_B, "bloom_k": BF_K, "cms_w": CMS_W, "cms_d": CMS_D, "hll_p": HLL_P}
m_bits = BF_B * n_ins


def timed(fn):
    gc.collect(); t0 = time.perf_counter(); out = fn(); return time.perf_counter() - t0, out


def peak_mem(fn):
    gc.collect(); tracemalloc.start(); out = fn(); cur, pk = tracemalloc.get_traced_memory(); tracemalloc.stop(); return cur, pk, out


bm = {}
tt, _ = timed(lambda: sum(1 for _ in stream_lines(RATINGS)))
R["read_parse_only_s"] = tt
print("read+parse only", tt, flush=True)


def run_set_train():
    s = set()
    for i, (u, m) in enumerate(stream_lines(RATINGS)):
        if i >= SPLIT: break
        s.add(pair_key(u, m))
    return s


def run_bloom_py():
    bf = BloomFilterPy(m_bits, BF_K, 0)
    for i, (u, m) in enumerate(stream_lines(RATINGS)):
        if i >= SPLIT: break
        bf.add(pair_key(u, m))
    return bf


def run_dict():
    d = Counter()
    for u, m in stream_lines(RATINGS):
        d[m] += 1
    return d


def run_cms_py():
    c = CountMinSketchPy(CMS_W, CMS_D, 0)
    for u, m in stream_lines(RATINGS):
        c.add(m)
    return c


def run_set_all():
    s = set()
    for u, m in stream_lines(RATINGS):
        s.add(pair_key(u, m))
    return s


def run_hll_py():
    h = HyperLogLogPy(HLL_P, 1)
    for u, m in stream_lines(RATINGS):
        h.add(pair_key(u, m))
    return h


bench = {}
for name, fn, n_rec, kind in [
    ("Bloom 정확(set)", run_set_train, SPLIT, "gt"), ("Bloom Python", run_bloom_py, SPLIT, "sk"),
    ("CMS 정확(dict)", run_dict, N, "gt"), ("CMS Python", run_cms_py, N, "sk"),
    ("HLL 정확(set)", run_set_all, N, "gt"), ("HLL Python", run_hll_py, N, "sk"),
]:
    ts = []
    for _ in range(3):
        tt, obj = timed(fn); ts.append(tt)
    cur, pk, _ = peak_mem(fn)
    tt = float(np.median(ts))
    if kind == "gt":
        nb = int(sys.getsizeof(obj) + (sum(sys.getsizeof(k) for k in obj) if isinstance(obj, set) else
                                       sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in obj.items())))
    else:
        nb = obj.nbytes
    bench[name] = {"time_s": tt, "rec_per_s": n_rec / tt, "ds_bytes": int(nb), "tracemalloc_peak": int(pk), "records": n_rec,
                   "time_all": [float(x) for x in ts]}
    print("bench", name, bench[name], flush=True)
    if name == "Bloom Python":  # 검증: 강의식 1건씩 처리한 비트 배열 == 사전계산 numpy 경로의 비트 배열
        R["bloom_py_equals_precomputed"] = bytes(obj.bits) == bloom_np_bits_base0
        print("bloom py == precomputed:", R["bloom_py_equals_precomputed"], flush=True)
R["bench"] = bench

# 조회 처리량: Bloom(Python, 강의식) vs set
bf_py = run_bloom_py(); st = run_set_train()
qs = neg_keys[:100000].tolist()
tq, _ = timed(lambda: sum(1 for x in qs if x in bf_py)); R["bloom_query_py_per_s"] = len(qs) / tq
tq, _ = timed(lambda: sum(1 for x in qs if x in st)); R["set_query_per_s"] = len(qs) / tq
R["bloom_default_fpr"] = next(r["fpr_mean"] for r in bl["bits_sweep"] if r["bits_per_elem"] == BF_B)
R["bloom_default_theory"] = bloom_theory_fpr(n_ins, m_bits, BF_K)
R["hll_default_rel"] = next(r["rel_mean"] for r in hl["pairs"]["rows"] if r["p"] == HLL_P)
R["cms_default"] = avg([cms_run(CMS_W, CMS_D, s) for s in CMS_BASES])
R["hash"] = "sha256(str(item)+str(seed)) (강의 방식)"

json.dump(R, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DONE")
