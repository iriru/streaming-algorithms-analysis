
import hashlib
import math
from array import array

import numpy as np


# 해시 SHA-256 + seed
def sha_int(item, seed):
    return int.from_bytes(hashlib.sha256((str(item) + str(seed)).encode()).digest(), "big")


def key_bytes(keys):
    return [str(k).encode() for k in keys]


def sha_limbs(kb, seed):
    sfx = str(seed).encode()
    sha = hashlib.sha256
    buf = b"".join([sha(k + sfx).digest() for k in kb])
    return np.frombuffer(buf, dtype=">u8").astype(np.uint64).reshape(-1, 4)


def mod_limbs(L, m):
    u = np.uint64
    r1, r2, r3 = pow(2, 64, m), pow(2, 128, m), pow(2, 192, m)
    mm = u(m)
    out = (L[:, 0] % mm) * u(r3) % mm
    out = (out + (L[:, 1] % mm) * u(r2) % mm) % mm
    out = (out + (L[:, 2] % mm) * u(r1) % mm) % mm
    out = (out + L[:, 3] % mm) % mm
    return out.astype(np.intp)


# Bloom Filter  (비트 배열 m, 해시 k)
def bloom_theory_fpr(n, m, k):
    return (1.0 - math.exp(-k * n / m)) ** k


class BloomFilterPy:
    def __init__(self, m, k, base=0):
        self.m, self.k, self.base = m, k, base
        self.bits = bytearray((m + 7) // 8)

    def _idx(self, x):
        return [sha_int(x, self.base * 1000 + i) % self.m for i in range(self.k)]

    def add(self, x):
        b = self.bits
        for i in self._idx(x):
            b[i >> 3] |= 1 << (i & 7)

    def __contains__(self, x):
        b = self.bits
        for i in self._idx(x):
            if not (b[i >> 3] >> (i & 7)) & 1:
                return False
        return True

    @property
    def nbytes(self):
        return len(self.bits)


class BloomFilter:

    def __init__(self, m, k):
        self.m, self.k = m, k
        self.bits = np.zeros((m + 7) // 8, dtype=np.uint8)

    def add_many(self, limbs):
        for i in range(self.k):
            idx = mod_limbs(limbs[i], self.m)
            np.bitwise_or.at(self.bits, idx >> 3, (np.uint8(1) << (idx & 7).astype(np.uint8)).astype(np.uint8))

    def contains_many(self, limbs):
        ok = None
        for i in range(self.k):
            idx = mod_limbs(limbs[i], self.m)
            hit = ((self.bits[idx >> 3] >> (idx & 7).astype(np.uint8)) & 1).astype(bool)
            ok = hit if ok is None else (ok & hit)
        return ok

    @property
    def nbytes(self):
        return self.bits.nbytes


# Count-Min Sketch
class CountMinSketchPy:
    def __init__(self, w, d, base=0, conservative=False):
        self.w, self.d, self.base, self.cu = w, d, base, conservative
        self.rows = [array("I", [0]) * w for _ in range(d)]

    def _idx(self, x):
        return [sha_int(x, self.base * 1000 + i) % self.w for i in range(self.d)]

    def add(self, x):
        idx = self._idx(x)
        rows = self.rows
        if self.cu:  # conservative update: 최솟값 행만 올린다
            m = min(rows[j][i] for j, i in enumerate(idx)) + 1
            for j, i in enumerate(idx):
                if rows[j][i] < m:
                    rows[j][i] = m
        else:
            for j, i in enumerate(idx):
                rows[j][i] += 1

    def query(self, x):
        return min(self.rows[j][i] for j, i in enumerate(self._idx(x)))

    @property
    def nbytes(self):
        return self.w * self.d * 4


class CountMinSketch:

    def __init__(self, w, d):
        self.w, self.d = w, d
        self.table = np.zeros((d, w), dtype=np.uint32)

    def add_counts(self, limbs, counts):
        for j in range(self.d):
            idx = mod_limbs(limbs[j], self.w)
            self.table[j] += np.bincount(idx, weights=counts, minlength=self.w).astype(np.uint32)

    def query_many(self, limbs):
        est = None
        for j in range(self.d):
            v = self.table[j][mod_limbs(limbs[j], self.w)]
            est = v if est is None else np.minimum(est, v)
        return est.astype(np.int64)

    @property
    def nbytes(self):
        return self.table.nbytes


# HyperLogLog
def _alpha(m):
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1 + 1.079 / m)


def _hll_estimate(reg):
    m = len(reg)
    e = _alpha(m) * m * m / np.sum(2.0 ** (-reg.astype(np.float64)))
    zeros = int(np.count_nonzero(reg == 0))
    if e <= 2.5 * m and zeros > 0:
        return m * math.log(m / zeros)
    return e


class HyperLogLogPy:
    def __init__(self, p, seed=0):
        self.p, self.m, self.seed = p, 1 << p, seed
        self.reg = bytearray(self.m)

    def add(self, x):
        h = sha_int(x, self.seed) >> 192
        i = h >> (64 - self.p)
        rho = (64 - self.p) - (h & ((1 << (64 - self.p)) - 1)).bit_length() + 1
        if rho > self.reg[i]:
            self.reg[i] = rho

    def estimate(self):
        return _hll_estimate(np.frombuffer(bytes(self.reg), dtype=np.uint8))

    @property
    def nbytes(self):
        return self.m


class HyperLogLog:
    def __init__(self, p):
        self.p, self.m = p, 1 << p
        self.reg = np.zeros(self.m, dtype=np.uint8)

    def add_hashes(self, h):
        u = np.uint64
        idx = (h >> u(64 - self.p)).astype(np.intp)
        w = h & u((1 << (64 - self.p)) - 1)
        bl = np.frexp(w.astype(np.float64))[1]
        rho = ((64 - self.p) - bl + 1).astype(np.uint8)
        np.maximum.at(self.reg, idx, rho)

    def merge(self, other):
        np.maximum(self.reg, other.reg, out=self.reg)

    def estimate(self):
        return _hll_estimate(self.reg)

    @property
    def nbytes(self):
        return self.reg.nbytes
