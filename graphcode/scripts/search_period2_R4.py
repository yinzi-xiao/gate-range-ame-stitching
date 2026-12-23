"""Exhaustive search over period-2 bands at R = 4 for a target free distance T.

This search found the q = 7 row of Table I (App. E): with T = 9 = 2R + 1 it returns 24
bands, the first of which is (1,1,2,4), (1,5,2,6). For q = 3 with T = 8 and for q = 5 with
T = 9 it returns none. Free distances are computed on the line.

Pipeline; every rejection is backed by an explicit word, so the search is exhaustive:
  1. enumerate all period-2 bands, scaled so that the first nonzero tap is 1
     (scaling Gamma by a unit leaves every symplectic weight unchanged);
  2. degree gate: the vertex stabilizer has weight 1 + deg(i), so min deg >= T - 1;
  3. two-point filter (numpy): words with supp a in {s, s + delta}, delta <= 2R,
     both phases, all values; reject if one has weight < T;
  4. survivors: line ILP with a short window (an upper bound on d_free); reject if < T;
  5. remaining bands: full-window certification with certify_table1.dfree_ilp.

Band convention as in certify_table1.py: flat = (w0[0..R-1], w1[0..R-1]),
Gamma_{i,i+k} = w[i mod 2][k-1].

Run:
  python search_period2_R4.py Q T      (needs gurobipy; e.g. 7 9)
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certify_table1 import dfree_ilp  # noqa: E402

R, P = 4, 2


def enumerate_bands(q, T):
    """All period-2 flats with first nonzero tap = 1 and min degree >= T - 1."""
    out = []
    for flat in itertools.product(range(q), repeat=P * R):
        nz = [x for x in flat if x]
        if not nz or nz[0] != 1:
            continue
        w = (flat[:R], flat[R:])
        ok = True
        for r in range(P):
            deg = sum(1 for k in range(1, R + 1) if w[r][k - 1])
            deg += sum(1 for k in range(1, R + 1) if w[(r - k) % P][k - 1])
            if 1 + deg < T:
                ok = False
                break
        if ok:
            out.append(flat)
    return np.array(out, dtype=np.int64).reshape(-1, P, R)


def two_point_min(W, q):
    """Min symplectic weight over words a = e_s + v e_{s+delta} (v in F_q,
    0 <= delta <= 2R, phase of s in {0, 1}); vectorised over bands W[B, P, R]."""
    B = W.shape[0]
    best = np.full(B, 10 ** 6, dtype=np.int64)
    for phi in range(P):
        for delta in range(0, 2 * R + 1):
            vals = [0] if delta == 0 else range(1, q)
            for v in vals:
                inputs = [(0, 1)] + ([(delta, v)] if delta else [])
                wt = np.zeros(B, dtype=np.int64)
                for j in range(-R, delta + R + 1):
                    z = np.zeros(B, dtype=np.int64)
                    for s, val in inputs:
                        ps = (phi + s) % P
                        k = j - s
                        if 1 <= k <= R:          # Gamma_{s, s+k} = w[ps][k-1]
                            z += val * W[:, ps, k - 1]
                        elif 1 <= -k <= R:       # Gamma_{s-k', s}, k' = -k
                            kk = -k
                            z += val * W[:, (ps - kk) % P, kk - 1]
                    in_supp = any(j == s for s, _ in inputs)
                    wt += 1 if in_supp else (z % q != 0)
                best = np.minimum(best, wt)
    return best


def main():
    q, T = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    print(f"== period-2 search: q={q} R={R}, target d_free >= {T} (m >= {T-1}) ==", flush=True)
    W = enumerate_bands(q, T)
    print(f"  bands after scaling + degree gate: {len(W)} [{time.time()-t0:.0f}s]", flush=True)
    if len(W) == 0:
        print("  RESULT: no period-2 band can reach the target (degree gate).", flush=True)
        return
    tp = two_point_min(W, q)
    surv = W[tp >= T]
    hist = dict(zip(*(x.tolist() for x in np.unique(tp, return_counts=True))))
    print(f"  two-point filter: {len(surv)} survivors (min two-point weight >= {T}); "
          f"histogram of two-point minima: {hist} [{time.time()-t0:.0f}s]", flush=True)
    hits, unresolved = [], []
    for idx, Wb in enumerate(surv, 1):
        flat = tuple(int(x) for x in Wb.reshape(-1))
        res = dfree_ilp(flat, P, q, L=4 * R, time_limit=120)
        # a screen without an incumbent rejects nothing: send it to full certification
        if res["d_free"] is None or res["d_free"] >= T:
            full = dfree_ilp(flat, P, q, time_limit=3600)
            print(f"  candidate {flat}: screen {res['d_free']}, full d_free={full['d_free']} "
                  f"certified={full['certified']} L={full['L']}", flush=True)
            if not full["certified"] or full["d_free"] is None:
                unresolved.append(flat)
            elif full["d_free"] >= T:
                hits.append((flat, full))
        if idx % 200 == 0:
            print(f"    {idx}/{len(surv)} ILP-screened, hits so far {len(hits)} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    if unresolved:
        print(f"  WARNING: {len(unresolved)} band(s) not certified either way: {unresolved[:10]}",
              flush=True)
    if hits:
        print(f"  RESULT: {len(hits)} period-2 band(s) reach d_free >= {T}: "
              f"{[h[0] for h in hits[:10]]}", flush=True)
    else:
        print(f"  RESULT: no period-2 band reaches d_free >= {T} (exhaustive) "
              f"[{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
