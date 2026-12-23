"""Certify the free distances behind Table I (App. E, Fixed-field numerical evidence).

Table I reports m = d_free - 1 (Corollary 1) for explicit bands. Ring computations
at n = 20..24 lie below the threshold of Corollary 1, so they do not certify the
eventual value. This script computes d_free on the LINE, exactly, by two methods:

  trellis  exact shortest path over the band's finite-state description
           (state = last 2R inputs and the phase), feasible for q^(2R) up to ~1e7;
  ilp      Gurobi ILP on an input window [phi, phi+L] for every phase phi, with
           L = 2R(D_ub - 1) and D_ub = 1 + min degree (vertex-stabilizer weight).
           A lightest word has consecutive input sites at most 2R apart (App. D:
           otherwise split it into two lighter nonzero words), so its input span
           is at most 2R(d_free - 1) <= L and the window cannot miss it. The value
           counts as certified only if Gurobi proves the bound (status OPTIMAL and
           ceil(ObjBound) == ObjVal).

Band convention (as in probe_qudit_mmax.period_p_circulant): flat has p*R
entries, reshaped to (p, R); Gamma_{i,i+k} = flat[i mod p][k-1], k = 1..R.

Needs gurobipy. The models of Table I stay below the size limit of the licence that
ships with the pip package.

Run:
  python certify_table1.py              every row of Table I
  python certify_table1.py ring         q = 11 row again, on rings (n = 72 is slow)
  python certify_table1.py search Q R   how the period-1 bands were found
"""

from __future__ import annotations

import itertools
import math
import sys
import time
from collections import deque


def weights(flat, p):
    R = len(flat) // p
    assert R * p == len(flat)
    return [tuple(int(x) for x in flat[r * R:(r + 1) * R]) for r in range(p)], R


def min_degree(w, p, R):
    """Degree of a vertex with phase r: forward taps w[r][k-1] and backward taps
    w[(r-k) mod p][k-1]."""
    degs = []
    for r in range(p):
        d = sum(1 for k in range(1, R + 1) if w[r][k - 1])
        d += sum(1 for k in range(1, R + 1) if w[(r - k) % p][k - 1])
        degs.append(d)
    return min(degs)


def out_at(j, a_get, w, p, R, q):
    """(a Gamma)_j = sum_k a_{j-k} w[(j-k)%p][k-1] + a_{j+k} w[j%p][k-1]."""
    s = 0
    for k in range(1, R + 1):
        s += a_get(j - k) * w[(j - k) % p][k - 1] + a_get(j + k) * w[j % p][k - 1]
    return s % q


# --------------------------------------------------------------------------
# exact trellis (0-1 BFS)
# --------------------------------------------------------------------------
def dfree_trellis(flat, p, q):
    """Exact d_free on the line. State after placing input a_i: the window
    (a_{i-2R+1}, ..., a_i) and the phase of the next index. Appending a_{i+1}
    fixes the output at site j = i+1-R, which costs 1 if a_j != 0 or
    (a Gamma)_j != 0. The path starts with a nonzero input and ends when the
    window is all zero again; then every later site is zero."""
    w, R = weights(flat, p)
    W = 2 * R
    zero = (0,) * W
    best = math.inf
    visited_total = 0

    def step(win, ph, s):
        """Append input s at the next index (phase ph). The window win holds the
        previous 2R inputs; the new output site is j = (new index) - R, which sits
        at position R of nw."""
        nw = win + (s,)
        j_ph = (ph - R) % p
        zj = 0
        for k in range(1, R + 1):
            zj += nw[R - k] * w[(j_ph - k) % p][k - 1] + nw[R + k] * w[j_ph][k - 1]
        cost = 1 if (nw[R] or zj % q) else 0
        return nw[1:], (ph + 1) % p, cost

    for phi in range(p):                       # phase of the first nonzero input
        dist = {}
        dq = deque()
        for s0 in range(1, q):                 # first input is nonzero
            nwin, nph, cost = step(zero, phi, s0)
            st = (nwin, nph)
            if cost < dist.get(st, math.inf):
                dist[st] = cost
                dq.append((cost, st)) if cost else dq.appendleft((cost, st))
        while dq:
            c, (win, ph) = dq.popleft()
            if c > dist.get((win, ph), math.inf) or c >= best:
                continue
            for s in range(q):
                nwin, nph, cost = step(win, ph, s)
                nst = (nwin, nph)
                nc = c + cost
                if nwin == zero:
                    best = min(best, nc)
                    continue
                if nc < dist.get(nst, math.inf) and nc < best:
                    dist[nst] = nc
                    if cost:
                        dq.append((nc, nst))
                    else:
                        dq.appendleft((nc, nst))
        visited_total += len(dist)
    return best, visited_total


# --------------------------------------------------------------------------
# ILP with a provably sufficient window
# --------------------------------------------------------------------------
def dfree_ilp(flat, p, q, L=None, time_limit=600, threads=0):
    import gurobipy as gp
    from gurobipy import GRB

    assert all(0 <= x < q for x in flat), "taps must lie in 0..q-1 (mod-q encoding)"
    w, R = weights(flat, p)
    d_ub = 1 + min_degree(w, p, R)
    if L is None:
        L = 2 * R * (d_ub - 1)
    best_val, best_word, certified, bound_min = None, None, True, math.inf
    for phi in range(p):
        mdl = gp.Model("dfree")
        mdl.Params.OutputFlag = 0
        mdl.Params.TimeLimit = time_limit
        mdl.Params.MIPGapAbs = 0.999            # integral objective
        if threads:
            mdl.Params.Threads = threads
        lo, hi = phi, phi + L
        a = mdl.addVars(range(lo, hi + 1), vtype=GRB.INTEGER, lb=0, ub=q - 1)

        def aval(i):
            return a[i] if lo <= i <= hi else 0

        jlo, jhi = lo - R, hi + R
        o = mdl.addVars(range(jlo, jhi + 1), vtype=GRB.INTEGER, lb=0, ub=q - 1)
        kk = mdl.addVars(range(jlo, jhi + 1), vtype=GRB.INTEGER, lb=0)
        for j in range(jlo, jhi + 1):
            terms = []
            for k in range(1, R + 1):
                c1 = w[(j - k) % p][k - 1]
                c2 = w[j % p][k - 1]
                if c1 and lo <= j - k <= hi:
                    terms.append(c1 * a[j - k])
                if c2 and lo <= j + k <= hi:
                    terms.append(c2 * a[j + k])
            mdl.addConstr(gp.quicksum(terms) == o[j] + q * kk[j])
        xa = mdl.addVars(range(lo, hi + 1), vtype=GRB.BINARY)
        xo = mdl.addVars(range(jlo, jhi + 1), vtype=GRB.BINARY)
        z = mdl.addVars(range(jlo, jhi + 1), vtype=GRB.BINARY)
        for i in range(lo, hi + 1):
            mdl.addConstr(a[i] <= (q - 1) * xa[i])
            mdl.addConstr(z[i] >= xa[i])
        for j in range(jlo, jhi + 1):
            mdl.addConstr(o[j] <= (q - 1) * xo[j])
            mdl.addConstr(z[j] >= xo[j])
        mdl.addConstr(a[lo] >= 1)                # min(supp a) = phi
        mdl.setObjective(gp.quicksum(z.values()), GRB.MINIMIZE)
        mdl.optimize()
        if mdl.SolCount == 0:
            certified = False
            continue
        val = int(round(mdl.ObjVal))
        bnd = math.ceil(mdl.ObjBound - 1e-6)
        bound_min = min(bound_min, bnd)
        if not (mdl.Status == GRB.OPTIMAL and bnd >= val):
            certified = False
        if best_val is None or val < best_val:
            best_val = val
            best_word = {i: int(round(a[i].X)) for i in range(lo, hi + 1) if a[i].X > 0.5}
    lower = min(bound_min, best_val if best_val is not None else math.inf)
    return {"d_free": best_val, "certified": certified, "lower_bound": lower,
            "d_ub_vertex": d_ub, "L": L, "word": best_word}


def ring_min_weight_ilp(flat, p, q, n, time_limit=3600):
    """Exact min_{a != 0} wt_s([a | a Gamma_n]) on the ring Z_n (p | n), by an ILP
    that needs no window argument. For n >= max(ell_f, 2R d_free, 2R+1) this equals
    d_free (Corollary 1), so it independently checks the line computation."""
    import gurobipy as gp
    from gurobipy import GRB

    w, R = weights(flat, p)
    assert n % p == 0 and n > 2 * R
    best, certified = None, True
    for phi in range(p):                       # rotate by multiples of p: some a_i != 0 with i < p
        mdl = gp.Model("ring")
        mdl.Params.OutputFlag = 0
        mdl.Params.TimeLimit = time_limit
        mdl.Params.MIPGapAbs = 0.999
        a = mdl.addVars(range(n), vtype=GRB.INTEGER, lb=0, ub=q - 1)
        o = mdl.addVars(range(n), vtype=GRB.INTEGER, lb=0, ub=q - 1)
        kk = mdl.addVars(range(n), vtype=GRB.INTEGER, lb=0)
        for j in range(n):
            terms = []
            for k in range(1, R + 1):
                c1 = w[(j - k) % p][k - 1]
                c2 = w[j % p][k - 1]
                if c1:
                    terms.append(c1 * a[(j - k) % n])
                if c2:
                    terms.append(c2 * a[(j + k) % n])
            mdl.addConstr(gp.quicksum(terms) == o[j] + q * kk[j])
        xa = mdl.addVars(range(n), vtype=GRB.BINARY)
        xo = mdl.addVars(range(n), vtype=GRB.BINARY)
        z = mdl.addVars(range(n), vtype=GRB.BINARY)
        for i in range(n):
            mdl.addConstr(a[i] <= (q - 1) * xa[i])
            mdl.addConstr(o[i] <= (q - 1) * xo[i])
            mdl.addConstr(z[i] >= xa[i])
            mdl.addConstr(z[i] >= xo[i])
        for i in range(phi):                   # phases below phi already covered
            mdl.addConstr(a[i] == 0)
        mdl.addConstr(a[phi] >= 1)
        mdl.setObjective(gp.quicksum(z.values()), GRB.MINIMIZE)
        mdl.optimize()
        if mdl.SolCount == 0:
            certified = False
            continue
        val = int(round(mdl.ObjVal))
        if not (mdl.Status == GRB.OPTIMAL and math.ceil(mdl.ObjBound - 1e-6) >= val):
            certified = False
        best = val if best is None else min(best, val)
    return best, certified


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------
TABLE_I = [  # (q, p, flat, m) in the order of Table I
    (3, 2, (1, 1, 1, 2), 4),                          # R = 2
    (3, 1, (1, 1, 2), 5),                             # R = 3
    (3, 1, (0, 1, 1, 2), 6),                          # R = 4
    (3, 2, (0, 1, 1, 1, 1, 2, 2, 0, 2, 2), 8),        # R = 5
    (5, 1, (1, 1, 2, 3), 7),                          # R = 4 from here on
    (7, 2, (1, 1, 2, 4, 1, 5, 2, 6), 8),
    (11, 1, (1, 4, 6, 3), 8),
    (13, 1, (9, 6, 1, 10), 8),
    (17, 1, (1, 2, 3, 1), 8),
]
TRELLIS_MAX_STATES = 10 ** 6   # cross-check by the trellis when q^(2R) is at most this
RING_CHECK = [  # independent check on rings: (q, p, flat, n); n = 72 >= 2R d_free
    (11, 1, (1, 4, 6, 3), 20), (11, 1, (1, 4, 6, 3), 24), (11, 1, (1, 4, 6, 3), 72),
]


def stage_table():
    print("== Table I: d_free on the line (ILP; trellis cross-check where feasible) ==", flush=True)
    ok = True
    for q, p, flat, m in TABLE_I:
        R = len(flat) // p
        t0 = time.time()
        res = dfree_ilp(flat, p, q, time_limit=3600)
        good = res["certified"] and res["d_free"] == m + 1
        note = ""
        if q ** (2 * R) <= TRELLIS_MAX_STATES:
            dt, _ = dfree_trellis(flat, p, q)
            good &= dt == m + 1
            note = f", trellis d_free={dt}"
        ok &= good
        print(f"  q={q:2d} R={R} p={p} band={weights(flat, p)[0]}: d_free={res['d_free']} "
              f"certified={res['certified']}{note} -> m={res['d_free'] - 1} "
              f"(Table I: {m}) {'OK' if good else 'DIFFERS'} [{time.time()-t0:.0f}s]", flush=True)
    print(f"ALL PASS: {ok}", flush=True)
    return ok


def stage_search(q, R, screen_L=None, time_limit=60):
    """Period-1 bands with all taps nonzero, normalised b_1 = 1 (scaling Gamma by
    a unit leaves every symplectic weight unchanged). Screen with a short window,
    then certify the best bands with the full window."""
    print(f"== search: q={q} R={R} period 1, b_1 = 1, all taps nonzero ==", flush=True)
    screen_L = screen_L or 4 * R
    best, best_bands, unresolved = -1, [], []
    t0 = time.time()
    cands = [(1,) + rest for rest in itertools.product(range(1, q), repeat=R - 1)]
    for n_done, flat in enumerate(cands, 1):
        res = dfree_ilp(flat, 1, q, L=screen_L, time_limit=time_limit)
        v = res["d_free"]
        if v is None:                          # no incumbent: not a rejection
            unresolved.append(flat)
            continue
        if v > best:
            best, best_bands = v, [flat]
        elif v == best:
            best_bands.append(flat)
        if n_done % 25 == 0:
            print(f"    {n_done}/{len(cands)} screened, best so far {best} "
                  f"({len(best_bands)} bands) [{time.time()-t0:.0f}s]", flush=True)
    print(f"  screen: max d_free (window {screen_L}) = {best} on {len(best_bands)} bands; "
          f"e.g. {best_bands[:5]}; unresolved (no incumbent) = {len(unresolved)} "
          f"[{time.time()-t0:.0f}s]", flush=True)
    for flat in best_bands[:3]:
        res = dfree_ilp(flat, 1, q, time_limit=3600)
        print(f"  certify band={flat}: d_free={res['d_free']} certified={res['certified']} "
              f"lower={res['lower_bound']} L={res['L']} word={res['word']}", flush=True)
    return best, best_bands


def stage_ring():
    print("== independent ring check (no window argument) ==", flush=True)
    for q, p, flat, n in RING_CHECK:
        t0 = time.time()
        val, cert = ring_min_weight_ilp(flat, p, q, n)
        print(f"  q={q} band={flat} ring n={n}: min wt_s={val} -> m={val - 1} "
              f"certified={cert} [{time.time()-t0:.0f}s]", flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "table"
    if stage == "table":
        return stage_table()
    if stage == "ring":
        stage_ring()
    elif stage == "search":
        stage_search(int(sys.argv[2]), int(sys.argv[3]))
    else:
        sys.exit(f"unknown stage {stage}")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
