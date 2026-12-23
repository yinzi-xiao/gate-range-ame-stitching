"""Check of Theorem 3 (logical free distance vs ring code distance).

For a period-p, bandwidth-R band Gamma_inf over F_3 and a motif mu in F_3^p, define on
the infinite line

    chi_mu(a)      = sum_i a_i mu_{i mod p}
    d_free         = min_{a != 0}        wt_s([a | a Gamma_inf])
    d_free^log     = min_{chi_mu(a) != 0} wt_s([a | a Gamma_inf])

and on the ring Z_n (n = pN, c_N = mu^{(+)N}, C_N = span c_N)

    d_gr(n)  = min_{a . c_N != 0} wt_s([a | a Gamma_n])
    d_cl(n)  = min_{a, s in {1,2}} wt_s([a | a Gamma_n + s c_N])
    d(n)     = min(d_gr, d_cl)                (CWS distance, Proposition 1)

Claim: d_gr(n) = d_free^log for all n >= n_0 = max(ell, 2R d_free^log, 2R+1),
where ell = length of the symplectic-support interval of a minimising line word;
and d(n) = d_free^log for all large N.  Everything is solved exactly by small ILPs
(needs gurobipy).

Run:  python verify_logical_free_distance.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import gurobipy as gp
from gurobipy import GRB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cws_muniformity import canonical_graph_adjacency  # noqa: E402

Q = 3


# ----------------------------------------------------------------- bands
def gamma_line(b, p, R, i, j):
    d = j - i
    if 1 <= d <= R:
        return b[i % p][d]
    if 1 <= -d <= R:
        return b[j % p][-d]
    return 0


def ring_gamma(b, p, R, n):
    assert n % p == 0 and n > 2 * R
    G = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for t in range(1, R + 1):
            v = b[i % p][t]
            if v:
                G[i, (i + t) % n] += v
                G[(i + t) % n, i] += v
    return G % Q


def random_band(p, R, rng):
    return {r: {t: int(rng.integers(0, Q)) for t in range(1, R + 1)} for r in range(p)}


# ------------------------------------------------------------------- ILPs
def _support_model(name):
    m = gp.Model(name)
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = 300
    return m


def ring_min_weight(G, c, mode):
    """mode: 'state' (a != 0), 'graph' (a.c != 0), 'classical' (a Gamma + s c, s in {1,2})."""
    n = G.shape[0]
    m = _support_model("ring")
    a = m.addVars(n, vtype=GRB.INTEGER, lb=0, ub=Q - 1)
    xa = m.addVars(n, vtype=GRB.BINARY)
    z = m.addVars(n, vtype=GRB.INTEGER, lb=0, ub=Q - 1)
    k = m.addVars(n, vtype=GRB.INTEGER, lb=0)
    xz = m.addVars(n, vtype=GRB.BINARY)
    u = m.addVars(n, vtype=GRB.BINARY)
    s = m.addVar(vtype=GRB.INTEGER, lb=1, ub=Q - 1) if mode == "classical" else 0
    for j in range(n):
        raw = gp.quicksum(int(G[i, j]) * a[i] for i in range(n) if G[i, j])
        if mode == "classical" and c[j]:
            raw = raw + int(c[j]) * s
        m.addConstr(raw == z[j] + Q * k[j])
        m.addConstr(a[j] <= (Q - 1) * xa[j])
        m.addConstr(a[j] >= xa[j])            # xa = 1  <=>  a >= 1
        m.addConstr(z[j] <= (Q - 1) * xz[j])
        m.addConstr(z[j] >= xz[j])
        m.addConstr(u[j] >= xa[j])
        m.addConstr(u[j] >= xz[j])
    if mode == "state":
        m.addConstr(gp.quicksum(xa[i] for i in range(n)) >= 1)
    elif mode == "graph":
        t = m.addVar(vtype=GRB.INTEGER, lb=0)
        r = m.addVar(vtype=GRB.INTEGER, lb=1, ub=Q - 1)
        m.addConstr(gp.quicksum(int(c[i]) * a[i] for i in range(n) if c[i]) == Q * t + r)
    m.setObjective(gp.quicksum(u[j] for j in range(n)), GRB.MINIMIZE)
    m.optimize()
    assert m.Status == GRB.OPTIMAL, m.Status
    return int(round(m.ObjVal))


def line_min_weight(b, p, R, mu, L, logical):
    """Line word a on [0, L]; min supp(a) in [0, p-1] (all translations mod p);
    logical=True adds chi_mu(a) != 0.  Returns (weight, ell, edge_warning)."""
    m = _support_model("line")
    idx_a = range(0, L + 1)
    idx_z = range(-R, L + R + 1)
    a = m.addVars(idx_a, vtype=GRB.INTEGER, lb=0, ub=Q - 1)
    xa = m.addVars(idx_a, vtype=GRB.BINARY)
    z = m.addVars(idx_z, vtype=GRB.INTEGER, lb=0, ub=Q - 1)
    k = m.addVars(idx_z, vtype=GRB.INTEGER, lb=0)
    xz = m.addVars(idx_z, vtype=GRB.BINARY)
    u = m.addVars(idx_z, vtype=GRB.BINARY)
    for j in idx_z:
        raw = gp.quicksum(gamma_line(b, p, R, i, j) * a[i] for i in idx_a
                          if gamma_line(b, p, R, i, j))
        m.addConstr(raw == z[j] + Q * k[j])
        m.addConstr(z[j] <= (Q - 1) * xz[j])
        m.addConstr(z[j] >= xz[j])
        m.addConstr(u[j] >= xz[j])
        if 0 <= j <= L:
            m.addConstr(a[j] <= (Q - 1) * xa[j])
            m.addConstr(a[j] >= xa[j])
            m.addConstr(u[j] >= xa[j])
    m.addConstr(gp.quicksum(xa[i] for i in range(p)) >= 1)          # anchor
    if logical:
        t = m.addVar(vtype=GRB.INTEGER, lb=0)
        r = m.addVar(vtype=GRB.INTEGER, lb=1, ub=Q - 1)
        m.addConstr(gp.quicksum(int(mu[i % p]) * a[i] for i in idx_a if mu[i % p]) == Q * t + r)
    m.setObjective(gp.quicksum(u[j] for j in idx_z), GRB.MINIMIZE)
    m.optimize()
    assert m.Status == GRB.OPTIMAL, m.Status
    supp = [j for j in idx_z if u[j].X > 0.5]
    ell = max(supp) - min(supp) + 1
    edge = max(i for i in idx_a if xa[i].X > 0.5) > L - R
    return int(round(m.ObjVal)), ell, edge


# ------------------------------------------------------------------- cases
def run_case(label, b, p, R, mu, n_list):
    print(f"\n=== {label}: p={p} R={R} mu={mu} band={ {r: [b[r][t] for t in range(1, R+1)] for r in b} }")
    L = 4 * R * R + 2 * R + 2 * p        # ell <= 4R^2+2R+1 for a minimal logical word
    dfree, ell0, e0 = line_min_weight(b, p, R, mu, L, logical=False)
    dlog, ell, e1 = line_min_weight(b, p, R, mu, L, logical=True)
    assert not (e0 or e1), "enlarge L"
    n0 = max(ell, 2 * R * dlog, 2 * R + 1)
    print(f"  line: d_free={dfree}  d_free^log={dlog}  ell={ell}  predicted n_0={n0}  "
          f"({'degenerate' if dfree < dlog else 'non-degenerate'})")
    ok = True
    onset = None
    for n in n_list:
        G = ring_gamma(b, p, R, n)
        N = n // p
        c = np.tile(np.array(mu, dtype=np.int64), N)
        st = ring_min_weight(G, c, "state")
        dg = ring_min_weight(G, c, "graph")
        dc = ring_min_weight(G, c, "classical")
        d = min(dg, dc)
        flag = "" if n < n0 else ("OK" if dg == dlog else "MISMATCH")
        if n >= n0 and dg != dlog:
            ok = False
        if onset is None and dg == dlog:
            onset = n
        print(f"  n={n:3d}  state_min={st}  d_gr={dg}  d_cl={dc}  d={d}   {flag}")
    print(f"  d_gr(n) == d_free^log for all listed n >= n_0={n0}: {ok}   (first n with equality: {onset})")
    return ok


def main():
    # brickwall: Gamma_{i,i+1} = (2,1,1), Gamma_{i,i+2} = (1,2,2) by residue
    bw = {0: {1: 2, 2: 1}, 1: {1: 1, 2: 2}, 2: {1: 1, 2: 2}}
    for n in (9, 12, 15):
        assert np.array_equal(ring_gamma(bw, 3, 2, n), canonical_graph_adjacency(n)), n
    print("ring_gamma(brickwall) == canonical_graph_adjacency for n=9,12,15: True")
    results = [run_case("brickwall", bw, 3, 2, (0, 1, 1), list(range(9, 31, 3)))]
    rng = np.random.default_rng(20260910)
    for seed in range(3):
        b = random_band(3, 2, rng)
        results.append(run_case(f"random p=3 R=2 #{seed}", b, 3, 2, (0, 1, 1), list(range(9, 31, 3))))
    b = random_band(3, 2, rng)
    results.append(run_case("random p=3 R=2, random motif", b, 3, 2, (1, 2, 1), list(range(9, 31, 3))))
    b = random_band(2, 3, rng)
    results.append(run_case("random p=2 R=3", b, 2, 3, (1, 1), list(range(8, 33, 2))))
    b = random_band(1, 3, rng)
    results.append(run_case("random p=1 R=3", b, 1, 3, (1,), list(range(7, 33, 1))))
    b = random_band(4, 2, rng)
    results.append(run_case("random p=4 R=2", b, 4, 2, (1, 0, 2, 0), list(range(8, 33, 4))))
    print(f"\nALL CASES PASS: {all(results)}")


if __name__ == "__main__":
    main()
