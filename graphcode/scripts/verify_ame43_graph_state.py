"""Check the AME(4,3) -> graph-state step (Sec. II C) and its Fourier-convention dependence.

Checks (pure numpy, state vectors on 4 qutrits):
  1. F|x> = 3^{-1/2} sum_y w^{xy}|y> satisfies F X F^-1 = Z, F Z F^-1 = X^-1 (and F^-1 the reverse).
  2. |Omega> = 3^{-1} sum_{i,j} |i, j, i+j, i+2j>  with F on qutrits 3,4 equals the graph state of
     Gamma_AME = [[0,0,1,1],[0,0,1,2],[1,1,0,0],[1,2,0,0]]  (Sec. II C), fidelity 1.
     With F^-1 on qutrits 3,4 (the convention H Z H^dag = X) it equals the graph state of -Gamma_AME.
  3. Gamma_AME is 2-uniform (lightest nonzero stabilizer element has symplectic weight 3).
  4. Deleting vertex 0 gives Gamma_base = [[0,1,2],[1,0,0],[2,0,0]] with classical generator (0,1,1).

Run:  python verify_ame43_graph_state.py
"""
import itertools
import numpy as np

w = np.exp(2j * np.pi / 3)
F = np.array([[w ** (x * y) for x in range(3)] for y in range(3)]) / np.sqrt(3)
Finv = F.conj().T
X = np.roll(np.eye(3), 1, axis=0)
Z = np.diag([w ** k for k in range(3)])


def graph_state(G):
    n = len(G)
    st = np.ones(3 ** n, complex) / np.sqrt(3 ** n)
    for idx in range(3 ** n):
        d = [(idx // 3 ** (n - 1 - k)) % 3 for k in range(n)]
        ph = sum(G[a][b] * d[a] * d[b] for a in range(n) for b in range(a + 1, n))
        st[idx] *= w ** ph
    return st


def apply_local(U, psi, sites, n=4):
    t = psi.reshape([3] * n)
    for s in sites:
        t = np.moveaxis(np.tensordot(U, t, axes=([1], [s])), 0, s)
    return t.reshape(-1)


def main() -> bool:
    ok = True
    ok &= np.allclose(F @ X @ Finv, Z) and np.allclose(F @ Z @ Finv, X.T)
    ok &= np.allclose(Finv @ X @ F, Z.conj()) and np.allclose(Finv @ Z @ F, X)
    print("1. F X F^-1 = Z, F Z F^-1 = X^-1 :", ok)

    psi = np.zeros(81, complex)
    for i in range(3):
        for j in range(3):
            psi[((i * 3 + j) * 3 + (i + j) % 3) * 3 + (i + 2 * j) % 3] += 1
    psi /= np.linalg.norm(psi)
    G = [[0, 0, 1, 1], [0, 0, 1, 2], [1, 1, 0, 0], [1, 2, 0, 0]]
    Gneg = [[(-x) % 3 for x in r] for r in G]
    fF = abs(np.vdot(graph_state(G), apply_local(F, psi, [2, 3])))
    fFinv = abs(np.vdot(graph_state(Gneg), apply_local(Finv, psi, [2, 3])))
    c2 = np.isclose(fF, 1) and np.isclose(fFinv, 1)
    ok &= c2
    print(f"2. F on qutrits 3,4 -> Gamma_AME (fid {fF:.4f}); F^-1 -> -Gamma_AME (fid {fFinv:.4f}) :", c2)

    Gm = np.array(G)

    def ws(a):
        z = (a @ Gm) % 3
        return int(np.count_nonzero((a != 0) | (z != 0)))
    mw = min(ws(np.array(a)) for a in itertools.product(range(3), repeat=4) if any(a))
    ok &= mw == 3
    print("3. min symplectic weight of V_S(Gamma_AME) = 3 :", mw == 3)

    keep = [1, 2, 3]
    sub = Gm[np.ix_(keep, keep)].tolist()
    row = Gm[0, keep].tolist()
    c4 = sub == [[0, 1, 2], [1, 0, 0], [2, 0, 0]] and row == [0, 1, 1]
    ok &= c4
    print("4. delete vertex 0 -> Gamma_base, classical generator (0,1,1) :", c4)
    print("ALL PASS:", bool(ok))
    return bool(ok)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
