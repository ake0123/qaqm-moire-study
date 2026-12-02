"""Label atomistic TTG levels at moire Gamma by valley vs bias (C3 is not exact: twist axis at a bond centre).

Model: pyqula twisted_multilayer(m0=20, rot=[1,0,1]) (theta = 1.61 deg, 7566 sites),
t = 1, t_perp = 0.15, lambda_i = 8 (pyqula default).  Bias +-V/2 on outer layers.
Question: does each valley's singlet/doublet crossing happen at a different bias
(-> two dips in W_Gamma, as in Ramires & Lado Fig. 1e)?
"""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from pyqula import specialgeometry, specialhopping
from pyqula.operatortk.valley import get_valley

tp = 0.15
g = specialgeometry.twisted_multilayer(m0=20, rot=[1, 0, 1])
h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
                      mgenerator=specialhopping.twisted_matrix(ti=tp, lambi=8.0))
H0 = sp.csc_matrix(h.get_hk_gen()(np.zeros(3)))
r = np.array(g.r)
z = r[:, 2]
N = len(r)

# ---- valley operator at Gamma (modified Haldane coupling, pyqula convention)
Vop = sp.csc_matrix(get_valley(h)(k=np.zeros(3)))

# ---- scan
prev = np.load("scratch/pq_wgamma.npz")
Vs = np.round(np.arange(0.50, 0.9001, 0.01), 3)
rows = []
for V in Vs:
    H = H0 + sp.diags(0.5 * V * tp * z / 3.0)
    # target the singlet/doublet pair: center sigma on previous coarse-scan levels
    i = np.argmin(abs(prev["V"] - V))
    e_prev = np.sort(prev["E"][i])
    near = e_prev[np.argsort(np.abs(e_prev - (-0.0021 - 0.085 * V)))[:6]]
    sigma = tp * near.mean()
    E, U = sla.eigsh(H.tocsc(), k=10, sigma=sigma, which="LM")
    o = np.argsort(E); E, U = E[o], U[:, o]
    # group degeneracies, then diagonalize valley, then C3, inside each group
    groups, cur = [], [0]
    for n in range(1, len(E)):
        if E[n] - E[cur[-1]] < 1e-7: cur.append(n)
        else: groups.append(cur); cur = [n]
    groups.append(cur)
    for gidx in groups:
        Ug = U[:, gidx]
        vv = np.linalg.eigvalsh(Ug.conj().T @ (Vop @ Ug))
        for v in vv:
            rows.append((V, E[gidx].mean() / tp, v))
    line = " ".join(f"{E[gg].mean()/tp:+.6f}x{len(gg)}" for gg in groups)
    print(f"{V:.2f} {line}", flush=True)

np.save("scratch/pq_gamma_labels.npy", np.array(rows))
print("DONE", flush=True)
