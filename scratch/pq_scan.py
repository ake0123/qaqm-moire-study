"""3x3 parameter scan (t_perp, beta) of atomistic TTG, theta = 1.61 deg (m0 = 20).

For each (ti, lambi):
  - levels at moire M (to compare with the paper's remote band at ~ -0.42 t_perp, Fig. 1c)
  - W_Gamma(V): splitting of the two distinct flat-band levels at Gamma (singlet / doublet),
    tracked continuously in bias, V = 0..1 t_perp in 21 steps (Fig. 1e).
Energies in units of t_perp (= ti).  Results: scratch/pq_scan_ti{ti}_lam{lam}.npz
"""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from pyqula import specialgeometry, specialhopping

g = specialgeometry.twisted_multilayer(m0=20, rot=[1, 0, 1])
z = np.array(g.z)
Vs = np.linspace(0, 1, 21)


def distinct(e, tol):
    out = [e[0]]
    for x in e[1:]:
        if x - out[-1] > tol:
            out.append(x)
    return np.array(out)


# usage: pq_scan.py "0.12,0.13" "5,6"   (defaults: the original 3x3 grid)
TIS = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0.15, 0.18, 0.21]
LAMS = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [6.0, 7.0, 8.0]
for ti in TIS:
    for lam in LAMS:
        h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
                              mgenerator=specialhopping.twisted_matrix(ti=ti, lambi=lam))
        hk = h.get_hk_gen()
        HG = sp.csc_matrix(hk(np.zeros(3)))
        HM = sp.csc_matrix(hk(np.array([0.5, 0.0, 0.0])))
        eM = np.sort(sla.eigsh(HM, k=20, sigma=1e-5, which="LM", return_eigenvectors=False)) / ti
        levels, W = [], []
        center = None
        for V in Vs:
            H = (HG + sp.diags(0.5 * V * ti * z / 3.0)).tocsc()
            sig = 1e-5 if center is None else center * ti + 1e-6
            e = np.sort(sla.eigsh(H, k=12, sigma=sig, which="LM", return_eigenvectors=False)) / ti
            u = distinct(e, 1e-4)
            ref = 0.0 if center is None else center
            pair = np.sort(u[np.argsort(np.abs(u - ref))[:2]])
            center = pair.mean()
            levels.append(e)
            W.append(pair[1] - pair[0])
        W = np.array(W)
        np.savez(f"scratch/pq_scan_ti{ti}_lam{lam}.npz", V=Vs, W=W, levels=np.array(levels), eM=eM)
        r = W / W[0]
        mins = [f"{Vs[i]:.2f}({r[i]:.2f})" for i in range(1, len(r) - 1) if r[i] < r[i - 1] and r[i] <= r[i + 1]]
        Mneg = eM[(eM < -0.05) & (eM > -0.8)]
        print(f"ti={ti} lam={lam}: W0={W[0]:.4f} t_perp  local minima V(W/W0): {' '.join(mins) or 'none'}  "
              f"W(1)/W0={r[-1]:.2f}  M levels<0: {np.round(np.unique(np.round(Mneg,3)),3)}", flush=True)
print("SCAN DONE", flush=True)
