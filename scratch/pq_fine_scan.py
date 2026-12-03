"""Fine (t_perp, beta) scan of atomistic TTG W_Gamma(V) around t_perp = 0.13 t, beta = 6.

W_Gamma = middle gap (states 6|7) of the 12-state flat manifold at Gamma, as in ttg_atomistic.py.
Bias grid: 0..1 step 0.05 plus 0.50..0.90 step 0.01.
Usage:  pq_fine_scan.py <ti> "<lam1,lam2,...>"      -> scratch/fine/w_ti{ti}_lam{lam}.npz
        pq_fine_scan.py summary                     -> table + scratch/pq_fine_scan.png
"""
import os
import sys
import time

import numpy as np

OUT = "scratch/fine"
VS = np.unique(np.round(np.r_[np.arange(0, 1.0001, 0.05), np.arange(0.5, 0.9001, 0.01)], 3))
PAPER = np.array([[0.62, 0.12], [0.70, 0.25], [0.77, 0.12], [1.0, 1.15]])   # Fig. 1e, read by eye


def run(ti, lams):
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    from pyqula import specialgeometry, specialhopping

    os.makedirs(OUT, exist_ok=True)
    g = specialgeometry.twisted_multilayer(m0=20, rot=[1, 0, 1])
    z = np.array(g.z)
    for lam in lams:
        fn = f"{OUT}/w_ti{ti:g}_lam{lam:g}.npz"
        if os.path.exists(fn):
            continue
        t0 = time.time()
        h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
                              mgenerator=specialhopping.twisted_matrix(ti=ti, lambi=lam))
        HG = sp.csc_matrix(h.get_hk_gen()(np.zeros(3)))
        center, W, levels = 0.0, [], []
        for V in VS:
            H = (HG + sp.diags(0.5 * V * ti * z / 3.0)).tocsc()
            e = np.sort(sla.eigsh(H, k=12, sigma=center * ti + 1e-6, which="LM",
                                  return_eigenvectors=False)) / ti
            center = 0.5 * (e[5] + e[6])
            levels.append(e)
            W.append(e[6] - e[5])
        np.savez(fn, V=VS, W=np.array(W), levels=np.array(levels))
        print(f"ti={ti:g} lam={lam:g}: {features(VS, np.array(W))}  {time.time()-t0:.0f}s", flush=True)


def features(V, W):
    r = W / W[0]
    i = np.where((V > 0.45) & (V < 0.95))[0]
    mins = [j for j in i if r[j] < r[j - 1] and r[j] <= r[j + 1]]
    maxs = [j for j in i if r[j] > r[j - 1] and r[j] >= r[j + 1]]
    s = "min " + " ".join(f"{V[j]:.2f}({r[j]:.3f})" for j in mins)
    s += " | max " + " ".join(f"{V[j]:.2f}({r[j]:.3f})" for j in maxs)
    return s + f" | W(1)/W0 {r[-1]:.2f}"


def summary():
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(glob.glob(f"{OUT}/w_ti*_lam*.npz"))
    pars = sorted({(float(f.split("_ti")[1].split("_lam")[0]), float(f.split("_lam")[1][:-4])) for f in files})
    tis = sorted({p[0] for p in pars})
    lams = sorted({p[1] for p in pars})
    ncol = 3
    nrow = -(-len(tis) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow), sharey=True)
    axs = np.atleast_1d(axs).ravel()
    for ax in axs[len(tis):]:
        ax.axis("off")
    for ax, ti in zip(axs, tis):
        for k, lam in enumerate(lams):
            fn = f"{OUT}/w_ti{ti:g}_lam{lam:g}.npz"
            if not os.path.exists(fn):
                continue
            d = np.load(fn)
            r = d["W"] / d["W"][0]
            ax.plot(d["V"], r, "-", lw=1.2, color=plt.cm.viridis(k / max(len(lams) - 1, 1)), label=f"β={lam:g}")
            print(f"ti={ti:g} lam={lam:g}: {features(d['V'], d['W'])}  W0={d['W'][0]:.4f}")
        ax.plot(*PAPER.T, "k*", ms=10)
        ax.set_title(f"t⊥ = {ti:g} t")
        ax.set_xlabel("V [t⊥]")
        ax.set_ylim(0, 1.6)
        ax.set_xlim(0.4, 1.0)
    axs[0].set_ylabel("W_Γ / W_Γ(0)")
    axs[0].legend(fontsize=7)
    fig.suptitle("Atomistic TTG, θ = 1.61°: W_Γ(V) (middle gap of 12 Γ flat states); ★ paper Fig. 1e")
    fig.tight_layout()
    fig.savefig("scratch/pq_fine_scan.png", dpi=140)
    print("wrote scratch/pq_fine_scan.png")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        run(float(sys.argv[1]), [float(x) for x in sys.argv[2].split(",")])
