"""Atomistic reproduction of Ramires & Lado, PRL 127, 026401 (2021), Figs. 1(c,d) and 2(a-d).

Model (paper Eq. 1, built with pyqula):
  twisted trilayer graphene, top/bottom aligned, middle layer twisted, theta = 1.61 deg
  (commensurate cell m0 = 20, 7566 sites), first-neighbour t = 1,
  interlayer t_perp (dz^2/r^2) exp(-beta (r - d)), d = 3 a_cc (pyqula), bias +-V/2 on outer layers.
  t_perp = 0.13, beta = 6: chosen by the W_Gamma(V) scan as the best match to Fig. 1e
  (paper quotes only "t_perp ~ 0.15 t"; beta not given).
Energies in units of t_perp, measured from E0(V) = midpoint of the middle gap of the
12-state flat-band manifold at Gamma (the paper places the flat bands at E = 0).

Usage:  .venv/bin/python ttg_atomistic.py compute      (~20-30 min, writes ttg_atomistic_cache.npz)
        .venv/bin/python ttg_atomistic.py plot         (writes ttg_atomistic_fig1.png, _fig2.png)
        .venv/bin/python ttg_atomistic.py wgamma       (~5 min, Fig. 1e data -> ttg_atomistic_wgamma.npz)
        .venv/bin/python ttg_atomistic.py plot_wgamma  (writes ttg_atomistic_fig1e.png)
"""
import sys
import time

import numpy as np

TI, LAM, M0 = 0.13, 6.0, 20
# optional override:  ttg_atomistic.py <mode> <t_perp> <beta>  -> files get a _ti{..}_lam{..} suffix
if len(sys.argv) > 3:
    TI, LAM = float(sys.argv[2]), float(sys.argv[3])
SUF = "" if (TI, LAM) == (0.13, 6.0) else f"_ti{TI:g}_lam{LAM:g}"
CACHE = f"ttg_atomistic_cache{SUF}.npz"


# ----------------------------------------------------------------------------- compute
def compute(nseg=(30, 15, 15, 30), nev_band=40, nk_ldos=6, nev_ldos=24):
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    from pyqula import specialgeometry, specialhopping
    from pyqula.operatortk.valley import get_valley

    t0 = time.time()
    g = specialgeometry.twisted_multilayer(m0=M0, rot=[1, 0, 1])
    h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
                          mgenerator=specialhopping.twisted_matrix(ti=TI, lambi=LAM))
    hk = h.get_hk_gen()
    vk = get_valley(h)
    r = np.array(g.r)
    z = r[:, 2]
    N = len(r)
    print(f"built H: {N} sites, {time.time()-t0:.0f}s", flush=True)

    # path in fractional reciprocal coordinates (b1.b2 at 120 deg)
    G, K, M = np.zeros(2), np.array([2 / 3, 1 / 3]), np.array([0.5, 0.0])
    Kp = 2 * M - K
    B = 2 * np.pi * np.linalg.inv(np.array([g.a1[:2], g.a2[:2]])).T
    nodes = [G, K, M, Kp, G]
    kpts, xk, ticks, x0 = [], [], [0.0], 0.0
    for i, n in enumerate(nseg):
        L = np.linalg.norm((nodes[i + 1] - nodes[i]) @ B)
        for s in np.linspace(0, 1, n, endpoint=(i == 3)):
            kpts.append(nodes[i] + s * (nodes[i + 1] - nodes[i]))
            xk.append(x0 + s * L)
        x0 += L
        ticks.append(x0)
    kpts, xk = np.array(kpts), np.array(xk)

    def Hk(k, V):
        return (sp.csc_matrix(hk(np.r_[k, 0.0])) + sp.diags(0.5 * V * TI * z / 3.0)).tocsc()

    def e0_at_gamma(V):
        e = np.sort(sla.eigsh(Hk(G, V), k=40, sigma=0.0, which="LM", return_eigenvectors=False))
        # the 12-state flat manifold = 12 states nearest the median of the 40 lowest-|E| states
        c = np.median(e)
        flat = np.sort(e[np.argsort(np.abs(e - c))[:12]])
        return 0.5 * (flat[5] + flat[6])

    def observables(k, E, U):
        """valley (diagonalized within degenerate groups), layer polarization, atomic IPR."""
        Vop = vk(k=np.r_[k, 0.0])
        val = np.zeros(len(E))
        i = 0
        while i < len(E):
            j = i + 1
            while j < len(E) and E[j] - E[j - 1] < 1e-7:
                j += 1
            Ug = U[:, i:j]
            w, R = np.linalg.eigh(Ug.conj().T @ (Vop @ Ug))
            U[:, i:j] = Ug @ R
            val[i:j] = w
            i = j
        p = np.abs(U) ** 2
        layer = p[z > 1].sum(0) - p[z < -1].sum(0)
        ipr = N * (p ** 2).sum(0)
        return val, layer, ipr, p

    out = {"x": xk, "ticks": np.array(ticks)}
    for V in (0.0, 0.6):
        E0 = e0_at_gamma(V)
        Es, vals, lays, iprs = [], [], [], []
        for ik, k in enumerate(kpts):
            E, U = sla.eigsh(Hk(k, V), k=nev_band, sigma=E0, which="LM")
            o = np.argsort(E)
            E, U = E[o], U[:, o]
            val, lay, ipr, _ = observables(k, E, U)
            Es.append((E - E0) / TI); vals.append(val); lays.append(lay); iprs.append(ipr)
            if ik % 10 == 0:
                print(f"V={V}: k {ik+1}/{len(kpts)}  {time.time()-t0:.0f}s", flush=True)
        tag = f"V{V:g}"
        out[f"E_{tag}"], out[f"valley_{tag}"] = np.array(Es), np.array(vals)
        out[f"layer_{tag}"], out[f"ipr_{tag}"] = np.array(lays), np.array(iprs)
        out[f"E0_{tag}"] = E0

    # LDOS on a k-grid at V = 0.6
    V = 0.6
    E0 = out["E0_V0.6"]
    Eg, Pg = [], []
    for s in (np.arange(nk_ldos) + 0.5) / nk_ldos:
        for u in (np.arange(nk_ldos) + 0.5) / nk_ldos:
            E, U = sla.eigsh(Hk(np.array([s, u]), V), k=nev_ldos, sigma=E0, which="LM")
            Eg.append((E - E0) / TI)
            Pg.append((np.abs(U) ** 2).astype(np.float32))
    print(f"LDOS grid done {time.time()-t0:.0f}s", flush=True)
    out["ldos_E"], out["ldos_P"] = np.array(Eg), np.array(Pg)
    out["r"], out["a1"], out["a2"] = r, np.array(g.a1), np.array(g.a2)
    np.savez_compressed(CACHE, **out)
    print(f"wrote {CACHE}  total {time.time()-t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- Fig. 1e
WCACHE = f"ttg_atomistic_wgamma{SUF}.npz"


def compute_wgamma():
    """W_Gamma(V) = middle gap (states 6|7) of the 12-state flat manifold at Gamma.
    Coarse grid 0..1 (step 0.05) plus fine grid 0.50..0.90 (step 0.01)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    from pyqula import specialgeometry, specialhopping

    t0 = time.time()
    g = specialgeometry.twisted_multilayer(m0=M0, rot=[1, 0, 1])
    h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
                          mgenerator=specialhopping.twisted_matrix(ti=TI, lambi=LAM))
    HG = sp.csc_matrix(h.get_hk_gen()(np.zeros(3)))
    z = np.array(g.z)
    Vs = np.unique(np.round(np.r_[np.arange(0, 1.0001, 0.05), np.arange(0.5, 0.9001, 0.01)], 3))
    levels, W = [], []
    center = 0.0                       # tracked flat-manifold centre, units of t_perp
    for V in Vs:
        H = (HG + sp.diags(0.5 * V * TI * z / 3.0)).tocsc()
        e = np.sort(sla.eigsh(H, k=12, sigma=center * TI + 1e-6, which="LM",
                              return_eigenvectors=False)) / TI
        center = 0.5 * (e[5] + e[6])
        levels.append(e)
        W.append(e[6] - e[5])
        print(f"V={V:.2f}  W={W[-1]:.5f} t_perp  {time.time()-t0:.0f}s", flush=True)
    np.savez(WCACHE, V=Vs, W=np.array(W), levels=np.array(levels))
    print(f"wrote {WCACHE}", flush=True)


def plot_wgamma():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(WCACHE)
    V, W, lev = d["V"], d["W"], d["levels"]
    r = W / W[0]
    paper = np.array([[0.62, 0.12], [0.70, 0.25], [0.77, 0.12], [1.0, 1.15]])   # read by eye
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(V, r, "o-", ms=3, color="C3", label=f"atomistic, t⊥ = {TI}t, β = {LAM:g}")
    ax[0].plot(*paper.T, "k*", ms=12, label="paper Fig. 1e (approx.)")
    ax[0].set_xlabel("Interlayer bias V [t⊥]")
    ax[0].set_ylabel("W_Γ / W_Γ(V=0)")
    ax[0].set_ylim(0, 1.4)
    ax[0].set_title("(e) middle gap of the 12 flat-band states at Γ")
    ax[0].legend(fontsize=8)
    c = 0.5 * (lev[:, 5] + lev[:, 6])
    ax[1].plot(V, lev - c[:, None], ".", ms=3, color="k")
    ax[1].set_xlabel("Interlayer bias V [t⊥]")
    ax[1].set_ylabel("E − (E₆+E₇)/2  [t⊥]")
    ax[1].set_title("the 12 Γ levels: dips = anticrossings")
    fig.tight_layout()
    fig.savefig(f"ttg_atomistic_fig1e{SUF}.png", dpi=150)
    inner = (V > 0.5) & (V < 0.9)
    i = np.where(inner)[0]
    mins = [j for j in i if r[j] < r[j - 1] and r[j] <= r[j + 1]]
    maxs = [j for j in i if r[j] > r[j - 1] and r[j] >= r[j + 1]]
    print("minima:", [(V[j], round(r[j], 3)) for j in mins], " maxima:", [(V[j], round(r[j], 3)) for j in maxs],
          f" W(1)/W0 = {r[-1]:.2f}")
    print(f"wrote ttg_atomistic_fig1e{SUF}.png")


# ----------------------------------------------------------------------------- plot
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    d = np.load(CACHE)
    x, ticks = d["x"], d["ticks"]

    def bands(ax, tag, color=None, cmap=None, vmin=None, vmax=None, ylim=0.5, s=2):
        E = d[f"E_{tag}"]
        X = np.repeat(x[:, None], E.shape[1], axis=1)
        sel = np.abs(E) < ylim
        if color is None:
            sc = ax.scatter(X[sel], E[sel], s=s, c="k")
        else:
            sc = ax.scatter(X[sel], E[sel], s=s, c=color[sel], cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(ticks)
        ax.set_xticklabels(["Γ", "K", "M", "K'", "Γ"])
        for t in ticks[1:-1]:
            ax.axvline(t, color="0.85", lw=0.5, zorder=0)
        ax.set_xlim(ticks[0], ticks[-1])
        ax.set_ylim(-ylim, ylim)
        ax.set_ylabel("Energy [t⊥]")
        return sc

    # ---- Fig 1 (c, d)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    bands(ax[0], "V0")
    ax[0].set_title("(c) V = 0")
    v = d["valley_V0.6"]
    vn = np.clip(v / np.abs(v).max(), -1, 1)
    sc = bands(ax[1], "V0.6", color=vn, cmap="bwr_r", vmin=-1, vmax=1)
    fig.colorbar(sc, ax=ax[1], label="valley V_z (normalized)")
    ax[1].set_title("(d) V = 0.6 t⊥")
    fig.suptitle(f"Atomistic TTG, θ = 1.61°, t⊥ = {TI}t, β = {LAM:g} — cf. Ramires & Lado Fig. 1(c,d)")
    fig.tight_layout()
    fig.savefig(f"ttg_atomistic_fig1{SUF}.png", dpi=150)

    # ---- Fig 2
    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    sc = bands(ax[0, 0], "V0.6", color=d["layer_V0.6"], cmap="coolwarm_r", vmin=-1, vmax=1, ylim=0.1, s=4)
    fig.colorbar(sc, ax=ax[0, 0], label="layer polarization L = P_top − P_bottom")
    ax[0, 0].set_title("(a) V = 0.6 t⊥")
    ipr = d["ipr_V0.6"]
    sc = bands(ax[0, 1], "V0.6", color=ipr, cmap="cool", vmin=1, vmax=np.percentile(ipr[np.abs(d["E_V0.6"]) < 0.1], 99),
               ylim=0.1, s=4)
    fig.colorbar(sc, ax=ax[0, 1], label="IPR  N·Σ|ψ_i|⁴  (1 = uniform)")
    ax[0, 1].set_title("(b) localization")

    r, a1, a2 = d["r"], d["a1"][:2], d["a2"][:2]
    Eg, Pg = d["ldos_E"], d["ldos_P"]
    # flat-band energy: median of the most localized states near E=0 along the path
    E06 = d["E_V0.6"]
    w = np.abs(E06) < 0.1
    flat = np.median(E06[w][ipr[w] > np.percentile(ipr[w], 80)])
    # real-space grid covering 2x2 cells via periodic images
    xy = r[:, :2]
    imgs = np.concatenate([xy + i * a1 + j * a2 for i in (-1, 0, 1) for j in (-1, 0, 1)])
    L = np.linalg.norm(a1)
    ext = 1.1 * L
    nb = 220
    cen = (np.arange(nb) + 0.5) / nb * 2 * ext - ext
    # AA at the origin; AB at the centroid of the triangle (0, a1, a2) (a1, a2 at 60 deg)
    ab = (a1 + a2) / 3 if np.dot(a1, a2) > 0 else (2 * a1 + a2) / 3
    iAA = (np.argmin(abs(cen)), np.argmin(abs(cen)))
    iAB = (np.argmin(abs(cen - ab[0])), np.argmin(abs(cen - ab[1])))
    # (c): states within 0.005 of the flat energy; (d): dispersive states 0.015..0.06 above it
    windows = ((ax[1, 0], (-0.005, 0.005), "(c) flat"), (ax[1, 1], (0.015, 0.06), "(d) dispersive"))
    for axx, (lo, hi), lab in windows:
        wts = ((Eg - flat >= lo) & (Eg - flat <= hi)).astype(float)   # (nk, nev) box window
        nst = int(wts.sum())
        rho = np.einsum("kn,kin->i", wts, Pg)                          # per site, summed over layers
        rho_img = np.tile(rho, 9)
        H2, _, _ = np.histogram2d(imgs[:, 0], imgs[:, 1], bins=nb, range=[[-ext, ext], [-ext, ext]],
                                  weights=rho_img)
        Hn, _, _ = np.histogram2d(imgs[:, 0], imgs[:, 1], bins=nb, range=[[-ext, ext], [-ext, ext]])
        sm = gaussian_filter(H2, 3) / np.maximum(gaussian_filter(Hn, 3), 1e-9)
        c = sm[iAA] / sm[iAB]
        im = axx.imshow(sm.T / sm.max(), origin="lower", extent=[-ext, ext, -ext, ext], cmap="inferno", vmin=0)
        axx.set_aspect("equal")
        axx.set_xlim(-L, L); axx.set_ylim(-L, L)
        axx.set_title(f"{lab}: ω−E_flat ∈ [{lo:+.3f}, {hi:+.3f}] t⊥\n"
                      f"{nst} states, LDOS(AA)/LDOS(AB) = {c:.1f}", fontsize=10)
        axx.set_xlabel("x [a_cc]")
        axx.set_ylabel("y [a_cc]")
        fig.colorbar(im, ax=axx, label="LDOS / max")
        print(f"{lab}: window [{lo},{hi}] {nst} states  AA/AB = {c:.2f}")
    fig.suptitle(f"Atomistic TTG, V = 0.6 t⊥, t⊥ = {TI:g}t, β = {LAM:g} — cf. Ramires & Lado Fig. 2")
    fig.tight_layout()
    fig.savefig(f"ttg_atomistic_fig2{SUF}.png", dpi=150)
    print(f"wrote ttg_atomistic_fig1{SUF}.png, ttg_atomistic_fig2{SUF}.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "plot"
    {"compute": compute, "plot": plot, "wgamma": compute_wgamma, "plot_wgamma": plot_wgamma}[mode]()
