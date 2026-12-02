"""Continuum-model reproduction of Figs. 1(c-e) and 2(a-d) of
Ramires & Lado, "Emulating heavy fermions in twisted trilayer graphene", PRL 127, 026401 (2021).

The paper uses an atomistic tight-binding model (t = 3 eV, t_perp = 0.15 t = 0.45 eV).
Here: mirror-symmetric TTG continuum model (ttg.py) with hbar v_F = 1.5 t a_cc, w0 = w1
(rigid, unrelaxed lattice, as in the atomistic model).  Energies and bias are shown in
units of t_perp = 0.45 eV for comparison with the paper's axes.

Valley: the continuum model is written for valley K; valley K' bands are obtained by time
reversal, E_K'(Gamma + d) = E_K(Gamma - d) (same layer polarization, IPR and density).

W_Gamma (Fig. 1e): splitting of the two flat-band states at moire Gamma.  At Gamma the
flat-band states are the C3 singlets (non-degenerate levels); remote bands form doublets.
"""

import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np

from ttg import TTG

warnings.filterwarnings("ignore", category=RuntimeWarning)   # spurious numpy-2.0/Accelerate matmul warnings


def w_gamma(m, V, tol=1e-6):
    E = np.linalg.eigvalsh(m.hamiltonian(m.Gamma, V))
    single = [e for i, e in enumerate(E)
              if (i == 0 or E[i] - E[i - 1] > tol) and (i == len(E) - 1 or E[i + 1] - E[i] > tol)]
    single = np.array(single)
    two = single[np.argsort(np.abs(single))[:2]]
    return abs(two[1] - two[0])


def ipr(rho):
    return np.mean(rho ** 2) / np.mean(rho) ** 2


def bands_both_valleys(m, V, npts, ewin, phase=None):
    """Bands along Gamma-K-M-K'-Gamma for valleys K and K' with layer polarization and IPR."""
    P, x, ticks = m.path(npts)
    out = []
    for valley, pts in ((+1, P), (-1, 2 * m.Gamma - P)):
        for xi, p in zip(x, pts):
            E, Vv = np.linalg.eigh(m.hamiltonian(p, V))
            sel = np.where(np.abs(E) < ewin)[0]
            lw = m.layer_weights(Vv[:, sel])
            for j, n in enumerate(sel):
                xi_ipr = ipr(m.density(Vv[:, n], phase)) if phase is not None else np.nan
                out.append((xi, E[n], valley, lw[0, j] - lw[2, j], xi_ipr))
    return np.array(out), ticks


def ldos_map(m, V, omega, eta, nk, phase, shape):
    b1, b2 = m.q[1] - m.q[0], m.q[2] - m.q[0]
    rho = np.zeros(phase.shape[1])
    for s in (np.arange(nk) + 0.5) / nk:
        for u in (np.arange(nk) + 0.5) / nk:
            E, Vv = np.linalg.eigh(m.hamiltonian(m.Gamma + s * b1 + u * b2, V))
            for n in np.where(np.abs(E - omega) < 5 * eta)[0]:     # Gaussian: no long tails
                g = np.exp(-0.5 * ((E[n] - omega) / eta) ** 2) / (np.sqrt(2 * np.pi) * eta)
                rho += g * m.density(Vv[:, n], phase)
    return (2 * rho / nk ** 2).reshape(shape)       # x2: valley K' gives the same density


def label_path(ax, ticks):
    ax.set_xticks(ticks)
    ax.set_xticklabels(["Γ", "K", "M", "K'", "Γ"])
    for t in ticks[1:-1]:
        ax.axvline(t, color="0.85", lw=0.5, zorder=0)
    ax.set_xlim(ticks[0], ticks[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theta", type=float, default=1.6)
    ap.add_argument("--w1", type=float, default=0.110, help="interlayer tunnelling (eV)")
    ap.add_argument("--w0-ratio", type=float, default=1.0)
    ap.add_argument("--t", type=float, default=3.0, help="intralayer hopping (eV), sets v_F")
    ap.add_argument("--tperp", type=float, default=0.45, help="energy unit t_perp (eV)")
    ap.add_argument("--bias", type=float, default=0.6, help="bias for Figs 1d, 2 (units of t_perp)")
    ap.add_argument("--npts", type=int, default=200)
    ap.add_argument("--nk", type=int, default=18)
    ap.add_argument("--out", default="ttg")
    args = ap.parse_args()

    tp = args.tperp
    m = TTG(args.theta, w1=args.w1, w0_ratio=args.w0_ratio, t=args.t)
    V = args.bias * tp
    print(f"theta={args.theta} deg, hbar v_F={m.hv:.2f} eV A, w1={args.w1} eV, w0/w1={args.w0_ratio}, "
          f"basis dim={m.dim}, bias={args.bias} t_perp = {1e3*V:.0f} meV")

    # ------------------------------------------------------------------ Fig. 1
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    d0, ticks = bands_both_valleys(m, 0.0, args.npts, 0.6 * tp)
    ax[0].scatter(d0[:, 0], d0[:, 1] / tp, s=1.5, c="k")
    ax[0].set_title(f"(c) V = 0,  θ = {args.theta}°")
    d1, _ = bands_both_valleys(m, V, args.npts, 0.6 * tp)
    sc = ax[1].scatter(d1[:, 0], d1[:, 1] / tp, s=1.5, c=d1[:, 2], cmap="bwr_r", vmin=-1, vmax=1)
    fig.colorbar(sc, ax=ax[1], ticks=[-1, 1], label="valley V_z")
    ax[1].set_title(f"(d) V = {args.bias} t⊥")
    for a in ax[:2]:
        label_path(a, ticks)
        a.set_ylim(-0.5, 0.5)
        a.set_ylabel("Energy [t⊥]")
    Vs = np.linspace(0, 1, 201)
    W = np.array([w_gamma(m, v * tp) for v in Vs])
    ax[2].plot(Vs, W / W[0], "k")
    ax[2].set_xlabel("Interlayer bias [t⊥]")
    ax[2].set_ylabel("W_Γ / W_Γ⁽⁰⁾")
    ax[2].set_xlim(0, 1)
    ax[2].set_ylim(0, max(1.3, 1.05 * (W / W[0]).max()) if (W / W[0]).max() < 3 else 3)
    ax[2].set_title(f"(e) flat-band splitting at Γ,  W_Γ⁽⁰⁾ = {1e3*W[0]:.0f} meV")
    i = np.argmin(W)
    print(f"Fig1e: W_Gamma(0) = {1e3*W[0]:.1f} meV; minimum W/W0 = {W[i]/W[0]:.3f} at V = {Vs[i]:.3f} t_perp")
    for v in (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        j = np.argmin(abs(Vs - v))
        print(f"   V={v:.1f} t_perp  W/W0={W[j]/W[0]:.3f}")
    fig.suptitle("TTG continuum model — cf. Ramires & Lado PRL 127, 026401, Fig. 1(c–e)")
    fig.tight_layout()
    fig.savefig(f"{args.out}_fig1.png", dpi=150)
    print(f"wrote {args.out}_fig1.png")

    # ------------------------------------------------------------------ Fig. 2
    phase_cell, _, _ = m.cell_phase(32)
    d2, ticks = bands_both_valleys(m, V, args.npts, 0.12 * tp, phase=phase_cell)
    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    sc = ax[0, 0].scatter(d2[:, 0], d2[:, 1] / tp, s=2, c=d2[:, 3], cmap="coolwarm_r", vmin=-1, vmax=1)
    fig.colorbar(sc, ax=ax[0, 0], label="layer polarization L = P_top − P_bottom")
    ax[0, 0].set_title(f"(a) V = {args.bias} t⊥, layer polarization")
    sc = ax[0, 1].scatter(d2[:, 0], d2[:, 1] / tp, s=2, c=d2[:, 4], cmap="cool")
    fig.colorbar(sc, ax=ax[0, 1], label="IPR Ξ = ⟨ρ²⟩/⟨ρ⟩² (1 = uniform)")
    ax[0, 1].set_title("(b) localization in the moiré cell")
    for a in ax[0]:
        label_path(a, ticks)
        a.set_ylim(-0.1, 0.1)
        a.set_ylabel("Energy [t⊥]")

    phase_map, X, Y = m.cell_phase(110, ncell=1.6, centered=True)
    eta = 0.004 * tp
    # flat-band energy: median of the most localized states in the window
    flat = d2[d2[:, 4] > np.percentile(d2[:, 4], 90)]
    w_flat = float(np.median(flat[:, 1]))
    # paper: flat modes at omega = 0, dispersive at 0.03 t_perp -> measure from our flat-band energy
    for a, omega, lab in ((ax[1, 0], w_flat, "(c) flat"), (ax[1, 1], w_flat + 0.03 * tp, "(d) dispersive")):
        L = ldos_map(m, V, omega, eta, args.nk, phase_map, X.shape)
        im = a.pcolormesh(X / 10, Y / 10, L / L.max(), cmap="inferno", shading="auto", vmin=0)
        a.set_aspect("equal")
        a.set_title(f"{lab}: LDOS at ω = {omega/tp:+.3f} t⊥\nAA max/min = {L.max()/max(L.min(),1e-12):.1f}")
        a.set_xlabel("x (nm)")
        a.set_ylabel("y (nm)")
        fig.colorbar(im, ax=a, label="LDOS / max")
        print(f"Fig2: {lab} at omega={omega/tp:+.3f} t_perp: LDOS max/min = {L.max()/max(L.min(),1e-12):.1f}")
    fig.suptitle("TTG continuum model — cf. Ramires & Lado PRL 127, 026401, Fig. 2")
    fig.tight_layout()
    fig.savefig(f"{args.out}_fig2.png", dpi=150)
    print(f"wrote {args.out}_fig2.png")


if __name__ == "__main__":
    main()
