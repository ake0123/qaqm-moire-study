"""Inverse participation ratio of TBG Bloch states vs twist angle.

For a Bloch eigenstate psi_{n,k}, the moire-scale envelope density over one moire
cell is rho(r) = sum_{layer,sublattice} |sum_G c_G exp(iG.r)|^2.  We define
    IPR = <rho^2>_cell / <rho>_cell^2
so that IPR = 1 for a uniform state and 1/IPR is the fraction of the moire cell
the state occupies (participation fraction).  Bloch states are never localized
in the strict sense; this measures how concentrated each state is within a cell.

Averages are over a k grid in the moire BZ, for the two central bands and for
the first remote band (above the flat bands) for comparison.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from tbg_arpes import TBG


def cell_grid(tbg, npix):
    b1, b2 = tbg.q[1] - tbg.q[0], tbg.q[2] - tbg.q[0]
    A = 2 * np.pi * np.linalg.inv(np.array([b1, b2])).T
    s = np.arange(npix) / npix
    S, U = np.meshgrid(s, s)
    R = np.outer(S.ravel(), A[0]) + np.outer(U.ravel(), A[1])      # uniform in cell
    return np.exp(1j * (R @ tbg.G.T)).T                              # (ng, npts)


def ipr_of(vec, tbg, phase):
    c = vec.reshape(2, tbg.ng, 2)
    rho = sum(np.abs(c[l, :, s] @ phase) ** 2 for l in range(2) for s in range(2))
    return np.mean(rho ** 2) / np.mean(rho) ** 2


def analyse(theta, w0_ratio, nk, npix):
    tbg = TBG(theta, w0_ratio=w0_ratio)
    phase = cell_grid(tbg, npix)
    b1, b2 = tbg.q[1] - tbg.q[0], tbg.q[2] - tbg.q[0]
    n = tbg.dim // 2
    flat, remote, Ef = [], [], []
    for s in (np.arange(nk) + 0.5) / nk:          # offset grid avoids exact degeneracies
        for u in (np.arange(nk) + 0.5) / nk:
            E, V = np.linalg.eigh(tbg.hamiltonian(tbg.K[0] + s * b1 + u * b2))
            flat += [ipr_of(V[:, n - 1], tbg, phase), ipr_of(V[:, n], tbg, phase)]
            remote.append(ipr_of(V[:, n + 1], tbg, phase))
            Ef += [E[n - 1], E[n]]
    return np.mean(flat), np.mean(remote), 1e3 * (max(Ef) - min(Ef))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", type=float, nargs=3, default=[0.7, 3.0, 47], metavar=("TMIN", "TMAX", "N"))
    ap.add_argument("--w0-ratios", type=float, nargs="+", default=[1.0, 0.8, 0.0])
    ap.add_argument("--nk", type=int, default=6)
    ap.add_argument("--npix", type=int, default=48)
    ap.add_argument("--out", default="tbg_ipr.png")
    args = ap.parse_args()

    thetas = np.linspace(args.sweep[0], args.sweep[1], int(args.sweep[2]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    colors = {1.0: "C0", 0.8: "C1", 0.0: "C3"}
    with np.errstate(all="ignore"):     # spurious matmul warnings from numpy 2.0 + Accelerate
        for r in args.w0_ratios:
            res = np.array([analyse(th, r, args.nk, args.npix) for th in thetas])
            assert np.all(np.isfinite(res))
            col = colors.get(r)
            lab = {1.0: "rigid  w₀=w₁", 0.8: "relaxed w₀=0.8w₁", 0.0: "chiral  w₀=0"}.get(r, f"w₀/w₁={r}")
            ax1.plot(thetas, res[:, 0], "-", color=col, label=f"flat bands, {lab}")
            ax1.plot(thetas, res[:, 1], ":", color=col, label=f"1st remote band, {lab}")
            ax2.semilogy(thetas, res[:, 2], "-", color=col, label=lab)
            i = np.argmax(res[:, 0])
            print(f"w0/w1={r}: max flat-band IPR {res[i,0]:.2f} at theta={thetas[i]:.2f} deg "
                  f"(occupies {100/res[i,0]:.0f}% of cell); min width {res[:,2].min():.2f} meV "
                  f"at theta={thetas[np.argmin(res[:,2])]:.2f} deg")
            for th, (a, b, w) in zip(thetas[::6], res[::6]):
                print(f"   theta={th:4.2f}  IPR_flat={a:5.2f}  IPR_remote={b:5.2f}  width={w:7.1f} meV")
    ax1.axhline(1, color="k", lw=0.5)
    ax1.set_xlabel("twist angle θ (deg)")
    ax1.set_ylabel("IPR = ⟨ρ²⟩/⟨ρ⟩²  (1 = uniform)")
    ax1.set_title("Concentration within the moiré cell")
    ax1.legend(fontsize=7)
    ax2.set_xlabel("twist angle θ (deg)")
    ax2.set_ylabel("central-band width (meV)")
    ax2.set_title("Flat-band width")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
