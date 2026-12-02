"""Real-space density of the two central (flat) bands of twisted bilayer graphene.

rho(r) = sum_{k in moire BZ} sum_{n in central bands} sum_{layer, sublattice}
         | sum_G c_{n,k}(layer, sublattice, G) exp(i G.r) |^2
(The common phase exp(i(k - K_l).r) drops out of |.|^2, and atomic-scale
oscillations are removed: this is the moire-scale envelope density.)

In the model's gauge the interlayer coupling at r = 0 is T(0) = 3 w0 * 1, i.e.
pure AA stacking; AB / BA sit at (a1 + a2)/3 and 2(a1 + a2)/3.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from tbg_arpes import TBG


def central_band_density(tbg, nk, X, Y):
    b1, b2 = tbg.q[1] - tbg.q[0], tbg.q[2] - tbg.q[0]
    phase = np.exp(1j * (np.outer(tbg.G[:, 0], X.ravel()) + np.outer(tbg.G[:, 1], Y.ravel())))
    rho = np.zeros(X.size)
    n = tbg.dim // 2
    for s in np.arange(nk) / nk:
        for u in np.arange(nk) / nk:
            _, V = np.linalg.eigh(tbg.hamiltonian(tbg.K[0] + s * b1 + u * b2))
            for band in (n - 1, n):
                c = V[:, band].reshape(2, tbg.ng, 2)            # layer, G, sublattice
                for l in range(2):
                    for sub in range(2):
                        rho += np.abs(c[l, :, sub] @ phase) ** 2
    rho /= rho.mean()
    return rho.reshape(X.shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--angles", type=float, nargs="+", default=[3.0, 1.5, 1.05])
    ap.add_argument("--w0-ratio", type=float, default=0.8)
    ap.add_argument("--nk", type=int, default=12)
    ap.add_argument("--npix", type=int, default=160)
    ap.add_argument("--out", default="tbg_flatband_density.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, len(args.angles), figsize=(4.6 * len(args.angles), 4.4), squeeze=False)
    results = []
    for ax, th in zip(axes[0], args.angles):
        tbg = TBG(th, w0_ratio=args.w0_ratio)
        b1, b2 = tbg.q[1] - tbg.q[0], tbg.q[2] - tbg.q[0]
        A = 2 * np.pi * np.linalg.inv(np.array([b1, b2])).T   # rows: moire lattice vectors a1, a2
        a1, a2 = A[0], A[1]
        LM = np.linalg.norm(a1)
        x = np.linspace(-1.6, 1.6, args.npix) * LM
        X, Y = np.meshgrid(x, x)
        rho = central_band_density(tbg, args.nk, X, Y)
        results.append((th, rho))

        im = ax.pcolormesh(X / 10, Y / 10, rho, shading="auto", cmap="inferno", vmin=0)
        fig.colorbar(im, ax=ax, fraction=0.046, label="ρ / ⟨ρ⟩")
        # mark stacking regions in a few cells
        for i in range(-2, 3):
            for j in range(-2, 3):
                R = i * a1 + j * a2
                for off, mk, lab in ((0, "o", "AA"), ((a1 + a2) / 3, "^", "AB"), (2 * (a1 + a2) / 3, "v", "BA")):
                    P = R + off
                    if np.all(np.abs(P) < 1.6 * LM):
                        ax.plot(P[0] / 10, P[1] / 10, mk, mfc="none", mec="c", ms=6, mew=0.8,
                                label=lab if (i, j) == (0, 0) else None)
        ax.set_aspect("equal")
        ax.set_title(f"θ = {th:g}°,  L_M = {LM/10:.1f} nm\nAA peak / mean = {rho.max():.1f}")
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")
    axes[0][0].legend(loc="upper right", fontsize=8, framealpha=0.6)
    fig.suptitle(f"Density of the two central bands (summed over moiré BZ), w₀/w₁ = {args.w0_ratio}")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")
    for th, rho in results:
        print(f"theta={th:5.2f}  peak/mean={rho.max():5.2f}  min/mean={rho.min():5.3f}")


if __name__ == "__main__":
    main()
