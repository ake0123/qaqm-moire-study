"""ARPES spectral function of twisted bilayer graphene vs twist angle.

Bistritzer-MacDonald continuum model (one valley, one spin):
  - each layer: Dirac Hamiltonian expanded around its own (rotated) K point
  - interlayer tunnelling: three momentum transfers q_j with matrices T_j
    T_j = w0*1 + w1*(cos(phi_j) sx + sin(phi_j) sy),  phi_j = 2*pi*j/3

ARPES measures the *unfolded* spectral function at the photoelectron momentum p:
  A(p, w) = sum_l c_l sum_n sum_sublattice |<l, p, s | n>|^2  L(w - E_n)
Tunnelling conserves absolute momentum up to graphene reciprocal vectors, so the
basis is {layer 1, layer 2} x {p + G_moire}: layer 1 at k couples to layer 2 at
k - (q_j - q1).  (q_j is the shift between *envelope* momenta measured from each
layer's own Dirac point.)  Both layers' plane waves at p are thus in one basis
and a single diagonalisation gives A(p, w).  c_2 < 1 mimics the photoelectron
escape depth suppressing the lower layer.
Photoemission matrix elements (sublattice interference / "dark corridor") and
lattice relaxation beyond w0 < w1 are neglected.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

A_LAT = 2.46                 # graphene lattice constant (Angstrom)
HV = 5.944                   # hbar * v_F (eV * Angstrom), v_F ~ 0.9e6 m/s -> magic angle ~1.05 deg
KMAG = 4 * np.pi / (3 * A_LAT)


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


class TBG:
    def __init__(self, theta_deg, w1=0.110, w0_ratio=0.8, gcut=5.5, phase_sign=1, hv=HV):
        self.hv = hv
        th = np.radians(theta_deg)
        self.theta = th
        self.th_l = (-th / 2, +th / 2)                     # layer rotation angles
        K = np.array([KMAG, 0.0])
        self.K = (rot(-th / 2) @ K, rot(th / 2) @ K)        # Dirac points of each layer
        self.q1 = self.K[1] - self.K[0]
        self.ktheta = np.linalg.norm(self.q1)
        self.q = [rot(2 * np.pi * j / 3) @ self.q1 for j in range(3)]
        b1, b2 = self.q[1] - self.q[0], self.q[2] - self.q[0]

        # moire reciprocal lattice inside |G| < gcut * ktheta
        nmax = int(np.ceil(gcut * 1.5)) + 1
        idx, G = {}, []
        for n1 in range(-nmax, nmax + 1):
            for n2 in range(-nmax, nmax + 1):
                g = n1 * b1 + n2 * b2
                if np.linalg.norm(g) < gcut * self.ktheta:
                    idx[(n1, n2)] = len(G)
                    G.append(g)
        self.G = np.array(G)
        self.ng = len(G)
        self.g0 = idx[(0, 0)]
        self.dim = 4 * self.ng                               # 2 layers x 2 sublattices

        # interlayer block (independent of k)
        T = []
        for j in range(3):
            ph = phase_sign * 2 * np.pi * j / 3
            T.append(np.array([[w0_ratio * w1, w1 * np.exp(-1j * ph)],
                               [w1 * np.exp(1j * ph), w0_ratio * w1]]))
        shift = [(0, 0), (-1, 0), (0, -1)]                   # -(q_j - q1) in (b1, b2) units
        Hint = np.zeros((self.dim, self.dim), complex)
        for (n1, n2), i in idx.items():
            for j, (d1, d2) in enumerate(shift):
                m = idx.get((n1 + d1, n2 + d2))
                if m is None:
                    continue
                r1 = slice(2 * i, 2 * i + 2)                       # layer 1 block
                r2 = slice(2 * self.ng + 2 * m, 2 * self.ng + 2 * m + 2)  # layer 2 block
                Hint[r1, r2] += T[j]
        self.Hint = Hint + Hint.conj().T

    def hamiltonian(self, seed):
        """Basis: both layers at absolute momenta seed + G."""
        H = self.Hint.copy()
        for layer, offset in ((0, 0), (1, 2 * self.ng)):
            P = seed + self.G
            qq = (P - self.K[layer]) @ rot(-self.th_l[layer]).T   # momentum in layer frame
            for i in range(self.ng):
                r = offset + 2 * i
                off = self.hv * (qq[i, 0] - 1j * qq[i, 1])
                H[r, r + 1] = off
                H[r + 1, r] = np.conj(off)
        return H

    def weights(self, p, layer2_weight):
        """Eigenvalues and ARPES weights at photoelectron momentum p (both layers)."""
        E, V = np.linalg.eigh(self.hamiltonian(p))
        r1, r2 = 2 * self.g0, 2 * self.ng + 2 * self.g0
        W = (np.abs(V[r1]) ** 2 + np.abs(V[r1 + 1]) ** 2
             + layer2_weight * (np.abs(V[r2]) ** 2 + np.abs(V[r2 + 1]) ** 2))
        return E, W


def spectral(E, W, omega, eta):
    return (W[None, :] * (eta / np.pi) / ((omega[:, None] - E[None, :]) ** 2 + eta ** 2)).sum(1)


def cut_map(tbg, omega, eta, nk, krange, layer2_weight):
    """A(k, w) on the line through K1 and K2 (perpendicular to Gamma-K)."""
    mid = 0.5 * (tbg.K[0] + tbg.K[1])
    u = tbg.q1 / tbg.ktheta
    ks = np.linspace(-krange, krange, nk)
    A = np.empty((len(omega), nk))
    for i, k in enumerate(ks):
        E, W = tbg.weights(mid + k * u, layer2_weight)
        A[:, i] = spectral(E, W, omega, eta)
    return ks, A


def auto_window(tbg):
    emax = float(np.clip(1.2 * HV * tbg.ktheta, 0.25, 1.0))
    eta = float(np.clip(0.02 * emax, 0.003, 0.02))
    return emax, eta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--angles", type=float, nargs="+", default=[5.0, 3.0, 2.0, 1.5, 1.2, 1.05])
    ap.add_argument("--w1", type=float, default=0.110, help="AB tunnelling (eV)")
    ap.add_argument("--w0-ratio", type=float, default=0.8, help="w0/w1 (relaxation), 1 = rigid BM")
    ap.add_argument("--layer2-weight", type=float, default=0.5, help="ARPES weight of lower layer")
    ap.add_argument("--nk", type=int, default=241)
    ap.add_argument("--ne", type=int, default=500)
    ap.add_argument("--sweep", type=float, nargs=3, default=[0.6, 3.0, 121],
                    metavar=("TMIN", "TMAX", "N"), help="angle sweep for EDC-at-K1 map")
    ap.add_argument("--out", default="tbg_arpes")
    args = ap.parse_args()

    # --- Figure 1: momentum cuts through K1, K2 for each angle -------------
    n = len(args.angles)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.8 * nrow), squeeze=False)
    for ax, th in zip(axes.flat, args.angles):
        tbg = TBG(th, args.w1, args.w0_ratio)
        emax, eta = auto_window(tbg)
        omega = np.linspace(-emax, emax, args.ne)
        ks, A = cut_map(tbg, omega, eta, args.nk, 1.5 * tbg.ktheta, args.layer2_weight)
        ax.pcolormesh(ks, omega, A, shading="auto", cmap="magma",
                      norm=PowerNorm(0.5, vmin=0, vmax=np.percentile(A, 99.5)))
        for x in (-tbg.ktheta / 2, tbg.ktheta / 2):
            ax.axvline(x, color="w", lw=0.5, ls=":")
        ax.set_title(f"θ = {th:g}°   (dim {tbg.dim}, η = {1e3*eta:.0f} meV)")
        ax.set_xlabel("k along K₁→K₂ (Å⁻¹)")
        ax.set_ylabel("E (eV)")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle(f"TBG ARPES A(k,ω), BM model: w₁={1e3*args.w1:.0f} meV, w₀/w₁={args.w0_ratio}, "
                 f"lower-layer weight {args.layer2_weight}")
    fig.tight_layout()
    fig.savefig(f"{args.out}_cuts.png", dpi=150)
    print(f"wrote {args.out}_cuts.png")

    # --- Figure 2: energy distribution curve at the K1-K2 midpoint vs twist angle ----------
    tmin, tmax, nt = args.sweep
    thetas = np.linspace(tmin, tmax, int(nt))
    omega = np.linspace(-0.3, 0.3, args.ne)
    eta = 0.004
    M = np.empty((len(omega), len(thetas)))
    for i, th in enumerate(thetas):
        tbg = TBG(th, args.w1, args.w0_ratio)
        E, W = tbg.weights(0.5 * (tbg.K[0] + tbg.K[1]), args.layer2_weight)
        M[:, i] = spectral(E, W, omega, eta)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.pcolormesh(thetas, omega, M, shading="auto", cmap="magma",
                  norm=PowerNorm(0.5, vmin=0, vmax=np.percentile(M, 99.5)))
    ax.set_xlabel("twist angle θ (deg)")
    ax.set_ylabel("E (eV)")
    ax.set_title("ARPES EDC at the K₁–K₂ midpoint (cone crossing)")
    fig.tight_layout()
    fig.savefig(f"{args.out}_edc_vs_theta.png", dpi=150)
    print(f"wrote {args.out}_edc_vs_theta.png")


if __name__ == "__main__":
    main()
