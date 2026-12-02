"""Mirror-symmetric twisted trilayer graphene (TTG) with interlayer bias, continuum model.

Geometry as in Ramires & Lado, PRL 127, 026401 (2021): top and bottom layers aligned,
middle layer twisted by theta.  Layer order in the basis: (top, middle, bottom), each
with moire reciprocal vectors G and 2 sublattices; all at absolute momentum seed + G.

  H = [[D_out + V/2,  X^dag,  0          ],
       [X,            D_mid,  X          ],
       [0,            X^dag,  D_out - V/2]]

with D the layer Dirac blocks and X the middle->outer tunnelling block of the TBG model.
Bias V/(2d) z_i with z = +d, 0, -d  ->  +V/2, 0, -V/2.

Mirror symmetry (V = 0): (top +/- bottom)/sqrt(2) decouple into a TBG with tunnelling
sqrt(2) w and a bare Dirac cone; the bias couples the two sectors.
Single valley (K).  Valley K' bands follow from time reversal: E_K'(Gamma + d) = E_K(Gamma - d).
"""

import numpy as np

from tbg_arpes import TBG

A_CC = 1.42                     # carbon-carbon distance (Angstrom)


class TTG:
    def __init__(self, theta_deg, w1=0.120, w0_ratio=1.0, t=3.0, gcut=5.5):
        self.hv = 1.5 * t * A_CC                         # hbar v_F from nearest-neighbour t
        self.tbg = TBG(theta_deg, w1=w1, w0_ratio=w0_ratio, gcut=gcut, hv=self.hv)
        b = self.tbg
        self.ng = b.ng
        self.dim = 6 * b.ng
        n2 = 2 * b.ng
        self.X = b.Hint[:n2, n2:].conj().T               # outer <- middle coupling block (outer rows)
        # TBG: layer 0 rotated -theta/2 (= middle here), layer 1 rotated +theta/2 (= outer)
        self.K_mid, self.K_out = b.K
        self.q = b.q
        self.ktheta = b.ktheta
        self.G = b.G
        self.g0 = b.g0
        # high-symmetry points of the moire BZ (absolute momenta)
        self.Kpt = self.K_mid                            # moire K
        self.Kp = self.K_out                             # moire K'
        self.M = 0.5 * (self.K_mid + self.K_out)
        self.Gamma = self.K_mid - self.q[1]

    def hamiltonian(self, seed, V=0.0):
        n2 = 2 * self.ng
        H0 = self.tbg.hamiltonian(seed)
        D_mid, D_out = H0[:n2, :n2], H0[n2:, n2:]
        Dout_kin = D_out - self.tbg.Hint[n2:, n2:]       # (Hint has no diagonal blocks; keep explicit)
        Dmid_kin = D_mid - self.tbg.Hint[:n2, :n2]
        H = np.zeros((3 * n2, 3 * n2), complex)
        I = np.eye(n2)
        H[:n2, :n2] = Dout_kin + 0.5 * V * I             # top
        H[n2:2 * n2, n2:2 * n2] = Dmid_kin               # middle
        H[2 * n2:, 2 * n2:] = Dout_kin - 0.5 * V * I     # bottom
        H[:n2, n2:2 * n2] = self.X                       # top <- middle
        H[2 * n2:, n2:2 * n2] = self.X                   # bottom <- middle
        H[n2:2 * n2, :n2] = self.X.conj().T
        H[n2:2 * n2, 2 * n2:] = self.X.conj().T
        return H

    def layer_weights(self, V):
        """|psi|^2 per layer for columns of V: returns (3, nstates)."""
        n2 = 2 * self.ng
        return np.array([np.sum(np.abs(V[l * n2:(l + 1) * n2]) ** 2, axis=0) for l in range(3)])

    def path(self, npts=240):
        """Gamma -> K -> M -> K' -> Gamma with points proportional to segment length."""
        nodes = [self.Gamma, self.Kpt, self.M, self.Kp, self.Gamma]
        seglen = [np.linalg.norm(nodes[i + 1] - nodes[i]) for i in range(4)]
        total = sum(seglen)
        pts, x, ticks, x0 = [], [], [0.0], 0.0
        for i in range(4):
            n = max(2, int(round(npts * seglen[i] / total)))
            for s in np.linspace(0, 1, n, endpoint=(i == 3)):
                pts.append(nodes[i] + s * (nodes[i + 1] - nodes[i]))
                x.append(x0 + s * seglen[i])
            x0 += seglen[i]
            ticks.append(x0)
        return np.array(pts), np.array(x) / self.ktheta, np.array(ticks) / self.ktheta

    def cell_phase(self, npix=48, ncell=1.0, centered=False):
        b1, b2 = self.q[1] - self.q[0], self.q[2] - self.q[0]
        A = 2 * np.pi * np.linalg.inv(np.array([b1, b2])).T
        if centered:
            L = np.linalg.norm(A[0])
            x = np.linspace(-ncell, ncell, npix) * L
            X, Y = np.meshgrid(x, x)
            R = np.column_stack([X.ravel(), Y.ravel()])
            return np.exp(1j * (R @ self.G.T)).T, X, Y
        s = np.arange(npix) / npix
        S, U = np.meshgrid(s, s)
        R = np.outer(S.ravel(), A[0]) + np.outer(U.ravel(), A[1])
        return np.exp(1j * (R @ self.G.T)).T, None, None

    def density(self, vec, phase):
        c = vec.reshape(3, self.ng, 2)
        return sum(np.abs(c[l, :, s] @ phase) ** 2 for l in range(3) for s in range(2))
