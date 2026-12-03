"""Schematic for docs/moire_study.tex: (a) real-space moire pattern of two twisted honeycomb lattices,
(b) the two layers' Brillouin zones, their K points K1, K2 and the moire Brillouin zone.

Usage (from the repository root):  .venv/bin/python docs/make_moire_schematic.py  -> docs/moire_schematic.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = 1.0                                     # graphene lattice constant (2.46 A)
A1, A2 = np.array([1.0, 0.0]) * a, np.array([0.5, np.sqrt(3) / 2]) * a
BASIS = [np.zeros(2), (A1 + A2) / 3]


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def honeycomb(theta, R):
    n = int(R / a) + 3
    i, j = np.meshgrid(np.arange(-2 * n, 2 * n + 1), np.arange(-2 * n, 2 * n + 1))
    cells = i.ravel()[:, None] * A1 + j.ravel()[:, None] * A2
    pts = np.concatenate([cells + b for b in BASIS])
    pts = pts @ rot(theta).T
    return pts[(np.abs(pts[:, 0]) < R) & (np.abs(pts[:, 1]) < R)]


fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))

# ---- (a) real space
th = np.deg2rad(7.0)
L = a / (2 * np.sin(th / 2))
R = 1.25 * L
p1, p2 = honeycomb(-th / 2, R), honeycomb(+th / 2, R)
ax[0].scatter(*p1.T, s=4, c="C0", lw=0)
ax[0].scatter(*p2.T, s=4, c="C3", lw=0)
# AA sites form a triangular lattice with period L (rotated by 90 deg relative to the atomic lattice)
Minv = np.linalg.inv(rot(-th / 2).T - rot(th / 2).T)   # AA where both layers have a lattice site
LM1, LM2 = Minv @ A1, Minv @ A2
for m in range(-2, 3):
    for n in range(-2, 3):
        c = m * LM1 + n * LM2
        if np.all(np.abs(c) < R * 0.98):
            ax[0].add_patch(plt.Circle(c, 0.22 * L, fill=False, ec="k", lw=1.2))
ax[0].annotate("", xy=LM1, xytext=(0, 0), arrowprops=dict(arrowstyle="<->", lw=1.3))
ax[0].text(*(0.5 * LM1 + 0.08 * L * np.array([-LM1[1], LM1[0]]) / L), r"$L_M$", fontsize=13,
           bbox=dict(fc="w", ec="none", alpha=0.8))
ax[0].text(0.0, -0.32 * L, "AA", fontsize=11, ha="center", bbox=dict(fc="w", ec="none", alpha=0.8))
for v in ((LM1 + LM2) / 3, 2 * (LM1 + LM2) / 3):
    ax[0].plot(*v, "kx", ms=7)
ax[0].text(*((LM1 + LM2) / 3 + np.array([0.06, 0.04]) * L), "AB", fontsize=11, bbox=dict(fc="w", ec="none", alpha=0.8))
ax[0].text(*(2 * (LM1 + LM2) / 3 + np.array([0.06, 0.04]) * L), "BA", fontsize=11, bbox=dict(fc="w", ec="none", alpha=0.8))
ax[0].set_xlim(-R, R)
ax[0].set_ylim(-R, R)
ax[0].set_aspect("equal")
ax[0].set_xticks([]); ax[0].set_yticks([])
ax[0].set_title(r"(a) two honeycomb layers twisted by $\theta=7^\circ$: moiré period $L_M=a/[2\sin(\theta/2)]$",
                fontsize=10)

# ---- (b) reciprocal space
thb = np.deg2rad(10.0)                      # larger angle so the construction is visible
Kmag = 4 * np.pi / (3 * a)
for t, col, lab in ((-thb / 2, "C0", "layer 1"), (thb / 2, "C3", "layer 2")):
    ang = np.deg2rad(np.arange(0, 360, 60)) + t
    hexv = Kmag * np.c_[np.cos(ang), np.sin(ang)]
    ax[1].fill(*hexv.T, fill=False, ec=col, lw=1.5, label=lab)
K1 = Kmag * np.array([np.cos(-thb / 2), np.sin(-thb / 2)])
K2 = Kmag * np.array([np.cos(thb / 2), np.sin(thb / 2)])
kth = np.linalg.norm(K2 - K1)
mid = 0.5 * (K1 + K2)
cen = mid - np.sqrt(3) / 2 * kth * np.array([1.0, 0.0])
ang = np.deg2rad(30 + 60 * np.arange(6))
mbz = cen + kth * np.c_[np.cos(ang), np.sin(ang)]
ax[1].fill(*mbz.T, color="0.85", ec="k", lw=1.2, label="moiré BZ")
ax[1].plot(*K1, "o", c="C0"); ax[1].plot(*K2, "o", c="C3")
ax[1].text(K1[0] + 0.08, K1[1] - 0.1, r"$K_1$", fontsize=12)
ax[1].text(K2[0] + 0.08, K2[1] + 0.02, r"$K_2$", fontsize=12)
ax[1].plot(*cen, "k.", ms=4)
ax[1].text(cen[0] - 0.12, cen[1] - 0.18, r"$\Gamma_M$", fontsize=11)
ax[1].annotate("", xy=K2, xytext=K1, arrowprops=dict(arrowstyle="<->", lw=1))
ax[1].text(K1[0] + 0.25, mid[1] - 0.03, r"$k_\theta$", fontsize=12)
ax[1].plot(0, 0, "k+", ms=8)
ax[1].text(0.05, 0.05, r"$\Gamma$", fontsize=11)
ax[1].set_aspect("equal")
ax[1].set_xticks([]); ax[1].set_yticks([])
ax[1].legend(loc="upper left", fontsize=9)
ax[1].set_title(r"(b) Brillouin zones ($\theta=10^\circ$ for visibility): $k_\theta = 2|K|\sin(\theta/2)$",
                fontsize=10)
fig.tight_layout()
fig.savefig("docs/moire_schematic.png", dpi=170)
print("wrote docs/moire_schematic.png")
