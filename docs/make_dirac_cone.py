"""Graphene nearest-neighbour bands: (a) along Gamma-K-M-Gamma, (b) 3D view of the Dirac cone at K.

Usage (from the repository root):  .venv/bin/python docs/make_dirac_cone.py  -> docs/dirac_cone.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = 2.8                                   # eV
acc = 1.42                                # A
d = acc * np.array([[0, 1], [np.sqrt(3) / 2, -0.5], [-np.sqrt(3) / 2, -0.5]])   # A -> B neighbours
a = np.sqrt(3) * acc


def energy(kx, ky):
    f = sum(np.exp(1j * (kx * dx + ky * dy)) for dx, dy in d)
    return t * np.abs(f)


K = np.array([4 * np.pi / (3 * a), 0.0])
M = np.array([np.pi / a, np.pi / (np.sqrt(3) * a)])
G = np.zeros(2)
nodes = [G, K, M, G]
ks, xs, ticks, x0 = [], [], [0.0], 0.0
for i in range(3):
    L = np.linalg.norm(nodes[i + 1] - nodes[i])
    for s in np.linspace(0, 1, 200, endpoint=(i == 2)):
        ks.append(nodes[i] + s * (nodes[i + 1] - nodes[i]))
        xs.append(x0 + s * L)
    x0 += L
    ticks.append(x0)
ks = np.array(ks)
E = energy(ks[:, 0], ks[:, 1])

fig = plt.figure(figsize=(11, 4.4))
ax = fig.add_subplot(1, 2, 1)
ax.plot(xs, E, "C3")
ax.plot(xs, -E, "C0")
ax.axhline(0, color="0.6", lw=0.6)
ax.set_xticks(ticks)
ax.set_xticklabels(["Γ", "K", "M", "Γ"])
for x in ticks[1:-1]:
    ax.axvline(x, color="0.85", lw=0.6)
ax.set_xlim(ticks[0], ticks[-1])
ax.set_ylabel("E (eV)")
ax.set_title(f"(a) graphene π bands, t = {t} eV: bands touch at K (E = 0)", fontsize=10)

ax3 = fig.add_subplot(1, 2, 2, projection="3d")
q = np.linspace(-0.35, 0.35, 60)
QX, QY = np.meshgrid(q, q)
Ec = energy(K[0] + QX, K[1] + QY)
mask = np.sqrt(QX ** 2 + QY ** 2) > 0.35
Ec = np.where(mask, np.nan, Ec)
ax3.plot_surface(QX, QY, Ec, cmap="Reds", lw=0, alpha=0.9, vmin=-1, vmax=2)
ax3.plot_surface(QX, QY, -Ec, cmap="Blues_r", lw=0, alpha=0.9, vmin=-2, vmax=1)
ax3.set_xlabel(r"$q_x$ (Å$^{-1}$)")
ax3.set_ylabel(r"$q_y$ (Å$^{-1}$)")
ax3.set_zlabel("E (eV)")
ax3.view_init(elev=14, azim=-60)
ax3.set_xticks([-0.3, 0, 0.3]); ax3.set_yticks([-0.3, 0, 0.3]); ax3.set_zticks([-2, 0, 2])
ax3.set_title(r"(b) near K: double cone $E=\pm\hbar v_F|\mathbf{q}|$", fontsize=10)
fig.tight_layout()
fig.savefig("docs/dirac_cone.png", dpi=170)
print("wrote docs/dirac_cone.png")
