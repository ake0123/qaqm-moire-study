import time, numpy as np, scipy.sparse.linalg as sla
from pyqula import specialgeometry, specialhopping
t0=time.time()
g = specialgeometry.twisted_multilayer(m0=20, rot=[1,0,1])
print("sites", len(g.r), "z layers", np.unique(np.round(g.z,3)), "a1", g.a1, "a2", g.a2, f"{time.time()-t0:.1f}s")
t0=time.time()
h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
        mgenerator=specialhopping.twisted_matrix(ti=0.15, lambi=8.0))
print("H built", f"{time.time()-t0:.1f}s")
hk = h.get_hk_gen()
B = 2*np.pi*np.linalg.inv(np.array([g.a1[:2], g.a2[:2]])).T
ang = np.degrees(np.arccos(B[0]@B[1]/np.linalg.norm(B[0])/np.linalg.norm(B[1])))
print("angle between b1,b2", ang)
K = np.array([1/3,1/3]) if ang < 90 else np.array([2/3,1/3])
for name,k in [("G",[0,0]),("K",K),("M",[0.5,0])]:
    t0=time.time()
    e = sla.eigsh(hk(np.r_[k,0]).tocsc(), k=12, sigma=1e-4, which="LM", return_eigenvectors=False)
    print(name, np.round(np.sort(e)/0.15,4), f"{time.time()-t0:.1f}s")
