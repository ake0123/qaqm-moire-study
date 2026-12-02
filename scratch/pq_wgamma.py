import numpy as np, scipy.sparse.linalg as sla
from pyqula import specialgeometry, specialhopping
tp=0.15
g = specialgeometry.twisted_multilayer(m0=20, rot=[1,0,1])
h0 = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
        mgenerator=specialhopping.twisted_matrix(ti=tp, lambi=8.0))
H0 = h0.get_hk_gen()(np.zeros(3)).tocsc()
z = np.array(g.z)
Vs = np.round(np.linspace(0,1,41),3)
out=[]
for V in Vs:
    from scipy.sparse import diags
    H = H0 + diags(0.5*V*tp*z/3.0)
    e = np.sort(sla.eigsh(H.tocsc(),k=24,sigma=1e-5,which="LM",return_eigenvectors=False))
    out.append(e); print(V, np.round(e/tp,4)[8:16], flush=True)
np.savez("scratch/pq_wgamma.npz",V=Vs,E=np.array(out)/tp)
