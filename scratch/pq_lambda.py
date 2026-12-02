import numpy as np, scipy.sparse.linalg as sla, sys
from pyqula import specialgeometry, specialhopping
tp=0.15
g = specialgeometry.twisted_multilayer(m0=20, rot=[1,0,1])
for lam in [float(x) for x in sys.argv[1:]]:
    h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
            mgenerator=specialhopping.twisted_matrix(ti=tp, lambi=lam))
    hk = h.get_hk_gen()
    eM = np.sort(sla.eigsh(hk(np.array([0.5,0,0])).tocsc(),k=16,sigma=1e-5,which="LM",return_eigenvectors=False))/tp
    eG = np.sort(sla.eigsh(hk(np.zeros(3)).tocsc(),k=16,sigma=1e-5,which="LM",return_eigenvectors=False))/tp
    print(f"lambda={lam}: M: {np.round(eM,3)}\n            G: {np.round(eG,4)}", flush=True)
