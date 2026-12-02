import time, numpy as np, scipy.sparse.linalg as sla, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pyqula import specialgeometry, specialhopping
tp=0.15
g = specialgeometry.twisted_multilayer(m0=20, rot=[1,0,1])
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,V in zip(axs,[0.0,0.6]):
    h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=False,
            mgenerator=specialhopping.twisted_matrix(ti=tp, lambi=8.0))
    h.add_onsite(lambda r: 0.5*V*tp*r[2]/3.0)
    hk=h.get_hk_gen()
    K=np.array([2/3,1/3]); M=np.array([0.5,0.]); Kp=2*M-K; G=np.zeros(2)
    nodes=[G,K,M,Kp,G]; B=2*np.pi*np.linalg.inv(np.array([g.a1[:2],g.a2[:2]])).T
    xs=[];es=[];x0=0
    for i in range(4):
        L=np.linalg.norm((nodes[i+1]-nodes[i])@B); n=max(4,int(50*L/np.linalg.norm(K@B)))
        for s in np.linspace(0,1,n,endpoint=False):
            k=nodes[i]+s*(nodes[i+1]-nodes[i])
            e=sla.eigsh(hk(np.r_[k,0]).tocsc(),k=20,sigma=1e-4,which="LM",return_eigenvectors=False)
            xs+= [x0+s*L]*len(e); es+=list(e)
        x0+=L
    ax.scatter(xs,np.array(es)/tp,s=2,c="k"); ax.set_ylim(-0.5,0.5); ax.set_title(f"V={V} t⊥")
fig.savefig("scratch/pq_bands.png",dpi=90)
