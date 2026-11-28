import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from scipy.linalg import sqrtm
X,y=load_breast_cancer(return_X_y=True)
rng=np.random.default_rng(0); idx=rng.choice(len(X),300,replace=False); X,y=X[idx],y[idx]
n=6; Z=StandardScaler().fit_transform(PCA(n).fit_transform(StandardScaler().fit_transform(X)))
Z=np.clip(Z,-3,3)*0.5  # bandwidth scaling
fm=zz_feature_map(n,reps=2)
S=np.array([Statevector(fm.assign_parameters(z)).data for z in Z])
KQ=np.abs(S.conj()@S.T)**2
KC=rbf_kernel(Z,gamma=1.0/n)
def g(KC,KQ,lam=1e-3):
    sq=np.real(sqrtm(KQ)); M=sq@np.linalg.inv(KC+lam*np.eye(len(KC)))@sq
    return np.sqrt(np.linalg.norm(M,2)), M
gcq,M=g(KC,KQ); print("g_CQ =",round(gcq,2),"(sqrt N =",round(np.sqrt(len(Z)),1),")")
print("offdiag KQ mean",round(KQ[~np.eye(len(Z),dtype=bool)].mean(),3))
def acc(K,lab):
    a=[]
    for s in range(5):
        tr,te=train_test_split(np.arange(len(lab)),test_size=0.3,stratify=lab,random_state=s)
        c=SVC(kernel="precomputed",C=10).fit(K[np.ix_(tr,tr)],lab[tr]); a.append(c.score(K[np.ix_(te,tr)],lab[te]))
    return np.mean(a),np.std(a)
print("real labels   Q %.3f±%.3f  C %.3f±%.3f"%(*acc(KQ,y),*acc(KC,y)))
w,V=np.linalg.eigh(M); v=V[:,-1]; f=np.real(sqrtm(KQ))@v
ye=(f>np.median(f)).astype(int)
print("engineered    Q %.3f±%.3f  C %.3f±%.3f"%(*acc(KQ,ye),*acc(KC,ye)))
