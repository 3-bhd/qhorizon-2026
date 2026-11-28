import time, numpy as np, pennylane as qml
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
X,y=load_breast_cancer(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.3,stratify=y,random_state=0)
n=4
p=PCA(n).fit(StandardScaler().fit(Xtr).transform(Xtr))
s=StandardScaler().fit(Xtr); m=MinMaxScaler((0,np.pi))
Ztr=m.fit_transform(p.transform(s.transform(Xtr))); Zte=m.transform(p.transform(s.transform(Xte)))
dev=qml.device("default.qubit",wires=n)
@qml.qnode(dev)
def k(a,b):
    qml.AngleEmbedding(a,wires=range(n)); qml.adjoint(qml.AngleEmbedding)(b,wires=range(n))
    return qml.probs(wires=range(n))
t=time.time()
Ktr=np.array([[k(a,b)[0] for b in Ztr[:100]] for a in Ztr[:100]]); dt=time.time()-t
print("100x100 kernel secs",round(dt,1))
Kte=np.array([[k(a,b)[0] for b in Ztr[:100]] for a in Zte])
c=SVC(kernel="precomputed").fit(Ktr,ytr[:100]); print("quantum kernel acc",c.score(Kte,yte))
print("classical RBF acc",SVC().fit(Ztr[:100],ytr[:100]).score(Zte,yte))
