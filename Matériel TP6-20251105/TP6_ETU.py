import numpy as np
from matplotlib import pyplot as plt
import cvxopt
from cvxopt import matrix
from sklearn import svm
#%%

def aff_donnees(X,y,bornex,borney,s):
    plt.scatter(X[:, 0], X[:, 1], c=y, s=s, cmap='winter');

    plt.xlim(bornex);
    plt.ylim(borney);





def aff_frontiere(X,y,bornex,borney,model):
    aff_donnees(X,y,bornex,borney,50)
    xx, yy = np.meshgrid(np.linspace(bornex[0], bornex[1],50), np.linspace(borney[0], borney[1],50))
    xy = np.concatenate((np.reshape(xx,(xx.shape[0]*xx.shape[1],1)),np.reshape(yy,(yy.shape[0]*yy.shape[1],1))),axis=1)
    P = model.predict(xy)
    aff_donnees(xy,P,bornex,borney,1) 

def affichePlan(w, b, bornex):
    x = np.linspace(bornex[0], bornex[1], 50)
    y = -(w[0] * x + b) / w[1]
    plt.plot(x, y, 'r-', linewidth=2)




def ResoudPrimal(X, y):
    n_samples, n_features = X.shape
    
    
    P = np.zeros((n_features + 1, n_features + 1))
    P[:n_features, :n_features] = np.eye(n_features)  # penalite seulement sur w, pas b
    
    q = np.zeros((n_features + 1, 1))
    # contraintes
    G = np.zeros((n_samples, n_features + 1))
    for i in range(n_samples):
        G[i, :n_features] = -y[i] * X[i]
        G[i, n_features] = -y[i]
    h = -np.ones((n_samples, 1))
    
    # conversion en matrice cvxopt
    P = matrix(P, tc='d')
    q = matrix(q, tc='d')
    G = matrix(G, tc='d')
    h = matrix(h, tc='d')
    
    
    sol = cvxopt.solvers.qp(P, q, G, h)
    z = np.array(sol['x'])
    
    w = z[:n_features].flatten()
    b = z[-1][0]
    
    return w, b

X = np.array([[0, 0],
              [2, 2],
              [2, 0],
              [3, 0],
              [2.1, 2.5]])
y = np.array([-1, -1, 1, 1,1])


bornex = [min(X[:,0]) - 1, max(X[:,0]) + 1]
borney = [min(X[:,1]) - 1, max(X[:,1]) + 1]
w = np.array([1, 0.1])
b = -1

plt.figure(figsize=(6,6))
aff_donnees(X, y, bornex, borney, 50)
affichePlan(w, b, bornex)

plt.show()

#%
w, b = ResoudPrimal(X, y)
print("w =", w)
print("b =", b)

# Affichage
plt.figure(figsize=(6,6))
aff_donnees(X, y, bornex, borney, 50)
affichePlan(w, b, bornex)
plt.title("SVM linéaire - Primal (cvxopt)")
plt.show()

#%%
#EXO 3 


# on a tester les differents points et mit les graphque dans le compte rendu
X = np.array([[0, 0], [2, 2], [2, 0], [3, 0],[1.5, 2.5]])
y = np.array([-1, -1, 1, 1,1])
bornex = [min(X[:,0]) - 1, max(X[:,0]) + 1]
borney = [min(X[:,1]) - 1, max(X[:,1]) + 1]



model_C1 = svm.SVC(kernel='linear', C=1.0) # 
model_C1.fit(X, y) 
w_C1 = model_C1.coef_[0] 
b_C1 = model_C1.intercept_[0] 

print("--- Données initiales (C=1.0) ---")
print("w =", w_C1)
print("b =", b_C1)

# hyperplan seul
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
aff_donnees(X, y, bornex, borney, 50)
affichePlan(w_C1, b_C1, bornex)

# aff_frontiere / régions de décision
plt.subplot(1, 2, 2)
aff_frontiere(X, y, bornex, borney, model_C1) 
plt.show()

#%%

# Exo 4 

# 1. Chargement des données 
f = np.load('TP6.npz', allow_pickle=True) # 
X_k = f['arr_0'] # 
y_k = f['arr_1'] # 

# Bornes d'affichage pour ce nouveau dataset
bornex_k = [min(X_k[:,0]) - 1, max(X_k[:,0]) + 1]
borney_k = [min(X_k[:,1]) - 1, max(X_k[:,1]) + 1]

# Affichage initial des données
plt.figure(figsize=(6, 5))
aff_donnees(X_k, y_k, bornex_k, borney_k, 50)

plt.show()

#%%
# diff noyaux 

#  linéaire 
model_linear = svm.SVC(kernel='linear')
model_linear.fit(X_k, y_k)

#  RBF 
model_rbf = svm.SVC(kernel='rbf') # C et gamma par défaut
model_rbf.fit(X_k, y_k)

#  Polynomial 
model_poly = svm.SVC(kernel='poly', degree=3) # Degré 3 par défaut
model_poly.fit(X_k, y_k)


plt.figure(figsize=(15, 5))

#Linéaire
plt.subplot(1, 3, 1)
aff_frontiere(X_k, y_k, bornex_k, borney_k, model_linear)


#RBF
plt.subplot(1, 3, 2)
aff_frontiere(X_k, y_k, bornex_k, borney_k, model_rbf)


#Polynomiale
plt.subplot(1, 3, 3)
aff_frontiere(X_k, y_k, bornex_k, borney_k, model_poly)
plt.show()
#%%
#RBF donnes initiale
model_rbf_init = svm.SVC(kernel='rbf')
model_rbf_init.fit(X, y)
plt.figure(figsize=(6, 5))
aff_frontiere(X, y, bornex, borney, model_rbf_init)# j ai changer x ety pour les retourner avec intinial puis retourner en d autre points 
plt.show()
