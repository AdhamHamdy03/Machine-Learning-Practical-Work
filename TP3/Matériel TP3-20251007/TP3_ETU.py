
import numpy as np
import matplotlib.pyplot as plt
# from fn import norm1, norm2
import os
from sklearn.model_selection import train_test_split
from scipy.stats import multivariate_normal, norm
from PIL import Image
from sklearn.metrics import confusion_matrix, accuracy_score
#%%

DATA_PATH = 'DATA/'

image_ext = ['.jpg']
images =  [os.path.join(DATA_PATH, f) for f in os.listdir(DATA_PATH) if f.endswith(".jpg")]

X_train=np.empty((0, 2))
y_train=[]
for name in images[0:-4]:
    I= Image.open(name)
    I = I.convert('YCbCr')
    I = np.array(I)
    I=np.reshape(I[:,:,1:3],[I.shape[0]*I.shape[1],2])
    X_train = np.concatenate((X_train, I), axis=0)
    fichier_png= os.path.splitext(name)[0] + ".png"
    GT = Image.open(fichier_png)
    GT = np.array(GT)
    GT=np.reshape(GT[:,:,1]/255,[GT.shape[0]*GT.shape[1]])
    y_train = np.concatenate((y_train, GT), axis=0)


X_test=np.empty((0, 2))
y_test=[]
for name in images[-4:]:
    I= Image.open(name)
    I = I.convert('YCbCr')
    I = np.array(I)
    I=np.reshape(I[:,:,1:3],[I.shape[0]*I.shape[1],2])
    X_test = np.concatenate((X_test, I), axis=0)
    fichier_png= os.path.splitext(name)[0] + ".png"
    GT = Image.open(fichier_png)
    GT = np.array(GT)
    GT=np.reshape(GT[:,:,1]/255,[GT.shape[0]*GT.shape[1]])
    y_test = np.concatenate((y_test, GT), axis=0)

X_train = X_train.astype('float64')
X_test = X_test.astype('float64')

X_train, pipo, y_train, pipo = train_test_split(X_train, y_train, train_size=1/1000, random_state=342)
X_test, pipo, y_test, pipo = train_test_split(X_test, y_test, train_size=1/1000, random_state=342)

# #############################################################################
#%%
# I.	Chargement et visualisation des données


#Pixel peau
Peau_Train = X_train[np.where(y_train==1),:]
Peau_Train = np.reshape(Peau_Train,(Peau_Train.shape[1],Peau_Train.shape[2] ))
#Pixel non peau
Nonpeau_Train = X_train[np.where(y_train==0),:]
Nonpeau_Train = np.reshape(Nonpeau_Train,(Nonpeau_Train.shape[1],Nonpeau_Train.shape[2] ))

plt.plot(Nonpeau_Train[:,0], Nonpeau_Train[:,1], '.b', label='Non peau')
plt.plot(Peau_Train[:,0], Peau_Train[:,1], '.r', label='Peau')
plt.show()

print(f"nb peau entrenement: {Peau_Train.shape[0]}")
print(f"nb non peau : {Nonpeau_Train.shape[0]}")
# il ya 2 classe peaux et non peau avec peau de 1324 d exemples et non peau de 3539 exemples 
# on a dimession de 2 pour chaque pixel on a total pixels de peau + non peau qui son X_train
print(f"Taille de X_train après échantillonnage : {X_train.shape}")

#%%
#II. Modélisation de la vraisemblance des observations par une loi normale 2D avec des dimensions décorrélées


Peau_Train = X_train[np.where(y_train == 1)]
#moyenne ecart type
m_cb = np.mean(Peau_Train[:, 0])
m_cr = np.mean(Peau_Train[:, 1])
s_cb = np.std(Peau_Train[:, 0])  
s_cr = np.std(Peau_Train[:, 1])
# dimenssion: Chacune de ces quatre variables (m_cb, m_cr, s_cb, s_cr) est un scalaire.  
print(f"m_cb = {m_cb:.2f}")
print(f"m_cr = {m_cr:.2f}")
print(f"s_cb = {s_cb:.2f}")
print(f"s_cr= {s_cr:.2f}")# scalaire 



    
#  "loi normale"
    
p1 = norm(m_cb, s_cb) 
p2 = norm(m_cr, s_cr)

# les vecteurs p_train et p_test
    
    
p_train = p1.pdf(X_train[:, 0]) * p2.pdf(X_train[:, 1])
p_test = p1.pdf(X_test[:, 0]) * p2.pdf(X_test[:, 1])

# dimenssion de ptrain
print("La dimension du vecteur p_train est :")
print(p_train.shape)


#La dimension de p(x|\text{chair}) est scalaire (1 valeur).
#Mais elle est définie dans un espace à 2 dimensions, puisque x = (C_b, C_r).

# dimension du vecteur p_train
#p_train contient une valeur de probabilité par pixel de la base d’apprentissage.
	#•	Chaque élément de p_train correspond à la densité de probabilité p(x|\text{chair}) pour un pixel x = (Cb, Cr).
	#•	C’est donc un vecteur unidimensionnel (une seule probabilité par observation).


#Il contient une valeur de vraisemblance pour chaque pixel de X_train, donc sa longueur est égale au nombre de pixels dans X_train.


#L'hypothèse cruciale est l'indépendance statistique des variables Cb et Cr. C'est cette hypothèse qui nous autorise à calculer 
#la probabilité jointe en faisant simplement le produit des probabilités individuelles : p(Cb,Cr)=p(Cb)×p(Cr).

#%%
# II.b - Évaluation du classifieur par calcul des performances
#=======================================

# --- 1. Définir un seuil de décision ---
# (à ajuster si besoin, ex: np.mean(p_train) ou np.median(p_train))
seuil = np.mean(p_train)
print(f"Seuil choisi : {seuil:.3e}")

# --- 2. Prédiction sur les données de test ---
y_pred = (p_test > seuil).astype(int)

# --- 3. Calcul des éléments de la matrice de confusion ---
TP = np.sum((y_pred == 1) & (y_test == 1))  # vrais positifs : peau bien reconnue
TN = np.sum((y_pred == 0) & (y_test == 0))  # vrais négatifs : non-peau bien reconnue
FP = np.sum((y_pred == 1) & (y_test == 0))  # faux positifs : non-peau mal classée
FN = np.sum((y_pred == 0) & (y_test == 1))  # faux négatifs : peau non reconnue

# --- 4. Calcul des métriques ---
sensibilite = TP / (TP + FN) if (TP + FN) != 0 else 0  # aussi appelée "rappel"
specificite = TN / (TN + FP) if (TN + FP) != 0 else 0
taux_bonne_reconnaissance = (TP + TN) / len(y_test)

# --- 5. Affichage des résultats ---

print(f"TP : {TP}")
print(f"TN : {TN}")
print(f"FP   : {FP}")
print(f"FN : {FN}")
print("-" * 40)
print(f"sensibi: {sensibilite:.3f}")
print(f"speci   : {specificite:.3f}")
print(f"taux de bon reconn : {taux_bonne_reconnaissance:.3f}")#une méthode simple et rapide pour 
                                                                    # obtenir un premier point de départ.

#%%
#II.C. Courbe ROC
SEUILS = np.linspace(np.min(p_train), np.max(p_train), 20)

# liste pour stockage de chaque seuil
tps_list = []  
fps_list = [] 
tns_list = [] 
t_r_list = []  #taux reconnnaissance 

# --- Étape 2 : Boucle sur les seuils ---

for seuil in SEUILS:
    # Prédire les classes en fonction du seuil actuel
    y_pred = (p_train > seuil).astype(int)

    TP = np.sum((y_pred == 1) & (y_train == 1))
    TN = np.sum((y_pred == 0) & (y_train == 0))
    FP = np.sum((y_pred == 1) & (y_train == 0))
    FN = np.sum((y_pred == 0) & (y_train == 1))
   
    #sensib
    tps = TP / (TP + FN )
    
    #taux de Faux Positifs (FPR)
    fps = FP / (FP + TN )
    
    # taux vrai  Nég
    tns = TN / (TN + FP )

    # Calculer le taux de bonne reconnaissance
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    
    # Ajouter les résultats aux listes
    tps_list.append(tps)
    fps_list.append(fps)
    tns_list.append(tns)
    t_r_list.append(accuracy)


#  tracer la courbe ROC
plt.figure(4,figsize=(8, 6))
plt.plot(fps_list, tps_list, marker='o', linestyle='--', label='Courbe ROC')
plt.plot([0, 1], [0, 1], 'r--', label='clas aleatoire') # Ligne de référence
plt.legend()
plt.grid(True)
plt.show()

#%%

# D
# Trouver le point où le taux de vrais positifs (TPR) est le plus proche
# du taux de vrais négatifs (TNR).
diff = np.abs(np.array(tps_list) - np.array(tns_list))
best_index = np.argmin(diff)
best_seuil = SEUILS[best_index]

print(f"meilleur seuil : {best_seuil:.2e}")
print(f"À ce seuil, TP = {tps_list[best_index]:.2%} , TNR={tns_list[best_index]:.2%}")
print("-" * 39)

y_pred_test = (p_test > best_seuil).astype(int)
acc_test = accuracy_score(y_test, y_pred_test)
print("test la library accuracy_score",acc_test)
# Calcul des métriques sur l'ensemble de test
TP_test = np.sum((y_pred_test == 1) & (y_test == 1))
TN_test = np.sum((y_pred_test == 0) & (y_test == 0))
FP_test = np.sum((y_pred_test == 1) & (y_test == 0))
FN_test = np.sum((y_pred_test == 0) & (y_test == 1))
acc_test = accuracy_score(y_test, y_pred_test)
# Calcul du taux de bonne classification sur l'ensemble de test
total_test = len(y_test)
bonne_classification_test = (TP_test + TN_test) / total_test

print(f"{bonne_classification_test:.2%}")
print("-" * 55)


#%%
# Moyenne et covariance

m = np.mean(Peau_Train, axis=0)
cov = np.cov(Peau_Train, rowvar=False)

p_full = multivariate_normal(mean=m, cov=cov)
p_train_full = p_full.pdf(X_train)
p_test_full = p_full.pdf(X_test)



# ROC pour modèle complet

tpr_full, fpr_full = [], []
thresholds = np.linspace(np.min(p_train), np.max(p_train), 20)
for t in thresholds:

    y_pred = (p_train_full > t).astype(int)

    cm = confusion_matrix(y_train, y_pred)

    TP, FP, FN, TN = cm[1, 1], cm[0, 1], cm[1, 0], cm[0, 0]

    tpr_full.append(TP / (TP + FN))

    fpr_full.append(FP / (FP + TN))



plt.figure(4)

plt.plot(fpr_full, tpr_full, 'r-', label='Gauss. Complet')
plt.plot(fps, tps, 'b--', label='Gauss. Indépendant')
plt.plot([0, 1], [0, 1], 'k--')

plt.legend()
plt.grid(True)
plt.show()

#%%
#V. Application du classifieur sur une image test

test_image = 'DATA/P13.jpg'  # dernière image du dataset
I = Image.open(test_image)
I = I.convert('YCbCr')
I = np.array(I)

CbCr = np.reshape(I[:, :, 1:3], (I.shape[0]*I.shape[1], 2))
CbCr = CbCr.astype('float64')
p_img = p_full.pdf(CbCr)
mask = (p_img >best_seuil).astype(int).reshape(I.shape[0], I.shape[1])


plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)#premier colonne
plt.imshow(Image.open(test_image))
plt.title("Image originale")



plt.subplot(1, 2, 2)# 2eme colonne 
plt.imshow(mask, cmap='gray')
plt.title("Peau détectée")




#%%







