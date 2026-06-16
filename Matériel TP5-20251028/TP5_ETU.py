# -*- coding: utf-8 -*-
"""
Created on Fri May  9 20:01:32 2025

@author: cathe
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from scipy.stats import mode
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
data = np.load("TP5.npz")
X_train, y_train, X_test, y_test = (data[key] for key in ["X_train", "y_train", "X_test", "y_test"])
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=1, cmap='rainbow');
plt.show()
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, s=1, cmap='rainbow');
plt.show()
classes, counts = np.unique(y_train, return_counts=True)
classes_test, counts_test = np.unique(y_test, return_counts=True)
print(f"X_train : {X_train.shape}")
print(f"X_test : {X_test.shape}")
print(f"Classes  y_train : {classes}")
print(f"Exemples par classe en y_train : {counts}")
print(f"Classes dans y_test : {classes_test}")
print(f"Nombre d'exemples par classe dans y_test : {counts_test}")

# paramètres
# --- Paramètres de l'étude ---

Nrun = 30  
BASE_SEED = 342  

# -----------------------------------

# Récupérer le nombre de points de test pour initialiser le tableau des prédictions
n_test_samples = X_test.shape[0]

# Créer un tableau pour stocker TOUTES les prédictions (30 runs, n_test_samples prédictions par run)
all_predictions = np.zeros((Nrun, n_test_samples))
for run in range(Nrun):
    
    current_seed = BASE_SEED + run
    
    X_sample, _, y_sample, _ = train_test_split(
        X_train, 
        y_train, 
        train_size=0.60, 
        random_state=current_seed,
        stratify=y_train  
    )
    knn = KNeighborsClassifier(n_neighbors=1) # 
    knn.fit(X_sample, y_sample)
    
    all_predictions[run, :] = knn.predict(X_test)
# Calculer le biais et la variance à partir des Nrun prédictions
# all_prediction  a une forme (30, 4000)
# modes;la classe la plus prédite pour chaque exemple
# counts = nb fois que cette classe  été prédite
modes, counts = mode(all_predictions, axis=0,keepdims=True)# keep dimms pour eviter le warning 
modes = modes.squeeze()# transformer les tableaux de (1, 4000) en (4000,)
counts = counts.squeeze()
# biais = 0 si le mode est la classe correcte, 1 sinon
bias_per_example = (modes != y_test).astype(int)

 
# probabilité de la classe avec le plus de prédictions
prob_mode = counts / Nrun
# vriance = 1 - probabilité de la classe la plus prédite
variance_per_example = 1 - prob_mode
# Le biais et la variance finaux sont les moyennes sur tous les exemples de test 
final_bias = np.mean(bias_per_example)
final_variance = np.mean(variance_per_example)

print("resultats (1-PPV)")
print(f"Biais moyen:     {final_bias:.4f}")
print(f"vriance moyen: {final_variance:.4f}")

# On suppose que X_train, y_train, X_test, y_test sont chargés
n_test_samples = X_test.shape[0]

# 1. Définir la plage de k à tester
# On prend les nombres impairs pour éviter les égalités
k_values = range(1, 51, 2) 

# Listes pour stocker les résultats de chaque k
all_biases = []
all_variances = []
all_errors = [] # Erreur = Biais + Variance
for k in k_values:
    
    # Tableau pour stocker les prédictions des Nrun pour ce k
    all_predictions = np.zeros((Nrun, n_test_samples))
    
    #comme partie2
    for run in range(Nrun):
        current_seed = BASE_SEED + run
        
        X_sample, _, y_sample, _ = train_test_split(
            X_train, 
            y_train, 
            train_size=0.60, 
            random_state=current_seed,
            stratify=y_train
        )
        knn = KNeighborsClassifier(n_neighbors=k) 
        knn.fit(X_sample, y_sample)
        
        all_predictions[run, :] = knn.predict(X_test)

    modes, counts = mode(all_predictions, axis=0, keepdims=True)
    
    modes = modes.squeeze()
    counts = counts.squeeze()

    bias_per_example = (modes != y_test).astype(int)
    prob_mode = counts / Nrun
    variance_per_example = 1 - prob_mode

    final_bias = np.mean(bias_per_example)
    final_variance = np.mean(variance_per_example)
    all_biases.append(final_bias)
    all_variances.append(final_variance)
    all_errors.append(final_bias + final_variance)
plt.figure(figsize=(10, 6))
plt.plot(k_values, all_biases, label='Biais', marker='o', markersize=4)
plt.plot(k_values, all_variances, label='Variance', marker='x', markersize=4)
plt.plot(k_values, all_errors, label='Erreur (Biais + Variance)', linestyle='--', color='gray')
plt.title('Compromis Biais-Variance en fonction de k (k-PPV)')
plt.legend()
plt.grid(True)

#  k optimale 
best_k_index = np.argmin(all_errors)
best_k = k_values[best_k_index]
best_error = all_errors[best_k_index]
print(f"valeur de k qui minimise l'erreur totale (Biais + Variance) est : {best_k}")

depth_values = range(1, 31) 

all_biases_tree = []
all_variances_tree = []
all_errors_tree = [] 
for depth in depth_values:
    
    all_predictions = np.zeros((Nrun, n_test_samples))

    for run in range(Nrun):
        current_seed = BASE_SEED + run
        
        X_sample, _, y_sample, _ = train_test_split(
            X_train, 
            y_train, 
            train_size=0.60, 
            random_state=current_seed,
            stratify=y_train
        )
        
        # Remplacant k-NN par DecisionTreeClassifier
        tree_model = DecisionTreeClassifier(
            max_depth=depth, 
            random_state=current_seed 
        )
        tree_model.fit(X_sample, y_sample)
        
        all_predictions[run, :] = tree_model.predict(X_test)
    modes, counts = mode(all_predictions, axis=0, keepdims=True)
    modes = modes.squeeze()
    counts = counts.squeeze()

    bias_per_example = (modes != y_test).astype(int)
    prob_mode = counts / Nrun
    variance_per_example = 1 - prob_mode

    final_bias = np.mean(bias_per_example)
    final_variance = np.mean(variance_per_example)
    all_biases_tree.append(final_bias)
    all_variances_tree.append(final_variance)
    all_errors_tree.append(final_bias + final_variance)
plt.figure(figsize=(10, 6))
plt.plot(depth_values, all_biases_tree, label='Biais', marker='o', markersize=4)
plt.plot(depth_values, all_variances_tree, label='Variance', marker='x', markersize=4)
plt.plot(depth_values, all_errors_tree, label='Erreur (Biais + Variance)', linestyle='--', color='gray')
plt.xlabel('Profondeur ')
plt.ylabel('Taux')
plt.legend()
plt.grid(True)
best_depth_index = np.argmin(all_errors_tree)
best_depth = depth_values[best_depth_index]
best_error_tree = all_errors_tree[best_depth_index]

plt.axvline(x=best_depth, color='red', linestyle=':', 
            label=f'Meilleure prof. = {best_depth} (Erreur={best_error_tree:.3f})')
plt.legend()
plt.show()

print(f"La profondeur qui minimise l'erreur totale (Biais + Variance) est : {best_depth}")


nb_values = [1, 5, 10, 20, 30, 50, 75, 100, 150]

all_biases_rf = []
all_variances_rf = []
all_errors_rf = [] 


# 'n_estimators'
for nb in nb_values:
    
    all_predictions = np.zeros((Nrun, n_test_samples))
    
   
    for run in range(Nrun):
        current_seed = BASE_SEED + run
        
        X_sample, _, y_sample, _ = train_test_split(
            X_train, 
            y_train, 
            train_size=0.60, 
            random_state=current_seed,
            stratify=y_train
        )
        
       
        # remplacement par RandomForestClassifier
        rf_model = RandomForestClassifier(
            n_estimators=nb, 
            random_state=current_seed 
        )
        rf_model.fit(X_sample, y_sample)
        
        all_predictions[run, :] = rf_model.predict(X_test)
    modes, counts = mode(all_predictions, axis=0, keepdims=True)
    modes = modes.squeeze()
    counts = counts.squeeze()

    bias_per_example = (modes != y_test).astype(int)
    prob_mode = counts / Nrun
    variance_per_example = 1 - prob_mode

    final_bias = np.mean(bias_per_example)
    final_variance = np.mean(variance_per_example)
    
    # 5. Stocker les résultats
    all_biases_rf.append(final_bias)
    all_variances_rf.append(final_variance)
    all_errors_rf.append(final_bias + final_variance)
plt.figure(figsize=(10, 6))
plt.plot(nb_values, all_biases_rf, label='Biais', marker='o')
plt.plot(nb_values, all_variances_rf, label='Variance', marker='x')
plt.plot(nb_values, all_errors_rf, label='Erreur (Biais + Variance)', linestyle='--', color='gray')
plt.legend()
plt.grid(True)

plt.show()

best_nb_index = np.argmin(all_errors_rf)
best_nb = nb_values[best_nb_index]
best_error_rf = all_errors_rf[best_nb_index]

print(f"Le nombre d'arbres qui minimise l'erreur totale est (approximativement) : {best_nb}")

optimal_n_estimators = best_nb


#%%
from sklearn.metrics import classification_report, confusion_matrix

# --- Chargement du nouveau jeu de données ---
data2 = np.load("TP5a.npz")
X_train2, y_train2, X_test2, y_test2 = (data2[key] for key in ["X_train", "y_train", "X_test", "y_test"])


print(f"X_train2 : {X_train2.shape}, X_test2 : {X_test2.shape}")
print(f"Classes d'entraînement : {np.unique(y_train2)}")
print(f"Classes de test : {np.unique(y_test2)}")

# Visualisation
plt.figure()
plt.scatter(X_train2[:, 0], X_train2[:, 1], c=y_train2, s=5, cmap="rainbow")
plt.title("Base d'apprentissage (TP5a)")
plt.show()

plt.figure()
plt.scatter(X_test2[:, 0], X_test2[:, 1], c=y_test2, s=5, cmap="rainbow")
plt.title("Base de test (TP5a)")
plt.show()

# entraînement du Random Forest avec les hyperparamètres optimaux 
rf_final = RandomForestClassifier(
    n_estimators=50, 
    random_state=BASE_SEED
)
rf_final.fit(X_train2, y_train2)


y_pred2 = rf_final.predict(X_test2)

# --- Rapport de classification ---
print("\n=== Rapport de classification (Random Forest sur TP5a) ===")
print(classification_report(y_test2, y_pred2, digits=3))

# --- Matrice de confusion ---
print("\n=== Matrice de confusion ===")
print(confusion_matrix(y_test2, y_pred2))