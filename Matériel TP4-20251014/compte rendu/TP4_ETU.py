

"""
Created on Thu Mar 27 10:37:24 2025

@author: cathe
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import time
from sklearn.model_selection import GridSearchCV
#%%
def visualize_classifier(model, X, y):
    ax = plt.gca()
    # Plot the training points
    ax.scatter(X[:, 0], X[:, 1], c=y, s=1, cmap='rainbow',
               clim=(y.min(), y.max()), zorder=3)
    ax.axis('tight')
    ax.axis('off')
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xx, yy = np.meshgrid(np.linspace(*xlim, num=200),
                         np.linspace(*ylim, num=200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    # Create a color plot with the results

    n_classes = len(np.unique(y))
    plt.scatter(xx.ravel(), yy.ravel(), c=Z, s=0.1, cmap='rainbow');
    ax.set(xlim=xlim, ylim=ylim)
    plt.show()
    
data = np.load("TP4.npz")
X_train, y_train, X_test, y_test = (data[key] for key in ["X_train", "y_train", "X_test", "y_test"])
plt
plt.figure(1)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=1, cmap='rainbow');
plt.show()
print(f"on a {len(X_train)} points dans la base d'aprentissage")
print(f"on a {len(X_test)} points dans la base de test")
print(f" dimension des données : {len(X_train[0])}")


#%%
tree1 = DecisionTreeClassifier(criterion='entropy', max_depth = 3, random_state =342)
plt.figure(1)
tree1.fit(X_train, y_train)
visualize_classifier(tree1, X_train, y_train)
plt.figure(2)
tree.plot_tree(tree1)
plt.show()
text_representation = tree.export_text(tree1)
print(text_representation)

#%%

y_pred = tree1.predict(X_test)
C=confusion_matrix(y_test, y_pred)
print(classification_report(y_test, y_pred))
print('Accuracy=',accuracy_score(y_test, y_pred))
print(C)

#%%
# On définit une plage de profondeurs à tester
depths = range(1, 21)
accuracy_scores = []

# Boucle sur chaque profondeur
for depth in depths:
    # Créer et entraîner un nouvel arbre avec la profondeur actuelle
    tree_temp = DecisionTreeClassifier(criterion='entropy', max_depth=depth, random_state=342)
    tree_temp.fit(X_train, y_train)
    
    # Faire des prédictions sur l'ensemble de test
    y_pred_temp = tree_temp.predict(X_test)
    
    # Calculer et stocker le taux de reconnaissance (accuracy)
    accuracy = accuracy_score(y_test, y_pred_temp)
    accuracy_scores.append(accuracy)
    print(f"max_depth = {depth} ; taux de reconnaissance  = {accuracy:.4f}")

# --- Afficher l'évolution de la performance ---
plt.figure(figsize=(10, 6))
plt.plot(depths, accuracy_scores, marker='o', linestyle='--')
plt.xlabel("profondeur arbre ")
plt.ylabel("taux reconnaissance ")
plt.grid(True)
plt.show()

#  le partitionnement pour le meilleur arbre 
# trouvant la profondeur qui a donné le meilleur score
best_depth = depths[np.argmax(accuracy_scores)]
print(f"\nla meilleure profondeur trouve est : {best_depth}")
print(f"le meileur taux de reconaissance obtenu est : {max(accuracy_scores):.2%}")

# Entraîner le meilleur arbre
best_tree = DecisionTreeClassifier(criterion='entropy', max_depth=best_depth, random_state=342)
best_tree.fit(X_train, y_train)
plt.figure()
visualize_classifier(best_tree, X_train, y_train)
#%%
data_b = np.load("TP4b.npz")
X_train_b, y_train_b, X_test_b, y_test_b = (data_b[key] for key in ["X_train", "y_train", "X_test", "y_test"])


print(f"nombre de points dans la base apprentissage : {X_train_b.shape[0]}")
print(f"mombre de points dans la base test : {X_test_b.shape[0]}")
print(f"dimension des données : {X_train_b.shape[1]}")
print("-" * 55)
#%%
depths_b = range(1, 21)
accuracy_scores_b = []

for depth in depths_b:
    tree_b = DecisionTreeClassifier(criterion='entropy', max_depth=depth, random_state=342)
    tree_b.fit(X_train_b, y_train_b)
    y_pred_b = tree_b.predict(X_test_b)
    accuracy_b = accuracy_score(y_test_b, y_pred_b)
    accuracy_scores_b.append(accuracy_b)

plt.figure(figsize=(10, 6))
plt.plot(depths_b, accuracy_scores_b, marker='o', linestyle='--')
plt.title("PTP4b.npz ")
plt.xlabel("profondeur ")
plt.ylabel("T R")
plt.grid(True)
plt.show()

# trouvant le meilleur taux de classification
best_accuracy_b = max(accuracy_scores_b)
best_depth_b = depths_b[np.argmax(accuracy_scores_b)]

print(f"\n meilleur profondeur : {best_depth_b}")
print(f" meilleur taux de classification : {best_accuracy_b:.2%}")

#%%
data_b = np.load("TP4b.npz")
X_train_b, y_train_b, X_test_b, y_test_b = (data_b[key] for key in ["X_train", "y_train", "X_test", "y_test"])

# 2. Créer le modèle de Forêt d'Arbres Aléatoires
RF = RandomForestClassifier(criterion='entropy', n_estimators=10, random_state=342)

# 3. Entraîner le modèle sur les données à 100 DIMENSIONS
#    Utilisez bien X_train_b et y_train_b !
RF.fit(X_train_b, y_train_b)

# 4. Tester le modèle sur les données de test à 100 DIMENSIONS
y_pred_rf = RF.predict(X_test_b)
accuracy_rf = accuracy_score(y_test_b, y_pred_rf)

print(f"Le taux de reconnaissance est : {accuracy_rf:.2%}")
#%%


# 1. Nombre d'arbres (n_estimators)

n_estimators_range = range(1, 51, 2) # On teste de 1 à 50 arbres
accuracy_scores_est = []
times = []

for n_est in n_estimators_range:
    start_time = time.time()
    RF = RandomForestClassifier(criterion='entropy', n_estimators=n_est, random_state=342)
    RF.fit(X_train_b, y_train_b)
    
    accuracy = accuracy_score(y_test_b, RF.predict(X_test_b))
    accuracy_scores_est.append(accuracy)
    
    end_time = time.time()
    times.append(end_time - start_time)


fig, ax1 = plt.subplots(figsize=(12, 7))

# Axe pour l'accuracy
ax1.plot(n_estimators_range, accuracy_scores_est, 'b-o')
ax1.set_xlabel("nombre d'arbres ")
ax1.set_ylabel("taux de reconnaissance ", color='b')
ax1.tick_params('y', colors='b')

# Axe pour le temps de calcul
ax2 = ax1.twinx()
ax2.plot(n_estimators_range, times, 'r-s')
ax2.set_ylabel('temps ', color='r')
ax2.tick_params('y', colors='r')
plt.grid(True)
plt.show()
#%%
# Profondeur 
optimal_n_estimators = 25 # valeur choisie à l'étape précédente
depth_range = range(1, 31)
accuracy_scores_depth = []

for depth in depth_range:
    RF = RandomForestClassifier(criterion='entropy', 
                                n_estimators=optimal_n_estimators, 
                                max_depth=depth, 
                                random_state=342)
    RF.fit(X_train_b, y_train_b)
    accuracy = accuracy_score(y_test_b, RF.predict(X_test_b))
    accuracy_scores_depth.append(accuracy)

plt.figure(figsize=(10, 6))
plt.plot(depth_range, accuracy_scores_depth, marker='o', linestyle='--')
plt.title("Performance en fonction de la profondeur ")
plt.xlabel("profondeur max ")
plt.ylabel("TR")
plt.grid(True)
plt.show()
#%%
# 3- nombre de caractéristiques 
optimal_n_estimators = 25
optimal_depth = 12 # Valeur approximative tirée du graphique précédent
features_range = range(1, X_train_b.shape[1] + 1, 5) # De 1 à 100
accuracy_scores_features = []

for n_features in features_range:
    RF = RandomForestClassifier(criterion='entropy',
                                n_estimators=optimal_n_estimators,
                                max_depth=optimal_depth,
                                max_features=n_features,
                                random_state=342)
    RF.fit(X_train_b, y_train_b)
    accuracy = accuracy_score(y_test_b, RF.predict(X_test_b))
    accuracy_scores_features.append(accuracy)

# --- Afficher le graphique ---
plt.figure(figsize=(10, 6))
plt.plot(features_range, accuracy_scores_features, marker='o', linestyle='--')
plt.xlabel("nombre de carac")
plt.ylabel("TR")
plt.grid(True)
plt.show()
#%%

#  grille de paramètres à tester

param_grid = {
    'n_estimators': [20, 25, 30],
    'max_depth': [10, 12, 15],
    'max_features': [8, 10, 12]
}
grid_search = GridSearchCV(RandomForestClassifier(criterion='entropy', random_state=342),param_grid, cv=5,n_jobs=-1)
grid_search.fit(X_train_b, y_train_b)
print("meilleurs parametres trouve")
print(grid_search.best_params_)
print(f"meilleur score de validation croise : {grid_search.best_score_:.2%}")
best_rf_model = grid_search.best_estimator_
y_pred_final = best_rf_model.predict(X_test_b)
final_accuracy = accuracy_score(y_test_b, y_pred_final)