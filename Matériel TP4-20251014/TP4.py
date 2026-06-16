#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 14 08:58:58 2025

@author: adham
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
#%%
data = np.load("TP4.npz")
X_train, y_train, X_test, y_test = (data[key] for key in ["X_train", "y_train", "X_test", "y_test"])
plt.figure(1)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=1, cmap='rainbow');
plt.show()

print(f"On a {len(X_train)} points dans la ase d'apprentissage")
print(f"On a {len(X_test)} points dans la ase de test")
print(f"La diimension des données est {len(X_train[0])}")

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
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    # Create a color plot with the results
    n_classes = len(np.unique(y))
    contours = ax.contourf(xx, yy, Z, alpha=0.3,
    levels=np.arange(n_classes + 1) - 0.5,
    cmap='rainbow', zorder=1)
    ax.set(xlim=xlim, ylim=ylim)
    plt.figure()
    plt.show()
    
#%%
tree1 = DecisionTreeClassifier(criterion='entropy', max_depth = 2)
tree1.fit(X_train, y_train)
visualize_classifier(tree1, X_train, y_train)
tree.plot_tree(tree1)
text_representation = tree.export_text(tree1)
print(text_representation)



#%%


for i in range(1,21):
    print(f"Profondeur = {i}")
    tree1 = DecisionTreeClassifier(criterion='entropy', max_depth = i)
    tree1.fit(X_train, y_train)
    visualize_classifier(tree1, X_train, y_train)



