"""
=============================================================================
PARTIE I - MLP : Préparation des données
Dataset : Breast Cancer Wisconsin
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# 1. Chargement du dataset
# -----------------------------------------------------------------------------

def charger_dataset():
    """Charge le dataset Breast Cancer Wisconsin depuis sklearn."""
    data = load_breast_cancer()
    X = data.data           # (569, 30) : 30 features
    y = data.target         # (569,)    : 0=malin, 1=bénin
    noms_features = data.feature_names
    noms_classes  = data.target_names

    print("=" * 60)
    print("  DATASET : Breast Cancer Wisconsin")
    print("=" * 60)
    print(f"  Nombre d'échantillons : {X.shape[0]}")
    print(f"  Nombre de features    : {X.shape[1]}")
    print(f"  Classes               : {list(noms_classes)}")
    print(f"  Distribution classes  : {np.bincount(y)} (malin / bénin)")
    print("=" * 60)

    return X, y, noms_features, noms_classes


# -----------------------------------------------------------------------------
# 2. Prétraitement : nettoyage, normalisation, split
# -----------------------------------------------------------------------------

def pretraiter_donnees(X, y, val_size=0.15, test_size=0.15, seed=42):
    """
    Pipeline complet de prétraitement :
      1. Vérification des valeurs manquantes
      2. Split stratifié : train / validation / test  (70 / 15 / 15)
      3. Normalisation StandardScaler (fitté sur train uniquement)
    """
    # Vérification valeurs manquantes
    df = pd.DataFrame(X)
    nb_manquants = df.isnull().sum().sum()
    print(f"\n  Valeurs manquantes : {nb_manquants}")

    # Split 1 : train vs (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=(val_size + test_size),
        stratify=y,
        random_state=seed
    )

    # Split 2 : val vs test (proportion relative)
    ratio_val = val_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1 - ratio_val),
        stratify=y_temp,
        random_state=seed
    )

    print(f"\n  Tailles des splits :")
    print(f"    Train      : {X_train.shape[0]} échantillons ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"    Validation : {X_val.shape[0]} échantillons ({X_val.shape[0]/len(X)*100:.1f}%)")
    print(f"    Test       : {X_test.shape[0]} échantillons ({X_test.shape[0]/len(X)*100:.1f}%)")

    # Normalisation : on fitte le scaler sur TRAIN seulement (éviter data leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    print(f"\n  Normalisation : StandardScaler appliqué")
    print(f"    Moyenne train (feature 0) : {X_train[:,0].mean():.4f}")
    print(f"    Écart-type train (feature 0) : {X_train[:,0].std():.4f}")

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler


# -----------------------------------------------------------------------------
# 3. Création des DataLoaders PyTorch
# -----------------------------------------------------------------------------

def creer_dataloaders(X_train, X_val, X_test, y_train, y_val, y_test,
                      batch_size=32):
    """Convertit les arrays numpy en TensorDataset et crée les DataLoaders."""
    def to_tensors(X, y):
        X_t = torch.FloatTensor(X)
        y_t = torch.LongTensor(y)
        return TensorDataset(X_t, y_t)

    ds_train = to_tensors(X_train, y_train)
    ds_val   = to_tensors(X_val,   y_val)
    ds_test  = to_tensors(X_test,  y_test)

    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True,  drop_last=False)
    loader_val   = DataLoader(ds_val,   batch_size=batch_size, shuffle=False, drop_last=False)
    loader_test  = DataLoader(ds_test,  batch_size=batch_size, shuffle=False, drop_last=False)

    print(f"\n  DataLoaders créés (batch_size={batch_size}) :")
    print(f"    Train : {len(loader_train)} batches")
    print(f"    Val   : {len(loader_val)} batches")
    print(f"    Test  : {len(loader_test)} batches")

    return loader_train, loader_val, loader_test


# -----------------------------------------------------------------------------
# 4. Visualisation exploratoire
# -----------------------------------------------------------------------------

def visualiser_donnees(X, y, noms_features):
    """Affiche la distribution des classes et la corrélation entre features."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Distribution des classes
    axes[0].bar(['Malin (0)', 'Bénin (1)'], np.bincount(y),
                color=['#e74c3c', '#2ecc71'], edgecolor='black')
    axes[0].set_title('Distribution des classes', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Nombre d\'échantillons')
    for i, v in enumerate(np.bincount(y)):
        axes[0].text(i, v + 3, str(v), ha='center', fontweight='bold')

    # Corrélation des 10 premières features
    df_corr = pd.DataFrame(X[:, :10], columns=noms_features[:10])
    corr = df_corr.corr()
    sns.heatmap(corr, ax=axes[1], cmap='coolwarm', center=0,
                annot=False, fmt='.2f', linewidths=0.5)
    axes[1].set_title('Corrélation (10 premières features)', fontsize=14, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    chemin = os.path.join(BASE_DIR, 'data_exploration.png')
    plt.savefig(chemin, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Graphique sauvegardé : {chemin}")


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

def pipeline_complet(batch_size=32, visualiser=True):
    """Lance le pipeline complet de préparation des données."""
    X, y, noms_features, noms_classes = charger_dataset()

    if visualiser:
        visualiser_donnees(X, y, noms_features)

    X_train, X_val, X_test, y_train, y_val, y_test, scaler = pretraiter_donnees(X, y)

    loader_train, loader_val, loader_test = creer_dataloaders(
        X_train, X_val, X_test, y_train, y_val, y_test, batch_size
    )

    # Afficher un exemple de batch
    X_batch, y_batch = next(iter(loader_train))
    print(f"\n  Exemple de batch :")
    print(f"    X shape : {X_batch.shape}  (batch_size × nb_features)")
    print(f"    y shape : {y_batch.shape}  (batch_size)")
    print(f"    dtype X : {X_batch.dtype}, dtype y : {y_batch.dtype}")

    input_dim = X_train.shape[1]
    return loader_train, loader_val, loader_test, input_dim, scaler


if __name__ == "__main__":
    pipeline_complet(visualiser=False)
    print("\n  [OK] data_preparation.py exécuté avec succès.")
