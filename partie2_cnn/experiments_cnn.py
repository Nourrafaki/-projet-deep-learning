"""
=============================================================================
PARTIE II - CNN : Expériences comparatives sur MNIST
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
Expériences :
  1. MLP simple vs CNN (LeNet-5)
  2. Effet du padding : 0 vs 1 vs 2
  3. Effet du stride : 1 vs 2
  4. Pooling : max vs average
  5. Nombre de filtres : 8 vs 16 vs 32 vs 64
  Tableau comparatif final
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cnn_lenet import charger_mnist, LeNet5

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# 1. Modèles de base pour les expériences
# -----------------------------------------------------------------------------

class MLP_MNIST(nn.Module):
    """MLP simple pour MNIST (comparaison baseline avec CNN)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256,   128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128,    10)
        )
    def forward(self, x):
        return self.net(x)


class CNN_Experiment(nn.Module):
    """
    CNN configurable pour les expériences.
    Permet de faire varier : padding, stride, type de pooling, nb_filtres.
    """
    def __init__(self, padding=0, stride=1, pooling='max', nb_filtres=16):
        super().__init__()
        self.pooling_type = pooling

        # Couche de convolution configurable
        self.conv1 = nn.Conv2d(1, nb_filtres,   kernel_size=3,
                               stride=stride, padding=padding)
        self.conv2 = nn.Conv2d(nb_filtres, nb_filtres*2, kernel_size=3,
                               stride=1, padding=padding)

        # Calcul dynamique de la taille après les couches
        self._nb_filtres = nb_filtres

        # Pooling sélectionnable
        if pooling == 'max':
            self.pool = nn.MaxPool2d(2, 2)
        else:
            self.pool = nn.AvgPool2d(2, 2)

        # Calcul de la dimension d'entrée pour la FC
        self._fc_in = self._get_fc_dim(padding, stride, nb_filtres)
        self.fc = nn.Sequential(
            nn.Linear(self._fc_in, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def _get_fc_dim(self, padding, stride, nb_filtres):
        """Calcule dynamiquement la taille après les couches conv+pool."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            dummy = self.pool(F.relu(self.conv1(dummy)))
            dummy = self.pool(F.relu(self.conv2(dummy)))
            return int(dummy.view(1, -1).shape[1])

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)


# -----------------------------------------------------------------------------
# 2. Fonction d'entraînement rapide (N epochs)
# -----------------------------------------------------------------------------

def entrainer_rapide(modele, loader_train, loader_val,
                     nb_epochs=5, lr=0.001, device='cpu'):
    """
    Entraînement rapide pour comparer plusieurs configurations.
    Retourne : (meilleure_val_acc, temps_entraînement, nb_params)
    """
    modele = modele.to(device)
    critere    = nn.CrossEntropyLoss()
    optimiseur = optim.Adam(modele.parameters(), lr=lr)
    nb_params  = sum(p.numel() for p in modele.parameters())

    meilleure_acc = 0.0
    debut = time.time()

    for epoch in range(nb_epochs):
        # Train
        modele.train()
        for X_b, y_b in loader_train:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimiseur.zero_grad()
            perte = critere(modele(X_b), y_b)
            perte.backward()
            optimiseur.step()

        # Validation
        modele.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for X_b, y_b in loader_val:
                X_b, y_b = X_b.to(device), y_b.to(device)
                preds   = modele(X_b).argmax(1)
                correct += (preds == y_b).sum().item()
                total   += X_b.size(0)
        val_acc = correct / total
        meilleure_acc = max(meilleure_acc, val_acc)

    temps = time.time() - debut
    return meilleure_acc, temps, nb_params


# -----------------------------------------------------------------------------
# 3. Expérience 1 : MLP vs CNN
# -----------------------------------------------------------------------------

def exp_mlp_vs_cnn(loader_train, loader_val, nb_epochs=5, device='cpu'):
    """Compare un MLP simple avec LeNet-5 sur MNIST."""
    print(f"\n{'='*60}")
    print(f"  EXPÉRIENCE 1 : MLP Simple vs CNN (LeNet-5)")
    print(f"{'='*60}")

    resultats = []

    for nom, modele in [("MLP (256-128)", MLP_MNIST()),
                         ("CNN (LeNet-5)", LeNet5())]:
        acc, temps, params = entrainer_rapide(
            modele, loader_train, loader_val, nb_epochs, device=device
        )
        resultats.append({
            'Modèle':      nom,
            'Val Acc (%)': f"{acc*100:.2f}",
            'Temps (s)':   f"{temps:.1f}",
            'Paramètres':  f"{params:,}"
        })
        print(f"  {nom:<20} | Acc: {acc*100:.2f}% | Temps: {temps:.1f}s | Params: {params:,}")

    return resultats


# -----------------------------------------------------------------------------
# 4. Expérience 2 : Effet du padding
# -----------------------------------------------------------------------------

def exp_padding(loader_train, loader_val, nb_epochs=5, device='cpu'):
    """Compare padding=0, 1, 2."""
    print(f"\n{'='*60}")
    print(f"  EXPÉRIENCE 2 : Effet du Padding")
    print(f"{'='*60}")

    resultats = []
    for p in [0, 1, 2]:
        modele = CNN_Experiment(padding=p, stride=1, pooling='max', nb_filtres=16)
        acc, temps, params = entrainer_rapide(
            modele, loader_train, loader_val, nb_epochs, device=device
        )
        resultats.append({
            'Config':      f"Padding={p}",
            'Val Acc (%)': f"{acc*100:.2f}",
            'Temps (s)':   f"{temps:.1f}",
            'Paramètres':  f"{params:,}"
        })
        print(f"  Padding={p} | Acc: {acc*100:.2f}% | Temps: {temps:.1f}s")

    return resultats


# -----------------------------------------------------------------------------
# 5. Expérience 3 : Effet du stride
# -----------------------------------------------------------------------------

def exp_stride(loader_train, loader_val, nb_epochs=5, device='cpu'):
    """Compare stride=1 vs stride=2."""
    print(f"\n{'='*60}")
    print(f"  EXPÉRIENCE 3 : Effet du Stride")
    print(f"{'='*60}")

    resultats = []
    for s in [1, 2]:
        modele = CNN_Experiment(padding=1, stride=s, pooling='max', nb_filtres=16)
        acc, temps, params = entrainer_rapide(
            modele, loader_train, loader_val, nb_epochs, device=device
        )
        resultats.append({
            'Config':      f"Stride={s}",
            'Val Acc (%)': f"{acc*100:.2f}",
            'Temps (s)':   f"{temps:.1f}",
            'Paramètres':  f"{params:,}"
        })
        print(f"  Stride={s} | Acc: {acc*100:.2f}% | Temps: {temps:.1f}s")

    return resultats


# -----------------------------------------------------------------------------
# 6. Expérience 4 : Max-Pooling vs Average-Pooling
# -----------------------------------------------------------------------------

def exp_pooling(loader_train, loader_val, nb_epochs=5, device='cpu'):
    """Compare max-pooling vs average-pooling."""
    print(f"\n{'='*60}")
    print(f"  EXPÉRIENCE 4 : Max-Pooling vs Average-Pooling")
    print(f"{'='*60}")

    resultats = []
    for pool_type in ['max', 'avg']:
        modele = CNN_Experiment(padding=1, stride=1, pooling=pool_type, nb_filtres=16)
        acc, temps, params = entrainer_rapide(
            modele, loader_train, loader_val, nb_epochs, device=device
        )
        resultats.append({
            'Config':      f"Pooling={pool_type}",
            'Val Acc (%)': f"{acc*100:.2f}",
            'Temps (s)':   f"{temps:.1f}",
            'Paramètres':  f"{params:,}"
        })
        print(f"  Pooling={pool_type:<3} | Acc: {acc*100:.2f}% | Temps: {temps:.1f}s")

    return resultats


# -----------------------------------------------------------------------------
# 7. Expérience 5 : Nombre de filtres
# -----------------------------------------------------------------------------

def exp_nb_filtres(loader_train, loader_val, nb_epochs=5, device='cpu'):
    """Compare 8, 16, 32, 64 filtres."""
    print(f"\n{'='*60}")
    print(f"  EXPÉRIENCE 5 : Nombre de Filtres")
    print(f"{'='*60}")

    resultats = []
    accs = []
    for nb_f in [8, 16, 32, 64]:
        modele = CNN_Experiment(padding=1, stride=1, pooling='max', nb_filtres=nb_f)
        acc, temps, params = entrainer_rapide(
            modele, loader_train, loader_val, nb_epochs, device=device
        )
        resultats.append({
            'Config':      f"Filtres={nb_f}",
            'Val Acc (%)': f"{acc*100:.2f}",
            'Temps (s)':   f"{temps:.1f}",
            'Paramètres':  f"{params:,}"
        })
        accs.append(acc * 100)
        print(f"  Filtres={nb_f:<2} | Acc: {acc*100:.2f}% | Params: {params:,}")

    return resultats, accs


# -----------------------------------------------------------------------------
# 8. Tableau comparatif final
# -----------------------------------------------------------------------------

def afficher_tableau_comparatif(res_mlp_cnn, res_padding, res_stride,
                                 res_pooling, res_filtres, accs_filtres):
    """Affiche et visualise le tableau comparatif de toutes les expériences."""
    print(f"\n{'='*70}")
    print(f"  TABLEAU COMPARATIF FINAL")
    print(f"{'='*70}")

    toutes_configs = res_mlp_cnn + res_padding + res_stride + res_pooling + res_filtres
    df = pd.DataFrame(toutes_configs)
    print(df.to_string(index=False))

    # Graphique des accuracies par expérience
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Résultats Comparatifs - CNN sur MNIST', fontsize=14, fontweight='bold')

    def bar_chart(ax, resultats, titre, couleur):
        labels = [r['Config'] for r in resultats]
        accs   = [float(r['Val Acc (%)']) for r in resultats]
        bars   = ax.bar(labels, accs, color=couleur, edgecolor='black', alpha=0.8)
        ax.set_title(titre, fontsize=11, fontweight='bold')
        ax.set_ylabel('Val Accuracy (%)')
        ax.set_ylim(max(0, min(accs)-5), 100)
        ax.grid(True, axis='y', alpha=0.3)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

    bar_chart(axes[0][0], res_mlp_cnn, 'MLP vs CNN',        '#3498db')
    bar_chart(axes[0][1], res_padding, 'Effet du Padding',   '#2ecc71')
    bar_chart(axes[0][2], res_stride,  'Effet du Stride',    '#e74c3c')
    bar_chart(axes[1][0], res_pooling, 'Max vs Avg Pooling', '#9b59b6')
    bar_chart(axes[1][1], res_filtres, 'Nombre de Filtres',  '#f39c12')

    # Courbe du nombre de filtres
    axes[1][2].plot([8, 16, 32, 64], accs_filtres, 'bo-', linewidth=2,
                    markersize=8)
    axes[1][2].set_xlabel('Nombre de filtres')
    axes[1][2].set_ylabel('Val Accuracy (%)')
    axes[1][2].set_title('Accuracy vs Nb Filtres', fontsize=11, fontweight='bold')
    axes[1][2].grid(True, alpha=0.3)
    axes[1][2].set_xscale('log', base=2)
    axes[1][2].set_xticks([8, 16, 32, 64])
    axes[1][2].set_xticklabels(['8', '16', '32', '64'])

    plt.tight_layout()
    chemin_tab = os.path.join(BASE_DIR, 'tableau_comparatif.png')
    plt.savefig(chemin_tab, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Graphique sauvegardé : {chemin_tab}")
    print(f"{'='*70}")


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")

    NB_EPOCHS = 5   # Rapide pour les expériences; augmenter pour de vrais résultats

    loader_train, loader_val, loader_test = charger_mnist(batch_size=128)

    res1 = exp_mlp_vs_cnn(loader_train, loader_val, NB_EPOCHS, str(device))
    res2 = exp_padding(loader_train, loader_val,   NB_EPOCHS, str(device))
    res3 = exp_stride(loader_train, loader_val,    NB_EPOCHS, str(device))
    res4 = exp_pooling(loader_train, loader_val,   NB_EPOCHS, str(device))
    res5, accs5 = exp_nb_filtres(loader_train, loader_val, NB_EPOCHS, str(device))

    afficher_tableau_comparatif(res1, res2, res3, res4, res5, accs5)

    print("\n  [OK] experiments_cnn.py exécuté avec succès.")
