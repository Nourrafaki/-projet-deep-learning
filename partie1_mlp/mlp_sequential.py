"""
=============================================================================
PARTIE I - MLP avec nn.Sequential
Dataset : Breast Cancer Wisconsin
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
Architecture : Input(30) → FC(64) → ReLU → Dropout(0.3)
                        → FC(32) → ReLU → Dropout(0.3)
                        → FC(2)  → Softmax
=============================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_preparation import pipeline_complet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# 1. Construction du modèle avec nn.Sequential
# -----------------------------------------------------------------------------

def construire_mlp_sequential(input_dim, hidden1=64, hidden2=32, output_dim=2,
                               dropout=0.3):
    """
    Construit un MLP avec nn.Sequential.
    nn.Sequential empile les couches dans l'ordre - c'est la façon la plus
    simple de définir un réseau linéaire sans skip-connections.
    """
    modele = nn.Sequential(
        # Couche 1 : input → 64 neurones
        nn.Linear(input_dim, hidden1),
        nn.ReLU(),
        nn.Dropout(dropout),

        # Couche 2 : 64 → 32 neurones
        nn.Linear(hidden1, hidden2),
        nn.ReLU(),
        nn.Dropout(dropout),

        # Couche de sortie : 32 → 2 classes (malin / bénin)
        nn.Linear(hidden2, output_dim)
        # Note : pas de Softmax ici car CrossEntropyLoss l'inclut déjà
    )
    return modele


# -----------------------------------------------------------------------------
# 2. Boucle d'entraînement
# -----------------------------------------------------------------------------

def entrainer_modele(modele, loader_train, loader_val, nb_epochs=100,
                     lr=0.001, device='cpu'):
    """
    Boucle d'entraînement complète avec :
      - Fonction de perte : CrossEntropyLoss
      - Optimiseur : Adam
      - Métriques suivies : loss et accuracy sur train et validation
    """
    modele = modele.to(device)
    critere  = nn.CrossEntropyLoss()       # inclut log-softmax + NLLLoss
    optimiseur = optim.Adam(modele.parameters(), lr=lr)

    historique = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  []
    }

    print(f"\n{'='*60}")
    print(f"  ENTRAÎNEMENT - MLP Sequential")
    print(f"  Device : {device} | Epochs : {nb_epochs} | LR : {lr}")
    print(f"{'='*60}")

    for epoch in range(1, nb_epochs + 1):
        # -- Mode entraînement ----------------------------------------------
        modele.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0

        for X_batch, y_batch in loader_train:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimiseur.zero_grad()           # Remise à zéro des gradients
            sorties = modele(X_batch)        # Passage avant (forward pass)
            perte   = critere(sorties, y_batch)
            perte.backward()                 # Rétropropagation
            optimiseur.step()                # Mise à jour des paramètres

            total_loss    += perte.item() * X_batch.size(0)
            predictions    = sorties.argmax(dim=1)
            total_correct += (predictions == y_batch).sum().item()
            total_samples += X_batch.size(0)

        train_loss = total_loss / total_samples
        train_acc  = total_correct / total_samples

        # -- Mode évaluation -----------------------------------------------
        modele.eval()
        val_loss, val_correct, val_samples = 0.0, 0, 0

        with torch.no_grad():   # Pas de calcul de gradient pour la validation
            for X_batch, y_batch in loader_val:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                sorties = modele(X_batch)
                perte   = critere(sorties, y_batch)

                val_loss    += perte.item() * X_batch.size(0)
                predictions  = sorties.argmax(dim=1)
                val_correct += (predictions == y_batch).sum().item()
                val_samples += X_batch.size(0)

        val_loss /= val_samples
        val_acc   = val_correct / val_samples

        # Sauvegarde de l'historique
        historique['train_loss'].append(train_loss)
        historique['val_loss'].append(val_loss)
        historique['train_acc'].append(train_acc)
        historique['val_acc'].append(val_acc)

        # Affichage toutes les 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{nb_epochs} | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%")

    print(f"{'='*60}")
    return historique


# -----------------------------------------------------------------------------
# 3. Évaluation finale sur le set de test
# -----------------------------------------------------------------------------

def evaluer_modele(modele, loader_test, device='cpu'):
    """Évalue le modèle sur le set de test et retourne l'accuracy."""
    modele.eval()
    toutes_predictions = []
    toutes_labels      = []

    with torch.no_grad():
        for X_batch, y_batch in loader_test:
            X_batch = X_batch.to(device)
            sorties = modele(X_batch)
            predictions = sorties.argmax(dim=1).cpu().numpy()
            toutes_predictions.extend(predictions)
            toutes_labels.extend(y_batch.numpy())

    acc = accuracy_score(toutes_labels, toutes_predictions)
    print(f"\n  [TEST] Accuracy finale : {acc*100:.2f}%")
    return acc, toutes_predictions, toutes_labels


# -----------------------------------------------------------------------------
# 4. Visualisation des courbes d'apprentissage
# -----------------------------------------------------------------------------

def tracer_courbes(historique, titre="MLP Sequential"):
    """Trace les courbes de loss et accuracy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(historique['train_loss']) + 1)

    # Courbe de perte
    ax1.plot(epochs, historique['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, historique['val_loss'],   'r--', label='Val Loss',   linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (CrossEntropy)')
    ax1.set_title(f'{titre} - Courbe de Perte', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Courbe d'accuracy
    ax2.plot(epochs, [a*100 for a in historique['train_acc']], 'b-',  label='Train Acc', linewidth=2)
    ax2.plot(epochs, [a*100 for a in historique['val_acc']],   'r--', label='Val Acc',   linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title(f'{titre} - Courbe d\'Accuracy', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    nom_fichier = os.path.join(BASE_DIR, 'courbes_mlp_sequential.png')
    plt.savefig(nom_fichier, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Courbes sauvegardées : {nom_fichier}")


# -----------------------------------------------------------------------------
# 5. Affichage de la structure du modèle
# -----------------------------------------------------------------------------

def afficher_structure(modele):
    """Affiche la structure du modèle et le nombre de paramètres."""
    print(f"\n  Structure du modèle :")
    print(f"  {modele}")
    nb_params = sum(p.numel() for p in modele.parameters())
    nb_trainables = sum(p.numel() for p in modele.parameters() if p.requires_grad)
    print(f"\n  Paramètres totaux     : {nb_params:,}")
    print(f"  Paramètres entraînables : {nb_trainables:,}")


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Sélection du device (GPU si disponible, sinon CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device sélectionné : {device}")

    # Chargement des données
    loader_train, loader_val, loader_test, input_dim, _ = pipeline_complet(
        batch_size=32, visualiser=False
    )

    # Création du modèle
    modele = construire_mlp_sequential(input_dim=input_dim)
    afficher_structure(modele)

    # Entraînement
    historique = entrainer_modele(
        modele, loader_train, loader_val,
        nb_epochs=100, lr=0.001, device=str(device)
    )

    # Évaluation
    acc, preds, labels = evaluer_modele(modele, loader_test, device=str(device))

    # Courbes
    tracer_courbes(historique)

    print("\n  [OK] mlp_sequential.py exécuté avec succès.")
