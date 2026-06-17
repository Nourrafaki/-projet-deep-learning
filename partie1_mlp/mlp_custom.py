"""
=============================================================================
PARTIE I - MLP avec classe personnalisée (nn.Module)
Dataset : Breast Cancer Wisconsin
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
Contenu :
  - Classe MLP personnalisée héritant de nn.Module
  - Inspection de named_parameters() et state_dict()
  - 3 stratégies d'initialisation : Gaussienne, Constante, Xavier
  - Sauvegarde / rechargement du meilleur modèle
  - Gestion CPU/GPU automatique
  - Métriques complètes : accuracy, precision, recall, F1, confusion matrix
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_preparation import pipeline_complet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# 1. Classe MLP personnalisée
# -----------------------------------------------------------------------------

class MLPCustom(nn.Module):
    """
    Perceptron Multicouche personnalisé héritant de nn.Module.

    Par rapport à nn.Sequential, cette approche permet :
      - Un contrôle fin dans forward() (skip connections, branches, etc.)
      - L'accès direct aux couches via self.fc1, self.fc2, etc.
      - Des méthodes personnalisées (reset_parameters, etc.)
    """

    def __init__(self, input_dim, hidden1=64, hidden2=32, output_dim=2,
                 dropout=0.3):
        super(MLPCustom, self).__init__()

        self.input_dim  = input_dim
        self.hidden1    = hidden1
        self.hidden2    = hidden2
        self.output_dim = output_dim

        # Définition des couches (attributs de la classe)
        self.fc1     = nn.Linear(input_dim, hidden1)   # Couche 1
        self.fc2     = nn.Linear(hidden1,   hidden2)   # Couche 2
        self.fc3     = nn.Linear(hidden2,   output_dim) # Couche de sortie
        self.dropout = nn.Dropout(dropout)
        self.bn1     = nn.BatchNorm1d(hidden1)          # Batch Normalization
        self.bn2     = nn.BatchNorm1d(hidden2)

        # Initialisation par défaut (Kaiming/He)
        self._initialiser_poids_kaiming()

    def forward(self, x):
        """
        Passage avant explicite - c'est ici que le graphe de calcul est construit.
        La méthode forward() est appelée automatiquement via modele(x).
        """
        # Couche 1 : Linear → BatchNorm → ReLU → Dropout
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Couche 2 : Linear → BatchNorm → ReLU → Dropout
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Couche de sortie (logits bruts, sans softmax)
        x = self.fc3(x)
        return x

    # -- Méthodes d'initialisation des poids ----------------------------------

    def _initialiser_poids_kaiming(self):
        """Initialisation He/Kaiming (recommandée avec ReLU)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def initialiser_gaussien(self, mean=0.0, std=0.01):
        """Initialisation Gaussienne : poids ~ N(mean, std²)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=mean, std=std)
                nn.init.zeros_(m.bias)
        print(f"  [Init] Gaussienne : mean={mean}, std={std}")

    def initialiser_constant(self, val=0.01):
        """Initialisation Constante : tous les poids = val (déconseillé en pratique)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.weight, val)
                nn.init.zeros_(m.bias)
        print(f"  [Init] Constante : val={val}")

    def initialiser_xavier(self):
        """
        Initialisation Xavier/Glorot : variance des poids adapte à fan_in + fan_out.
        Recommandée avec tanh/sigmoid.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        print(f"  [Init] Xavier (Glorot) uniform")


# -----------------------------------------------------------------------------
# 2. Inspection des paramètres
# -----------------------------------------------------------------------------

def inspecter_parametres(modele):
    """
    Affiche les paramètres nommés (named_parameters) et le state_dict.
    named_parameters() retourne (nom, tenseur) pour chaque paramètre.
    state_dict() retourne un OrderedDict de tous les tenseurs de l'état.
    """
    print(f"\n{'-'*60}")
    print("  INSPECTION : named_parameters()")
    print(f"{'-'*60}")
    total = 0
    for nom, param in modele.named_parameters():
        print(f"  {nom:<25} | shape: {str(param.shape):<20} | "
              f"requires_grad: {param.requires_grad} | "
              f"numel: {param.numel():,}")
        total += param.numel()
    print(f"\n  Total paramètres : {total:,}")

    print(f"\n{'-'*60}")
    print("  INSPECTION : state_dict() (clés)")
    print(f"{'-'*60}")
    for cle, tenseur in modele.state_dict().items():
        print(f"  {cle:<25} | shape: {str(tenseur.shape)}")


# -----------------------------------------------------------------------------
# 3. Boucle d'entraînement avec sauvegarde du meilleur modèle
# -----------------------------------------------------------------------------

def entrainer_avec_sauvegarde(modele, loader_train, loader_val,
                               nb_epochs=100, lr=0.001, device='cpu',
                               chemin_sauvegarde=None):
    """
    Entraîne le modèle et sauvegarde les poids du meilleur epoch
    (celui avec la meilleure accuracy de validation).
    """
    if chemin_sauvegarde is None:
        chemin_sauvegarde = os.path.join(BASE_DIR, 'meilleur_modele.pth')
    modele = modele.to(device)
    critere    = nn.CrossEntropyLoss()
    optimiseur = optim.Adam(modele.parameters(), lr=lr, weight_decay=1e-4)
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(optimiseur, 'min', patience=10)

    historique = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  []
    }

    meilleure_val_acc  = 0.0
    meilleure_epoch    = 0

    print(f"\n{'='*60}")
    print(f"  ENTRAÎNEMENT - MLP Custom (nn.Module)")
    print(f"  Device : {device} | Epochs : {nb_epochs} | LR : {lr}")
    print(f"{'='*60}")

    for epoch in range(1, nb_epochs + 1):
        # -- Train ---------------------------------------------------------
        modele.train()
        train_loss, train_correct, n_train = 0.0, 0, 0

        for X_b, y_b in loader_train:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimiseur.zero_grad()
            sorties = modele(X_b)
            perte   = critere(sorties, y_b)
            perte.backward()
            optimiseur.step()

            train_loss    += perte.item() * X_b.size(0)
            train_correct += (sorties.argmax(1) == y_b).sum().item()
            n_train       += X_b.size(0)

        train_loss /= n_train
        train_acc   = train_correct / n_train

        # -- Validation ----------------------------------------------------
        modele.eval()
        val_loss, val_correct, n_val = 0.0, 0, 0

        with torch.no_grad():
            for X_b, y_b in loader_val:
                X_b, y_b = X_b.to(device), y_b.to(device)
                sorties   = modele(X_b)
                perte     = critere(sorties, y_b)
                val_loss    += perte.item() * X_b.size(0)
                val_correct += (sorties.argmax(1) == y_b).sum().item()
                n_val       += X_b.size(0)

        val_loss /= n_val
        val_acc   = val_correct / n_val

        scheduler.step(val_loss)   # Réduction LR si plateau

        historique['train_loss'].append(train_loss)
        historique['val_loss'].append(val_loss)
        historique['train_acc'].append(train_acc)
        historique['val_acc'].append(val_acc)

        # Sauvegarde du meilleur modèle
        if val_acc > meilleure_val_acc:
            meilleure_val_acc = val_acc
            meilleure_epoch   = epoch
            # torch.save : sauvegarde uniquement les poids (recommandé)
            torch.save(modele.state_dict(), chemin_sauvegarde)

        if epoch % 10 == 0 or epoch == 1:
            lr_actuel = optimiseur.param_groups[0]['lr']
            print(f"  Epoch {epoch:3d}/{nb_epochs} | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}% | "
                  f"LR: {lr_actuel:.6f}")

    print(f"\n  Meilleur modèle : Epoch {meilleure_epoch} "
          f"(Val Acc = {meilleure_val_acc*100:.2f}%)")
    print(f"  Sauvegardé dans : {chemin_sauvegarde}")
    return historique, chemin_sauvegarde


# -----------------------------------------------------------------------------
# 4. Rechargement du modèle sauvegardé
# -----------------------------------------------------------------------------

def charger_modele(modele_vide, chemin, device='cpu'):
    """
    Recharge les poids sauvegardés dans un modèle vide.
    torch.load + load_state_dict = pattern standard PyTorch.
    """
    state_dict = torch.load(chemin, map_location=device, weights_only=True)
    modele_vide.load_state_dict(state_dict)
    modele_vide = modele_vide.to(device)
    modele_vide.eval()
    print(f"\n  [CHARGEMENT] Modèle rechargé depuis : {chemin}")
    return modele_vide


# -----------------------------------------------------------------------------
# 5. Métriques complètes
# -----------------------------------------------------------------------------

def calculer_metriques(modele, loader_test, device='cpu',
                       noms_classes=('Malin', 'Bénin')):
    """
    Calcule et affiche :
      - Accuracy, Precision, Recall, F1-score
      - Matrice de confusion
      - Rapport de classification complet
    """
    modele.eval()
    toutes_preds  = []
    tous_labels   = []

    with torch.no_grad():
        for X_b, y_b in loader_test:
            X_b = X_b.to(device)
            preds = modele(X_b).argmax(1).cpu().numpy()
            toutes_preds.extend(preds)
            tous_labels.extend(y_b.numpy())

    y_pred = np.array(toutes_preds)
    y_true = np.array(tous_labels)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    rec  = recall_score(y_true, y_pred,    average='weighted')
    f1   = f1_score(y_true, y_pred,        average='weighted')

    print(f"\n{'='*60}")
    print(f"  MÉTRIQUES D'ÉVALUATION (Set de Test)")
    print(f"{'='*60}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-score  : {f1*100:.2f}%")
    print(f"\n  Rapport détaillé :")
    print(classification_report(y_true, y_pred, target_names=noms_classes))

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=noms_classes, yticklabels=noms_classes,
                linewidths=1, linecolor='black')
    plt.title('Matrice de Confusion - MLP Custom', fontsize=13, fontweight='bold')
    plt.ylabel('Vraie classe')
    plt.xlabel('Classe prédite')
    plt.tight_layout()
    chemin_cm = os.path.join(BASE_DIR, 'confusion_matrix.png')
    plt.savefig(chemin_cm, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Matrice sauvegardée : {chemin_cm}")

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}


# -----------------------------------------------------------------------------
# 6. Comparaison des initialisations
# -----------------------------------------------------------------------------

def comparer_initialisations(loader_train, loader_val, input_dim,
                              nb_epochs=50, device='cpu'):
    """
    Entraîne le MLP avec 3 initialisations différentes et compare les résultats.
    """
    initialisations = {
        'Gaussienne': lambda m: m.initialiser_gaussien(mean=0.0, std=0.1),
        'Constante' : lambda m: m.initialiser_constant(val=0.01),
        'Xavier'    : lambda m: m.initialiser_xavier(),
    }

    resultats = {}
    critere = nn.CrossEntropyLoss()

    print(f"\n{'='*60}")
    print(f"  COMPARAISON DES INITIALISATIONS (Epochs={nb_epochs})")
    print(f"{'='*60}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for nom_init, fn_init in initialisations.items():
        modele = MLPCustom(input_dim=input_dim)
        fn_init(modele)
        modele = modele.to(device)
        opt = optim.Adam(modele.parameters(), lr=0.001)

        hist_loss, hist_acc = [], []

        for epoch in range(1, nb_epochs + 1):
            modele.train()
            for X_b, y_b in loader_train:
                X_b, y_b = X_b.to(device), y_b.to(device)
                opt.zero_grad()
                sorties = modele(X_b)
                perte   = critere(sorties, y_b)
                perte.backward()
                opt.step()

            modele.eval()
            val_correct, n_val = 0, 0
            val_loss_total = 0.0
            with torch.no_grad():
                for X_b, y_b in loader_val:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    s = modele(X_b)
                    val_loss_total += critere(s, y_b).item() * X_b.size(0)
                    val_correct += (s.argmax(1) == y_b).sum().item()
                    n_val += X_b.size(0)

            hist_loss.append(val_loss_total / n_val)
            hist_acc.append(val_correct / n_val)

        resultats[nom_init] = {
            'val_acc_finale': hist_acc[-1],
            'val_loss': hist_loss,
            'val_acc':  hist_acc
        }
        print(f"  {nom_init:<12} : Val Acc finale = {hist_acc[-1]*100:.2f}%")

        epochs = range(1, nb_epochs + 1)
        axes[0].plot(epochs, hist_loss, label=nom_init, linewidth=2)
        axes[1].plot(epochs, [a*100 for a in hist_acc], label=nom_init, linewidth=2)

    for ax, titre, ylabel in zip(
        axes,
        ['Val Loss par Initialisation', 'Val Accuracy par Initialisation'],
        ['Loss', 'Accuracy (%)']
    ):
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(titre, fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    chemin_init = os.path.join(BASE_DIR, 'comparaison_initialisations.png')
    plt.savefig(chemin_init, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Graphique sauvegardé : {chemin_init}")
    return resultats


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device sélectionné : {device}")

    # Chargement des données
    loader_train, loader_val, loader_test, input_dim, _ = pipeline_complet(
        batch_size=32, visualiser=False
    )

    # Création et inspection du modèle
    modele = MLPCustom(input_dim=input_dim)
    inspecter_parametres(modele)

    # Comparaison des initialisations
    comparer_initialisations(loader_train, loader_val, input_dim,
                             nb_epochs=50, device=str(device))

    # Entraînement complet avec Xavier (généralement le meilleur)
    modele = MLPCustom(input_dim=input_dim)
    modele.initialiser_xavier()

    historique, chemin = entrainer_avec_sauvegarde(
        modele, loader_train, loader_val,
        nb_epochs=100, lr=0.001, device=str(device)
    )

    # Rechargement et évaluation du meilleur modèle
    modele_rechargé = MLPCustom(input_dim=input_dim)
    modele_rechargé = charger_modele(modele_rechargé, chemin, device=str(device))

    metriques = calculer_metriques(modele_rechargé, loader_test, device=str(device))

    print("\n  [OK] mlp_custom.py exécuté avec succès.")
