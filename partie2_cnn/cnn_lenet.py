"""
=============================================================================
PARTIE II - CNN : Architecture LeNet-5 sur MNIST
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
Architecture LeNet-5 adaptée :
  Conv(1→6, 5×5) → ReLU → MaxPool(2×2)
  → Conv(6→16, 5×5) → ReLU → MaxPool(2×2)
  → Conv1×1(16→16)          ← convolution 1×1 (réduction de dimensionnalité)
  → Flatten
  → FC(256→120) → ReLU → Dropout
  → FC(120→84)  → ReLU → Dropout
  → FC(84→10)
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# 1. Chargement du dataset MNIST
# -----------------------------------------------------------------------------

def charger_mnist(batch_size=64, data_dir='./data'):
    """Télécharge et charge MNIST avec normalisation standard."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        # Normalisation : mean=0.1307, std=0.3081 (valeurs standard pour MNIST)
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(root=data_dir, train=True,
                                   download=True, transform=transform)
    test_dataset  = datasets.MNIST(root=data_dir, train=False,
                                   download=True, transform=transform)

    # Séparation train / validation (50000 / 10000)
    train_size = 50000
    val_size   = len(train_dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    loader_train = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    loader_val   = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)
    loader_test  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)

    print(f"{'='*60}")
    print(f"  DATASET : MNIST")
    print(f"{'='*60}")
    print(f"  Train      : {len(train_set):,} images")
    print(f"  Validation : {len(val_set):,} images")
    print(f"  Test       : {len(test_dataset):,} images")
    print(f"  Taille image : 28×28 px (niveaux de gris)")
    print(f"  Classes    : 10 chiffres (0-9)")
    print(f"{'='*60}")

    return loader_train, loader_val, loader_test


# -----------------------------------------------------------------------------
# 2. Architecture LeNet-5
# -----------------------------------------------------------------------------

class LeNet5(nn.Module):
    """
    CNN inspiré de LeNet-5 (LeCun, 1998) adapté pour MNIST moderne.

    LeNet-5 original utilisait tanh et average-pooling.
    Cette version utilise ReLU et max-pooling (plus performant).
    La convolution 1×1 est ajoutée pour illustrer ce concept.
    """

    def __init__(self, nb_classes=10, dropout=0.3):
        super(LeNet5, self).__init__()

        # Bloc de convolution 1 : 1 → 6 canaux, kernel 5×5
        # Entrée : (1, 28, 28) → Sortie conv : (6, 24, 24) → Après pool : (6, 12, 12)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6,
                               kernel_size=5, stride=1, padding=0)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bloc de convolution 2 : 6 → 16 canaux, kernel 5×5
        # Entrée : (6, 12, 12) → Sortie conv : (16, 8, 8) → Après pool : (16, 4, 4)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16,
                               kernel_size=5, stride=1, padding=0)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Convolution 1×1 : réduit / mélange les canaux sans changer la résolution spatiale
        # Sert à réduire la dimensionnalité ou mélanger l'information entre canaux
        self.conv1x1 = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=1)

        # Batch Normalization après chaque conv
        self.bn1   = nn.BatchNorm2d(6)
        self.bn2   = nn.BatchNorm2d(16)
        self.bn1x1 = nn.BatchNorm2d(16)

        # Couches entièrement connectées (FC)
        # Après conv2 + pool2 : (16, 4, 4) → 16*4*4 = 256 neurones
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, nb_classes)

        self.dropout = nn.Dropout(dropout)

        # Initialisation Xavier pour les couches conv et FC
        self._init_poids()

    def _init_poids(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Passage avant :
          x : (batch, 1, 28, 28)
        """
        # Bloc 1 : Conv → BN → ReLU → Pool
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        # x : (batch, 6, 12, 12)

        # Bloc 2 : Conv → BN → ReLU → Pool
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        # x : (batch, 16, 4, 4)

        # Convolution 1×1 (illustratif)
        x = F.relu(self.bn1x1(self.conv1x1(x)))
        # x : (batch, 16, 4, 4) - même résolution spatiale

        # Aplatissement
        x = x.view(x.size(0), -1)   # (batch, 256)

        # Couches FC
        x = self.dropout(F.relu(self.fc1(x)))   # (batch, 120)
        x = self.dropout(F.relu(self.fc2(x)))   # (batch, 84)
        x = self.fc3(x)                          # (batch, 10) logits
        return x

    def extraire_feature_maps(self, x):
        """Retourne les cartes de caractéristiques après chaque bloc conv."""
        fm1 = F.relu(self.bn1(self.conv1(x)))          # Après conv1
        fm1_pool = self.pool1(fm1)                      # Après pool1
        fm2 = F.relu(self.bn2(self.conv2(fm1_pool)))    # Après conv2
        fm2_pool = self.pool2(fm2)                      # Après pool2
        fm_1x1 = F.relu(self.bn1x1(self.conv1x1(fm2_pool)))  # Après conv1x1
        return fm1, fm1_pool, fm2, fm2_pool, fm_1x1


# -----------------------------------------------------------------------------
# 3. Boucle d'entraînement
# -----------------------------------------------------------------------------

def entrainer_lenet(modele, loader_train, loader_val,
                    nb_epochs=10, lr=0.001, device='cpu'):
    """Entraîne LeNet-5 sur MNIST."""
    modele = modele.to(device)
    critere    = nn.CrossEntropyLoss()
    optimiseur = optim.Adam(modele.parameters(), lr=lr)
    scheduler  = optim.lr_scheduler.StepLR(optimiseur, step_size=5, gamma=0.5)

    historique = {'train_loss': [], 'val_loss': [],
                  'train_acc':  [], 'val_acc':  []}

    print(f"\n{'='*60}")
    print(f"  ENTRAÎNEMENT LeNet-5 sur MNIST")
    print(f"  Device : {device} | Epochs : {nb_epochs} | LR : {lr}")
    print(f"{'='*60}")

    meilleure_acc = 0.0

    for epoch in range(1, nb_epochs + 1):
        # -- Train ---------------------------------------------------------
        modele.train()
        loss_t, correct_t, n_t = 0.0, 0, 0

        pbar = tqdm(loader_train, desc=f"Epoch {epoch:2d}/{nb_epochs} [Train]",
                    leave=False, ncols=80)
        for X_b, y_b in pbar:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimiseur.zero_grad()
            sorties = modele(X_b)
            perte   = critere(sorties, y_b)
            perte.backward()
            optimiseur.step()

            loss_t    += perte.item() * X_b.size(0)
            correct_t += (sorties.argmax(1) == y_b).sum().item()
            n_t       += X_b.size(0)
            pbar.set_postfix({'loss': f"{perte.item():.4f}"})

        scheduler.step()

        # -- Validation ----------------------------------------------------
        modele.eval()
        loss_v, correct_v, n_v = 0.0, 0, 0

        with torch.no_grad():
            for X_b, y_b in loader_val:
                X_b, y_b = X_b.to(device), y_b.to(device)
                s = modele(X_b)
                loss_v    += critere(s, y_b).item() * X_b.size(0)
                correct_v += (s.argmax(1) == y_b).sum().item()
                n_v       += X_b.size(0)

        tl = loss_t / n_t; ta = correct_t / n_t
        vl = loss_v / n_v; va = correct_v / n_v

        historique['train_loss'].append(tl)
        historique['val_loss'].append(vl)
        historique['train_acc'].append(ta)
        historique['val_acc'].append(va)

        if va > meilleure_acc:
            meilleure_acc = va
            torch.save(modele.state_dict(), os.path.join(BASE_DIR, 'lenet5_best.pth'))

        print(f"  Epoch {epoch:2d}/{nb_epochs} | "
              f"Train Loss: {tl:.4f}, Acc: {ta*100:.2f}% | "
              f"Val Loss: {vl:.4f}, Acc: {va*100:.2f}%")

    print(f"\n  Meilleure Val Acc : {meilleure_acc*100:.2f}%")
    return historique


# -----------------------------------------------------------------------------
# 4. Visualisation des feature maps
# -----------------------------------------------------------------------------

def visualiser_feature_maps(modele, loader_test, device='cpu'):
    """
    Visualise les cartes de caractéristiques (feature maps) pour une image MNIST.
    Permet de comprendre ce que le CNN "voit" à chaque couche.
    """
    modele.eval()
    # Récupération d'une image de test
    X_batch, y_batch = next(iter(loader_test))
    img = X_batch[0:1].to(device)   # Une seule image : (1, 1, 28, 28)
    label = y_batch[0].item()

    with torch.no_grad():
        fm1, fm1p, fm2, fm2p, fm_1x1 = modele.extraire_feature_maps(img)

    def plot_feature_maps(feature_map, titre, ax_row, axes, max_canaux=6):
        """Affiche les N premiers canaux d'une feature map."""
        fm_np = feature_map.squeeze(0).cpu().numpy()
        n = min(fm_np.shape[0], max_canaux)
        for i in range(n):
            axes[ax_row][i].imshow(fm_np[i], cmap='viridis')
            axes[ax_row][i].axis('off')
        axes[ax_row][0].set_ylabel(titre, fontsize=10, fontweight='bold')
        for i in range(n, max_canaux):
            axes[ax_row][i].axis('off')

    fig, axes = plt.subplots(5, 7, figsize=(18, 12))

    # Image originale
    axes[0][0].imshow(X_batch[0].squeeze().numpy(), cmap='gray')
    axes[0][0].set_title(f'Input\n(Label: {label})', fontsize=10)
    axes[0][0].axis('off')
    for i in range(1, 7):
        axes[0][i].axis('off')
    axes[0][0].set_ylabel('Entrée', fontsize=10, fontweight='bold')

    plot_feature_maps(fm1,   f'Conv1\n{tuple(fm1.shape[1:])}',   1, axes)
    plot_feature_maps(fm1p,  f'Pool1\n{tuple(fm1p.shape[1:])}',  2, axes)
    plot_feature_maps(fm2,   f'Conv2\n{tuple(fm2.shape[1:])}',   3, axes)
    plot_feature_maps(fm_1x1,f'Conv1×1\n{tuple(fm_1x1.shape[1:])}', 4, axes)

    for i in range(6):
        axes[0][i+1].axis('off')

    plt.suptitle(f'Feature Maps LeNet-5 - Chiffre "{label}"',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    chemin_fm = os.path.join(BASE_DIR, 'feature_maps.png')
    plt.savefig(chemin_fm, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Feature maps sauvegardées : {chemin_fm}")


def tracer_courbes(historique, titre="LeNet-5"):
    """Trace les courbes d'apprentissage."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(historique['train_loss']) + 1)

    ax1.plot(epochs, historique['train_loss'], 'b-',  label='Train', linewidth=2)
    ax1.plot(epochs, historique['val_loss'],   'r--', label='Val',   linewidth=2)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title(f'{titre} - Loss', fontsize=13, fontweight='bold')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [a*100 for a in historique['train_acc']], 'b-',  label='Train', linewidth=2)
    ax2.plot(epochs, [a*100 for a in historique['val_acc']],   'r--', label='Val',   linewidth=2)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
    ax2.set_title(f'{titre} - Accuracy', fontsize=13, fontweight='bold')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    chemin_c = os.path.join(BASE_DIR, 'courbes_lenet.png')
    plt.savefig(chemin_c, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Courbes sauvegardées : {chemin_c}")


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")

    loader_train, loader_val, loader_test = charger_mnist(batch_size=64)

    modele = LeNet5(nb_classes=10, dropout=0.3)
    print(f"\n  Architecture LeNet-5 :")
    print(f"  {modele}")
    nb_params = sum(p.numel() for p in modele.parameters())
    print(f"\n  Paramètres totaux : {nb_params:,}")

    historique = entrainer_lenet(
        modele, loader_train, loader_val,
        nb_epochs=10, lr=0.001, device=str(device)
    )

    tracer_courbes(historique)
    visualiser_feature_maps(modele, loader_test, device=str(device))

    print("\n  [OK] cnn_lenet.py exécuté avec succès.")
