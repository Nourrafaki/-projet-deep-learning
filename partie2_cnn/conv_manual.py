"""
=============================================================================
PARTIE II - CNN : Convolution manuelle et comparaison PyTorch
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
Contenu :
  - Corrélation croisée 2D implémentée manuellement (sans PyTorch)
  - Max-pooling et Average-pooling manuels
  - Comparaison avec nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d
  - Calcul et affichage des tailles de sortie
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# 1. Corrélation croisée 2D manuelle
# -----------------------------------------------------------------------------

def correlation_croisee_2d(X, K, stride=1, padding=0):
    """
    Corrélation croisée 2D implémentée manuellement avec NumPy.

    La convolution classique implique un retournement du noyau, mais en deep
    learning on utilise en réalité la corrélation croisée (sans retournement).
    PyTorch fait de même avec nn.Conv2d.

    Args:
        X       : Image 2D de taille (H, W)
        K       : Noyau (filtre) de taille (kH, kW)
        stride  : Pas de déplacement du filtre
        padding : Nombre de zéros ajoutés de chaque côté

    Returns:
        Y : Carte de caractéristiques de taille (H_out, W_out)
          où H_out = (H + 2*padding - kH) // stride + 1
    """
    H,  W  = X.shape
    kH, kW = K.shape

    # Ajout du padding (zéros autour de l'image)
    if padding > 0:
        X = np.pad(X, pad_width=padding, mode='constant', constant_values=0)
        H, W = X.shape

    # Dimensions de sortie
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1

    Y = np.zeros((H_out, W_out))

    # Boucle principale : glissement du filtre sur l'image
    for i in range(H_out):
        for j in range(W_out):
            # Extraction de la fenêtre de taille (kH, kW)
            fenetre = X[i*stride : i*stride + kH,
                        j*stride : j*stride + kW]
            # Produit élément par élément + somme = un scalaire
            Y[i, j] = np.sum(fenetre * K)

    return Y


def conv_2d_multicanal(X, K, stride=1, padding=0):
    """
    Corrélation croisée 2D avec plusieurs canaux d'entrée et plusieurs filtres.

    Args:
        X : Entrée de taille (C_in, H, W)
        K : Noyaux de taille (C_out, C_in, kH, kW)

    Returns:
        Y : Sortie de taille (C_out, H_out, W_out)
    """
    C_out, C_in, kH, kW = K.shape
    _, H, W = X.shape
    H_out = (H + 2*padding - kH) // stride + 1
    W_out = (W + 2*padding - kW) // stride + 1
    Y = np.zeros((C_out, H_out, W_out))

    for o in range(C_out):       # Pour chaque filtre de sortie
        for c in range(C_in):    # Somme sur tous les canaux d'entrée
            Y[o] += correlation_croisee_2d(X[c], K[o, c], stride, padding)

    return Y


# -----------------------------------------------------------------------------
# 2. Max-pooling manuel
# -----------------------------------------------------------------------------

def max_pooling_2d(X, taille_fenetre=2, stride=2):
    """
    Max-pooling 2D : prend le maximum dans chaque fenêtre.
    Réduit la résolution spatiale tout en conservant les caractéristiques saillantes.
    """
    H, W = X.shape
    kH = kW = taille_fenetre

    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1
    Y = np.zeros((H_out, W_out))

    for i in range(H_out):
        for j in range(W_out):
            fenetre = X[i*stride : i*stride + kH,
                        j*stride : j*stride + kW]
            Y[i, j] = np.max(fenetre)   # Maximum de la fenêtre

    return Y


# -----------------------------------------------------------------------------
# 3. Average-pooling manuel
# -----------------------------------------------------------------------------

def avg_pooling_2d(X, taille_fenetre=2, stride=2):
    """
    Average-pooling 2D : prend la moyenne dans chaque fenêtre.
    Donne une représentation plus lisse que le max-pooling.
    """
    H, W = X.shape
    kH = kW = taille_fenetre

    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1
    Y = np.zeros((H_out, W_out))

    for i in range(H_out):
        for j in range(W_out):
            fenetre = X[i*stride : i*stride + kH,
                        j*stride : j*stride + kW]
            Y[i, j] = np.mean(fenetre)   # Moyenne de la fenêtre

    return Y


# -----------------------------------------------------------------------------
# 4. Formule de calcul de la taille de sortie
# -----------------------------------------------------------------------------

def calculer_taille_sortie(H_in, W_in, kH, kW, stride=1, padding=0,
                            dilation=1, operation="Conv"):
    """
    Calcule les dimensions de sortie selon la formule officielle PyTorch :
      H_out = floor((H_in + 2*padding - dilation*(kH-1) - 1) / stride + 1)
    """
    H_out = int((H_in + 2*padding - dilation*(kH - 1) - 1) / stride + 1)
    W_out = int((W_in + 2*padding - dilation*(kW - 1) - 1) / stride + 1)

    print(f"  {operation:<15} : ({H_in}×{W_in}) → ({H_out}×{W_out})"
          f" | kernel=({kH}×{kW}), stride={stride}, padding={padding}")
    return H_out, W_out


# -----------------------------------------------------------------------------
# 5. Comparaison implémentation manuelle vs PyTorch
# -----------------------------------------------------------------------------

def comparer_avec_pytorch():
    """
    Vérifie que notre implémentation manuelle donne le même résultat que PyTorch.
    """
    np.random.seed(42)
    torch.manual_seed(42)

    # Image test : 1 canal, 8×8
    img_np = np.random.randn(8, 8).astype(np.float32)
    img_torch = torch.FloatTensor(img_np).unsqueeze(0).unsqueeze(0)  # (1,1,8,8)

    # Filtre de Sobel (détection de contours verticaux)
    filtre_np = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=np.float32)

    # -- Implémentation manuelle -------------------------------------------
    sortie_manuelle = correlation_croisee_2d(img_np, filtre_np, stride=1, padding=0)

    # -- PyTorch -----------------------------------------------------------
    conv_layer = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=0, bias=False)
    # On injecte manuellement notre filtre dans la couche PyTorch
    with torch.no_grad():
        conv_layer.weight.copy_(
            torch.FloatTensor(filtre_np).unsqueeze(0).unsqueeze(0)
        )
    sortie_pytorch = conv_layer(img_torch).squeeze().detach().numpy()

    # -- Comparaison -------------------------------------------------------
    diff_max = np.max(np.abs(sortie_manuelle - sortie_pytorch))
    print(f"\n{'='*60}")
    print(f"  COMPARAISON : Manuel vs PyTorch (Conv2D)")
    print(f"{'='*60}")
    print(f"  Image entrée      : {img_np.shape}")
    print(f"  Filtre            : {filtre_np.shape} (Sobel vertical)")
    print(f"  Sortie manuelle   : {sortie_manuelle.shape}")
    print(f"  Sortie PyTorch    : {sortie_pytorch.shape}")
    print(f"  Différence max    : {diff_max:.8f}")
    print(f"  Identiques        : {'OUI ✓' if diff_max < 1e-4 else 'NON ✗'}")

    # -- Max-pooling -------------------------------------------------------
    pool_np = np.random.randn(6, 6).astype(np.float32)
    pool_torch = torch.FloatTensor(pool_np).unsqueeze(0).unsqueeze(0)

    max_manuel  = max_pooling_2d(pool_np, taille_fenetre=2, stride=2)
    avg_manuel  = avg_pooling_2d(pool_np, taille_fenetre=2, stride=2)

    max_layer = nn.MaxPool2d(kernel_size=2, stride=2)
    avg_layer = nn.AvgPool2d(kernel_size=2, stride=2)

    max_pytorch = max_layer(pool_torch).squeeze().detach().numpy()
    avg_pytorch = avg_layer(pool_torch).squeeze().detach().numpy()

    diff_max_pool = np.max(np.abs(max_manuel - max_pytorch))
    diff_avg_pool = np.max(np.abs(avg_manuel - avg_pytorch))

    print(f"\n  Max-pooling différence : {diff_max_pool:.8f} "
          f"({'OK ✓' if diff_max_pool < 1e-4 else 'ERREUR ✗'})")
    print(f"  Avg-pooling différence : {diff_avg_pool:.8f} "
          f"({'OK ✓' if diff_avg_pool < 1e-4 else 'ERREUR ✗'})")

    return sortie_manuelle, sortie_pytorch, img_np, filtre_np


# -----------------------------------------------------------------------------
# 6. Visualisation
# -----------------------------------------------------------------------------

def visualiser_convolution(img_np, filtre_np, sortie_manuelle, sortie_pytorch):
    """Visualise l'image, le filtre et les deux sorties côte à côte."""
    fig = plt.figure(figsize=(16, 4))
    gs  = gridspec.GridSpec(1, 4, figure=fig)

    titres   = ["Image d'entrée", "Filtre (Sobel)", "Sortie manuelle", "Sortie PyTorch"]
    donnees  = [img_np, filtre_np, sortie_manuelle, sortie_pytorch]
    cmaps    = ['gray', 'RdBu', 'gray', 'gray']

    for idx, (titre, data, cmap) in enumerate(zip(titres, donnees, cmaps)):
        ax = fig.add_subplot(gs[idx])
        im = ax.imshow(data, cmap=cmap)
        ax.set_title(titre, fontsize=11, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle('Corrélation Croisée 2D : Manuel vs PyTorch', fontsize=14, fontweight='bold')
    plt.tight_layout()
    chemin = os.path.join(BASE_DIR, 'convolution_comparaison.png')
    plt.savefig(chemin, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Graphique sauvegardé : {chemin}")


def afficher_tailles_sortie():
    """Démontre la formule de calcul des tailles de sortie pour différentes configs."""
    print(f"\n{'='*60}")
    print(f"  CALCUL DES TAILLES DE SORTIE")
    print(f"{'='*60}")
    configs = [
        # (H_in, W_in, kH, kW, stride, padding, label)
        (28, 28, 3, 3, 1, 0, "Conv 3×3 (MNIST, pas de padding)"),
        (28, 28, 3, 3, 1, 1, "Conv 3×3 (MNIST, same padding)"),
        (28, 28, 5, 5, 1, 0, "Conv 5×5 (LeNet-5)"),
        (14, 14, 2, 2, 2, 0, "MaxPool 2×2 stride=2"),
        (28, 28, 3, 3, 2, 0, "Conv 3×3 stride=2"),
    ]
    for (H, W, kH, kW, s, p, label) in configs:
        print(f"\n  [{label}]")
        calculer_taille_sortie(H, W, kH, kW, stride=s, padding=p)


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  CONVOLUTION MANUELLE - EMSI Deep Learning")
    print("=" * 60)

    # Comparaison manuelle vs PyTorch
    sortie_m, sortie_p, img, filtre = comparer_avec_pytorch()

    # Visualisation
    visualiser_convolution(img, filtre, sortie_m, sortie_p)

    # Tailles de sortie
    afficher_tailles_sortie()

    print("\n  [OK] conv_manual.py exécuté avec succès.")
