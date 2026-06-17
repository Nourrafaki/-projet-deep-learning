"""
=============================================================================
PARTIE III - RNN : Modèles RNN, LSTM, GRU pour l'analyse de sentiment
Dataset : IMDb (version synthétique)
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
Contenu :
  - RNN simple (nn.RNN)
  - LSTM (nn.LSTM)
  - GRU (nn.GRU)
  - Explication et illustration du BPTT (Backpropagation Through Time)
  - Gradient clipping (torch.nn.utils.clip_grad_norm_)
  - Calcul de la perplexité
  - Comparaison : stabilité, performance, temps d'entraînement
=============================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep_text import pipeline_imdb, PAD_IDX

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# 1. Modèle générique de classification de sentiment
# -----------------------------------------------------------------------------

class ModeleSentiment(nn.Module):
    """
    Modèle de classification de sentiment avec RNN/LSTM/GRU.
    Architecture :
      Embedding → [RNN | LSTM | GRU] → Dernier état caché → FC → Sortie
    """

    def __init__(self, taille_vocab, dim_embedding=64, dim_cachee=128,
                 nb_couches=2, nb_classes=2, type_rnn='lstm',
                 dropout=0.3, bidirectionnel=False):
        """
        Args:
            type_rnn : 'rnn', 'lstm', ou 'gru'
            bidirectionnel : si True, utilise un RNN bidirectionnel
        """
        super(ModeleSentiment, self).__init__()

        self.type_rnn       = type_rnn.lower()
        self.dim_cachee     = dim_cachee
        self.nb_couches     = nb_couches
        self.bidirectionnel = bidirectionnel
        self.nb_directions  = 2 if bidirectionnel else 1

        # Couche d'embedding : convertit les indices en vecteurs denses
        # padding_idx=PAD_IDX : les tokens <PAD> ont un gradient nul
        self.embedding = nn.Embedding(
            num_embeddings=taille_vocab,
            embedding_dim=dim_embedding,
            padding_idx=PAD_IDX
        )

        # Couche récurrente (RNN / LSTM / GRU)
        params_rnn = dict(
            input_size=dim_embedding,
            hidden_size=dim_cachee,
            num_layers=nb_couches,
            batch_first=True,      # (batch, seq, features)
            dropout=dropout if nb_couches > 1 else 0.0,
            bidirectional=bidirectionnel
        )

        if self.type_rnn == 'rnn':
            self.rnn = nn.RNN(**params_rnn, nonlinearity='tanh')
        elif self.type_rnn == 'lstm':
            self.rnn = nn.LSTM(**params_rnn)
        elif self.type_rnn == 'gru':
            self.rnn = nn.GRU(**params_rnn)
        else:
            raise ValueError(f"type_rnn doit être 'rnn', 'lstm' ou 'gru', pas '{type_rnn}'")

        # Couche de classification finale
        dim_fc = dim_cachee * self.nb_directions
        self.dropout_fc = nn.Dropout(dropout)
        self.fc = nn.Linear(dim_fc, nb_classes)

    def forward(self, x, masque=None):
        """
        Args:
            x      : indices de tokens (batch, seq_len)
            masque : masque de padding (batch, seq_len) - optionnel

        Returns:
            logits : (batch, nb_classes)
        """
        # Embedding : (batch, seq_len) → (batch, seq_len, dim_embedding)
        emb = self.embedding(x)
        emb = self.dropout_fc(emb)

        # Passage dans la couche récurrente
        if self.type_rnn == 'lstm':
            # LSTM retourne : (sortie, (état_caché, état_cellule))
            sortie, (h_n, c_n) = self.rnn(emb)
        else:
            # RNN et GRU retournent : (sortie, état_caché)
            sortie, h_n = self.rnn(emb)

        # Extraction du dernier état caché (couche du dessus)
        # h_n : (nb_couches * nb_directions, batch, dim_cachee)
        if self.bidirectionnel:
            # Concaténation des deux directions
            h_finale = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h_finale = h_n[-1]   # (batch, dim_cachee)

        # Classification
        h_finale = self.dropout_fc(h_finale)
        logits   = self.fc(h_finale)    # (batch, nb_classes)
        return logits


# -----------------------------------------------------------------------------
# 2. Explication du BPTT (Backpropagation Through Time)
# -----------------------------------------------------------------------------

def illustrer_bptt():
    """
    Illustre et explique la Backpropagation Through Time (BPTT).

    Dans un RNN, la même matrice de poids W est utilisée à chaque pas de temps.
    Le BPTT "déroule" le RNN dans le temps pour calculer les gradients :

      h_t = tanh(W_hh * h_{t-1} + W_xh * x_t + b)

    Le gradient ∂L/∂W est la somme des gradients locaux sur tous les pas de temps.
    Cela peut causer deux problèmes :
      1. Vanishing gradient : les gradients s'approchent de 0 (séquences longues)
      2. Exploding gradient : les gradients explosent
    Solution : gradient clipping pour (2), LSTM/GRU pour (1).
    """
    print(f"\n{'='*70}")
    print("  BPTT - Backpropagation Through Time")
    print(f"{'='*70}")

    T = 20   # Longueur de la séquence

    # Simulation du gradient qui se propage dans le temps
    # Pour un RNN simple : ∂h_t/∂h_{t-k} = W^k * diag(f'(h))
    # On simule la norme du gradient à chaque pas

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for label, W_norme, couleur in [
        ("RNN (W_norme=1.5) - Explosion",  1.5, '#e74c3c'),
        ("RNN (W_norme=0.6) - Vanishment", 0.6, '#3498db'),
        ("RNN (W_norme=1.0) - Stable",     1.0, '#2ecc71'),
    ]:
        norme_gradient = [W_norme**t for t in range(T)]
        axes[0].semilogy(range(T), norme_gradient, label=label,
                         color=couleur, linewidth=2, marker='o', markersize=4)

    axes[0].set_xlabel('Pas de temps en arrière')
    axes[0].set_ylabel('Norme du gradient (log)')
    axes[0].set_title('Problème de Gradient (BPTT)', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=1, color='black', linestyle='--', alpha=0.5)

    # Comparaison gradient clipping
    axes[1].axhline(y=1.0, color='green', linestyle='--', linewidth=2,
                    label='Seuil (clip_value=1.0)')
    norms_avant = np.abs(np.random.randn(30) * 3 + 0.5)
    norms_apres = np.minimum(norms_avant, 1.0)
    axes[1].bar(range(len(norms_avant)), norms_avant, alpha=0.4,
                color='#e74c3c', label='Avant clipping')
    axes[1].bar(range(len(norms_apres)), norms_apres, alpha=0.8,
                color='#2ecc71', label='Après clipping')
    axes[1].set_xlabel('Paramètre')
    axes[1].set_ylabel('Norme du gradient')
    axes[1].set_title('Gradient Clipping', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    chemin_bptt = os.path.join(BASE_DIR, 'bptt_illustration.png')
    plt.savefig(chemin_bptt, dpi=150, bbox_inches='tight')
    plt.close()

    print("""
  BPTT - Principe :
  -----------------
  Un RNN traite une séquence (x_1, x_2, ..., x_T) pas à pas :
    h_t = tanh(W_hh·h_{t-1} + W_xh·x_t + b)

  Lors de la rétropropagation, les gradients doivent traverser
  T pas de temps : c'est le "déroulage" (unrolling).

  Problèmes :
    • Vanishing gradient : si ||W_hh|| < 1, le gradient → 0
      → Le RNN "oublie" les informations lointaines
      → Solution : LSTM / GRU (portes pour contrôler le flux)

    • Exploding gradient : si ||W_hh|| > 1, le gradient → ∞
      → Instabilité de l'entraînement
      → Solution : Gradient Clipping (torch.nn.utils.clip_grad_norm_)

  BPTT tronqué (TBPTT) :
    On limite le déroulage à k pas pour les longues séquences.
    Compromise entre précision du gradient et coût de calcul.
    """)

    print(f"  Graphique BPTT sauvegardé : {chemin_bptt}")


# -----------------------------------------------------------------------------
# 3. Calcul de la perplexité
# -----------------------------------------------------------------------------

def calculer_perplexite(loss_moyenne):
    """
    La perplexité mesure à quel point un modèle de langage est "surpris" par le texte.
    Perplexité = exp(CrossEntropyLoss) = 2^entropy

    Plus la perplexité est basse, mieux le modèle prédit la séquence.
    Un modèle parfait a une perplexité de 1.
    """
    return np.exp(loss_moyenne)


# -----------------------------------------------------------------------------
# 4. Boucle d'entraînement avec gradient clipping
# -----------------------------------------------------------------------------

def entrainer_rnn(modele, loader_train, loader_val,
                  nb_epochs=10, lr=0.001, clip_grad=1.0, device='cpu'):
    """
    Entraîne un modèle RNN/LSTM/GRU avec gradient clipping.

    Le gradient clipping évite l'explosion des gradients en normalisant
    le gradient global si sa norme dépasse un seuil.
    """
    modele = modele.to(device)
    critere    = nn.CrossEntropyLoss()
    optimiseur = optim.Adam(modele.parameters(), lr=lr)

    historique = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  [],
        'perplexite': []
    }
    norms_gradient = []   # Pour illustrer l'effet du clipping

    for epoch in range(1, nb_epochs + 1):
        # -- Train ---------------------------------------------------------
        modele.train()
        loss_t, correct_t, n_t = 0.0, 0, 0

        for sequences, masques, labels in loader_train:
            sequences = sequences.to(device)
            labels    = labels.to(device)

            optimiseur.zero_grad()
            logits = modele(sequences)
            perte  = critere(logits, labels)
            perte.backward()

            # -- Gradient Clipping -----------------------------------------
            # Calcule la norme totale du gradient avant clipping
            norme_avant = 0.0
            for p in modele.parameters():
                if p.grad is not None:
                    norme_avant += p.grad.data.norm(2).item() ** 2
            norme_avant = norme_avant ** 0.5
            norms_gradient.append(norme_avant)

            # Clip : si norme > clip_grad, on divise tous les gradients par
            # (norme / clip_grad) pour ramener la norme à clip_grad
            torch.nn.utils.clip_grad_norm_(modele.parameters(), clip_grad)

            optimiseur.step()

            loss_t    += perte.item() * sequences.size(0)
            correct_t += (logits.argmax(1) == labels).sum().item()
            n_t       += sequences.size(0)

        # -- Validation ----------------------------------------------------
        modele.eval()
        loss_v, correct_v, n_v = 0.0, 0, 0

        with torch.no_grad():
            for sequences, masques, labels in loader_val:
                sequences = sequences.to(device)
                labels    = labels.to(device)
                logits    = modele(sequences)
                loss_v    += critere(logits, labels).item() * sequences.size(0)
                correct_v += (logits.argmax(1) == labels).sum().item()
                n_v       += sequences.size(0)

        tl = loss_t / n_t; ta = correct_t / n_t
        vl = loss_v / n_v; va = correct_v / n_v
        perp = calculer_perplexite(vl)

        historique['train_loss'].append(tl)
        historique['val_loss'].append(vl)
        historique['train_acc'].append(ta)
        historique['val_acc'].append(va)
        historique['perplexite'].append(perp)

        print(f"  Epoch {epoch:2d}/{nb_epochs} | "
              f"Train Loss: {tl:.4f}, Acc: {ta*100:.1f}% | "
              f"Val Loss: {vl:.4f}, Acc: {va*100:.1f}% | "
              f"Perplexité: {perp:.2f}")

    return historique, norms_gradient


# -----------------------------------------------------------------------------
# 5. Comparaison RNN vs LSTM vs GRU
# -----------------------------------------------------------------------------

def comparer_modeles_rnn(loader_train, loader_val, taille_vocab,
                          nb_epochs=10, device='cpu'):
    """
    Entraîne et compare RNN, LSTM et GRU sur les mêmes données.
    Évalue : accuracy finale, stabilité (variance de la val_loss), temps.
    """
    types_rnn = ['rnn', 'lstm', 'gru']
    tous_historiques = {}
    tous_temps = {}
    tous_params = {}

    print(f"\n{'='*70}")
    print(f"  COMPARAISON RNN vs LSTM vs GRU")
    print(f"{'='*70}")

    for type_rnn in types_rnn:
        print(f"\n  -- {type_rnn.upper()} --------------------------------------")
        modele = ModeleSentiment(
            taille_vocab   = taille_vocab,
            dim_embedding  = 64,
            dim_cachee     = 128,
            nb_couches     = 2,
            nb_classes     = 2,
            type_rnn       = type_rnn,
            dropout        = 0.3
        )
        nb_params = sum(p.numel() for p in modele.parameters())
        tous_params[type_rnn] = nb_params
        print(f"  Paramètres : {nb_params:,}")

        debut = time.time()
        hist, _ = entrainer_rnn(
            modele, loader_train, loader_val,
            nb_epochs=nb_epochs, lr=0.001, clip_grad=1.0, device=device
        )
        temps = time.time() - debut

        tous_historiques[type_rnn] = hist
        tous_temps[type_rnn] = temps
        print(f"  Temps total : {temps:.1f}s")

    # -- Tableau récapitulatif ---------------------------------------------
    print(f"\n{'='*70}")
    print(f"  RÉSULTATS COMPARATIFS")
    print(f"{'-'*70}")
    print(f"  {'Modèle':<8} {'Val Acc':<12} {'Perplexité':<14} "
          f"{'Stabilité':<15} {'Temps (s)':<12} {'Params'}")
    print(f"{'-'*70}")

    for t in types_rnn:
        hist  = tous_historiques[t]
        acc   = max(hist['val_acc']) * 100
        perp  = hist['perplexite'][-1]
        # Stabilité = écart-type de la val_loss sur les 5 dernières epochs
        stab  = np.std(hist['val_loss'][-5:])
        temps = tous_temps[t]
        par   = tous_params[t]
        print(f"  {t.upper():<8} {acc:<12.2f} {perp:<14.3f} "
              f"{stab:<15.4f} {temps:<12.1f} {par:,}")

    print(f"{'-'*70}")
    print("""
  Interprétation :
    • RNN simple   : rapide, mais souffre du vanishing gradient sur longues séquences
    • LSTM         : plus de paramètres (portes d'entrée/oubli/sortie + cellule),
                     excellent pour les dépendances longues
    • GRU          : compromis entre RNN et LSTM, moins de paramètres que LSTM,
                     souvent similaire en performance
    """)

    # -- Visualisation -----------------------------------------------------
    visualiser_comparaison(tous_historiques, tous_temps)
    return tous_historiques


def visualiser_comparaison(historiques, temps):
    """Visualise la comparaison RNN vs LSTM vs GRU."""
    couleurs = {'rnn': '#e74c3c', 'lstm': '#3498db', 'gru': '#2ecc71'}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Comparaison RNN vs LSTM vs GRU', fontsize=14, fontweight='bold')

    for type_rnn, hist in historiques.items():
        epochs = range(1, len(hist['val_loss']) + 1)
        c = couleurs[type_rnn]
        axes[0].plot(epochs, hist['val_loss'],   color=c, label=type_rnn.upper(), linewidth=2)
        axes[1].plot(epochs, [a*100 for a in hist['val_acc']], color=c, label=type_rnn.upper(), linewidth=2)
        axes[2].plot(epochs, hist['perplexite'], color=c, label=type_rnn.upper(), linewidth=2)

    for ax, titre, ylabel in zip(
        axes,
        ['Val Loss', 'Val Accuracy (%)', 'Perplexité'],
        ['Loss', 'Accuracy (%)', 'Perplexité']
    ):
        ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel)
        ax.set_title(titre, fontsize=12, fontweight='bold')
        ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    chemin_comp = os.path.join(BASE_DIR, 'comparaison_rnn_lstm_gru.png')
    plt.savefig(chemin_comp, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Graphique sauvegardé : {chemin_comp}")


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")

    # Illustration du BPTT
    illustrer_bptt()

    # Chargement des données
    loader_train, loader_val, loader_test, vocab = pipeline_imdb(
        nb_exemples=2000, batch_size=32
    )

    # Comparaison des 3 architectures
    historiques = comparer_modeles_rnn(
        loader_train, loader_val,
        taille_vocab=len(vocab),
        nb_epochs=10,
        device=str(device)
    )

    print("\n  [OK] rnn_models.py exécuté avec succès.")
