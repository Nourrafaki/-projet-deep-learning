"""
=============================================================================
PARTIE III - Seq2Seq : Traduction Français → Anglais
Dataset : Tatoeba fra-eng
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
Contenu :
  - Encodeur RNN/LSTM
  - Décodeur RNN/LSTM
  - Teacher Forcing
  - Décodage Glouton (Greedy Search)
  - Beam Search (beam_size >= 3)
  - Score BLEU
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import math
from collections import Counter
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep_text import (
    pipeline_traduction, PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# 1. Encodeur
# -----------------------------------------------------------------------------

class Encodeur(nn.Module):
    """
    Encodeur du système Seq2Seq.
    Lit la phrase source et produit un état caché résumant son contenu.
    Architecture : Embedding → LSTM → État caché (contexte)
    """

    def __init__(self, taille_vocab_src, dim_embedding=128, dim_cachee=256,
                 nb_couches=2, dropout=0.3):
        super(Encodeur, self).__init__()

        self.embedding = nn.Embedding(
            taille_vocab_src, dim_embedding, padding_idx=PAD_IDX
        )
        self.lstm = nn.LSTM(
            input_size=dim_embedding,
            hidden_size=dim_cachee,
            num_layers=nb_couches,
            batch_first=True,
            dropout=dropout if nb_couches > 1 else 0.0,
            bidirectional=False
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        """
        Args:
            src : (batch, src_len) indices de tokens source

        Returns:
            sorties : (batch, src_len, dim_cachee)
            h_n     : (nb_couches, batch, dim_cachee)
            c_n     : (nb_couches, batch, dim_cachee)
        """
        emb = self.dropout(self.embedding(src))
        sorties, (h_n, c_n) = self.lstm(emb)
        return sorties, h_n, c_n


# -----------------------------------------------------------------------------
# 2. Décodeur
# -----------------------------------------------------------------------------

class Decodeur(nn.Module):
    """
    Décodeur du système Seq2Seq.
    Génère la séquence cible un token à la fois, conditionné par l'état de l'encodeur.
    Architecture : Embedding → LSTM → FC → Distribution de probabilité
    """

    def __init__(self, taille_vocab_tgt, dim_embedding=128, dim_cachee=256,
                 nb_couches=2, dropout=0.3):
        super(Decodeur, self).__init__()

        self.taille_vocab = taille_vocab_tgt
        self.dim_cachee   = dim_cachee

        self.embedding = nn.Embedding(
            taille_vocab_tgt, dim_embedding, padding_idx=PAD_IDX
        )
        self.lstm = nn.LSTM(
            input_size=dim_embedding,
            hidden_size=dim_cachee,
            num_layers=nb_couches,
            batch_first=True,
            dropout=dropout if nb_couches > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc_out  = nn.Linear(dim_cachee, taille_vocab_tgt)

    def forward_step(self, token, h, c):
        """
        Décode un seul pas de temps.
        Args:
            token : (batch,) token courant (indice)
            h, c  : états cachés de l'LSTM

        Returns:
            logits    : (batch, taille_vocab_tgt)
            h_nouveau : nouvel état caché
            c_nouveau : nouvel état de cellule
        """
        # token : (batch,) → (batch, 1)
        token_emb = self.dropout(self.embedding(token.unsqueeze(1)))
        # sortie : (batch, 1, dim_cachee)
        sortie, (h_n, c_n) = self.lstm(token_emb, (h, c))
        # logits : (batch, taille_vocab)
        logits = self.fc_out(sortie.squeeze(1))
        return logits, h_n, c_n


# -----------------------------------------------------------------------------
# 3. Modèle Seq2Seq complet
# -----------------------------------------------------------------------------

class Seq2Seq(nn.Module):
    """
    Modèle Seq2Seq complet combinant l'encodeur et le décodeur.

    Teacher Forcing :
      Durant l'entraînement, on passe le vrai token cible au décodeur
      plutôt que sa propre prédiction. Cela accélère la convergence.
      Ratio teacher_forcing_ratio = 0.5 → on l'utilise 50% du temps.
    """

    def __init__(self, encodeur, decodeur, device='cpu'):
        super(Seq2Seq, self).__init__()
        self.encodeur = encodeur
        self.decodeur = decodeur
        self.device   = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        """
        Args:
            src                  : (batch, src_len)
            tgt                  : (batch, tgt_len) - tokens cibles (pour teacher forcing)
            teacher_forcing_ratio: probabilité d'utiliser le vrai token au pas suivant

        Returns:
            sorties : (batch, tgt_len, taille_vocab) - distribution sur le vocabulaire
        """
        batch_size, tgt_len = tgt.shape
        taille_vocab = self.decodeur.taille_vocab

        # Encodage de la séquence source
        _, h, c = self.encodeur(src)

        # Tenseur de sortie : on stocke les logits pour chaque pas de temps
        sorties = torch.zeros(batch_size, tgt_len, taille_vocab).to(self.device)

        # Premier token d'entrée : <SOS>
        token_courant = tgt[:, 0]   # (batch,)

        for t in range(1, tgt_len):
            logits, h, c = self.decodeur.forward_step(token_courant, h, c)
            sorties[:, t, :] = logits

            # Teacher Forcing : utiliser le vrai token ou la prédiction ?
            if random.random() < teacher_forcing_ratio:
                token_courant = tgt[:, t]           # Vrai token cible
            else:
                token_courant = logits.argmax(1)    # Prédiction du modèle

        return sorties


# -----------------------------------------------------------------------------
# 4. Décodage Glouton (Greedy Search)
# -----------------------------------------------------------------------------

def decoder_glouton(modele_seq2seq, src_tensor, vocab_tgt, max_len=50, device='cpu'):
    """
    Décodage glouton : à chaque pas de temps, on choisit le token avec
    la probabilité la plus élevée. Simple mais parfois sous-optimal.

    Args:
        src_tensor : (1, src_len) - une seule phrase source
        vocab_tgt  : vocabulaire de la langue cible

    Returns:
        tokens traduits (liste de mots)
    """
    modele_seq2seq.eval()
    src_tensor = src_tensor.to(device)

    with torch.no_grad():
        _, h, c = modele_seq2seq.encodeur(src_tensor)

    tokens_generes = []
    token_courant  = torch.LongTensor([SOS_IDX]).to(device)

    for _ in range(max_len):
        with torch.no_grad():
            logits, h, c = modele_seq2seq.decodeur.forward_step(token_courant, h, c)

        # Choisir le token avec la plus grande probabilité
        prob     = F.softmax(logits, dim=-1)
        token_id = prob.argmax(1).item()

        if token_id == EOS_IDX:
            break

        tokens_generes.append(token_id)
        token_courant = torch.LongTensor([token_id]).to(device)

    return vocab_tgt.decoder(tokens_generes)


# -----------------------------------------------------------------------------
# 5. Beam Search
# -----------------------------------------------------------------------------

def beam_search(modele_seq2seq, src_tensor, vocab_tgt,
                beam_size=3, max_len=50, device='cpu'):
    """
    Beam Search : explore les beam_size meilleures séquences à chaque pas.

    À chaque pas de temps, on garde les `beam_size` meilleures hypothèses
    selon leur score cumulé (log-probabilité). Nettement meilleur que le
    décodage glouton pour la qualité de traduction.

    Args:
        beam_size : nombre de faisceaux à maintenir (≥ 3 selon l'énoncé)

    Returns:
        meilleure séquence de tokens traduits
    """
    modele_seq2seq.eval()
    src_tensor = src_tensor.to(device)

    with torch.no_grad():
        _, h, c = modele_seq2seq.encodeur(src_tensor)

    # Structure d'un faisceau : (score_log, [tokens_générés], h, c)
    faisceaux = [(0.0, [SOS_IDX], h, c)]
    faisceaux_complets = []

    for _ in range(max_len):
        nouveaux_faisceaux = []

        for score, tokens, h_beam, c_beam in faisceaux:
            dernier_token = torch.LongTensor([tokens[-1]]).to(device)

            with torch.no_grad():
                logits, h_n, c_n = modele_seq2seq.decodeur.forward_step(
                    dernier_token, h_beam, c_beam
                )

            # Log-probabilités pour chaque token du vocabulaire
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

            # Sélectionner les beam_size meilleurs tokens
            top_log_probs, top_indices = log_probs.topk(beam_size)

            for log_prob, idx in zip(top_log_probs.tolist(), top_indices.tolist()):
                nouveau_score  = score + log_prob
                nouveaux_tokens = tokens + [idx]

                if idx == EOS_IDX:
                    # Séquence complète : normalisation par longueur
                    score_final = nouveau_score / len(nouveaux_tokens)
                    faisceaux_complets.append((score_final, nouveaux_tokens))
                else:
                    nouveaux_faisceaux.append(
                        (nouveau_score, nouveaux_tokens, h_n, c_n)
                    )

        # Garder uniquement les beam_size meilleurs faisceaux
        nouveaux_faisceaux.sort(key=lambda x: x[0], reverse=True)
        faisceaux = nouveaux_faisceaux[:beam_size]

        if not faisceaux:
            break

    # Si aucune séquence complète, prendre le meilleur faisceau actuel
    if not faisceaux_complets:
        meilleur = max(faisceaux, key=lambda x: x[0])
        tokens_finals = meilleur[1][1:]  # Enlever <SOS>
    else:
        faisceaux_complets.sort(key=lambda x: x[0], reverse=True)
        tokens_finals = faisceaux_complets[0][1][1:]  # Enlever <SOS>

    # Enlever <EOS> s'il est présent
    if EOS_IDX in tokens_finals:
        tokens_finals = tokens_finals[:tokens_finals.index(EOS_IDX)]

    return vocab_tgt.decoder(tokens_finals)


# -----------------------------------------------------------------------------
# 6. Score BLEU
# -----------------------------------------------------------------------------

def score_bleu(reference, hypothese, max_n=4):
    """
    Calcule le score BLEU (Bilingual Evaluation Understudy).

    BLEU mesure la similarité entre la traduction générée et la référence
    en comparant les n-grammes communs. Score entre 0 et 1 (1 = parfait).

    Args:
        reference : liste de tokens de référence (vérité terrain)
        hypothese : liste de tokens générés par le modèle
        max_n     : n-gramme maximum (généralement 4 pour BLEU-4)

    Returns:
        score BLEU entre 0 et 1
    """
    if len(hypothese) == 0:
        return 0.0

    # Pénalité de brièveté (Brevity Penalty)
    if len(hypothese) < len(reference):
        bp = math.exp(1 - len(reference) / len(hypothese))
    else:
        bp = 1.0

    scores_precision = []
    for n in range(1, max_n + 1):
        if len(hypothese) < n:
            break

        # n-grammes de l'hypothèse
        ngrams_hyp = Counter(
            tuple(hypothese[i:i+n]) for i in range(len(hypothese) - n + 1)
        )
        # n-grammes de la référence
        ngrams_ref = Counter(
            tuple(reference[i:i+n]) for i in range(len(reference) - n + 1)
        )

        # Nombre de n-grammes communs (clippé)
        nb_communs = sum(
            min(count, ngrams_ref[gram])
            for gram, count in ngrams_hyp.items()
        )
        nb_total   = sum(ngrams_hyp.values())

        precision = nb_communs / nb_total if nb_total > 0 else 0
        scores_precision.append(precision)

    if not scores_precision or min(scores_precision) == 0:
        return 0.0

    # Moyenne géométrique des précisions des n-grammes
    log_moyenne = sum(math.log(p) for p in scores_precision) / len(scores_precision)
    bleu = bp * math.exp(log_moyenne)
    return bleu


# -----------------------------------------------------------------------------
# 7. Boucle d'entraînement Seq2Seq
# -----------------------------------------------------------------------------

def entrainer_seq2seq(modele, loader_train, loader_val,
                      vocab_tgt, nb_epochs=30, lr=0.001, device='cpu'):
    """Entraîne le modèle Seq2Seq avec teacher forcing progressif."""
    modele = modele.to(device)
    critere    = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimiseur = optim.Adam(modele.parameters(), lr=lr)

    historique = {'train_loss': [], 'val_loss': [], 'bleu': []}

    print(f"\n{'='*60}")
    print(f"  ENTRAÎNEMENT Seq2Seq (Traduction fra → eng)")
    print(f"  Device : {device} | Epochs : {nb_epochs}")
    print(f"{'='*60}")

    for epoch in range(1, nb_epochs + 1):
        # Teacher forcing ratio décroit progressivement
        tf_ratio = max(0.3, 0.8 - epoch * 0.015)

        # -- Train ---------------------------------------------------------
        modele.train()
        loss_totale, n_batches = 0.0, 0

        for src, tgt_in, tgt_out, masque_src in loader_train:
            src     = src.to(device)
            tgt_in  = tgt_in.to(device)
            tgt_out = tgt_out.to(device)

            optimiseur.zero_grad()
            # sorties : (batch, tgt_len, vocab_tgt)
            sorties = modele(src, tgt_in, teacher_forcing_ratio=tf_ratio)

            # Reformatage pour CrossEntropyLoss
            # sorties : (batch * tgt_len, vocab_tgt)
            # cibles  : (batch * tgt_len)
            perte = critere(
                sorties[:, 1:, :].reshape(-1, sorties.size(-1)),
                tgt_out[:, 1:].reshape(-1)
            )
            perte.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            optimiseur.step()

            loss_totale += perte.item()
            n_batches   += 1

        # -- Validation ----------------------------------------------------
        modele.eval()
        val_loss, n_val = 0.0, 0

        with torch.no_grad():
            for src, tgt_in, tgt_out, masque_src in loader_val:
                src     = src.to(device)
                tgt_in  = tgt_in.to(device)
                tgt_out = tgt_out.to(device)
                sorties = modele(src, tgt_in, teacher_forcing_ratio=0.0)
                perte   = critere(
                    sorties[:, 1:, :].reshape(-1, sorties.size(-1)),
                    tgt_out[:, 1:].reshape(-1)
                )
                val_loss += perte.item()
                n_val    += 1

        tl = loss_totale / n_batches
        vl = val_loss    / max(n_val, 1)

        historique['train_loss'].append(tl)
        historique['val_loss'].append(vl)
        historique['bleu'].append(0.0)   # BLEU calculé après l'entraînement

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d}/{nb_epochs} | "
                  f"Train Loss: {tl:.4f} | Val Loss: {vl:.4f} | TF: {tf_ratio:.2f}")

    chemin_save = os.path.join(BASE_DIR, 'seq2seq_best.pth')
    torch.save(modele.state_dict(), chemin_save)
    print(f"  Modèle sauvegardé : {chemin_save}")
    return historique


# -----------------------------------------------------------------------------
# 8. Évaluation et démonstration
# -----------------------------------------------------------------------------

def evaluer_et_demonstrer(modele_seq2seq, paires_test, vocab_fr, vocab_en,
                           device='cpu', beam_size=3):
    """
    Évalue le modèle Seq2Seq avec décodage glouton et beam search.
    Calcule le score BLEU moyen.
    """
    from data_prep_text import tokeniser, EOS_IDX

    modele_seq2seq.eval()

    print(f"\n{'='*70}")
    print(f"  ÉVALUATION - Glouton vs Beam Search (beam_size={beam_size})")
    print(f"{'='*70}")

    bleu_glouton_total = 0.0
    bleu_beam_total    = 0.0
    nb_exemples        = min(10, len(paires_test))

    print(f"\n  {'Français':<30} {'Référence':<25} {'Glouton':<25} Beam Search")
    print(f"  {'-'*105}")

    for i in range(nb_exemples):
        src_txt, tgt_txt = paires_test[i]

        # Encodage de la source
        src_tokens  = tokeniser(src_txt, 'fr')
        src_indices = vocab_fr.encoder(src_tokens, ajouter_eos=True)
        src_tensor  = torch.LongTensor(src_indices).unsqueeze(0)

        # Référence (tokenisée)
        ref_tokens = tokeniser(tgt_txt, 'en')

        # Décodage glouton
        hyp_glouton = decoder_glouton(
            modele_seq2seq, src_tensor, vocab_en, device=device
        )
        hyp_glouton_filtree = [t for t in hyp_glouton
                                if t not in ('<PAD>', '<SOS>', '<EOS>', '<UNK>')]

        # Beam search
        hyp_beam = beam_search(
            modele_seq2seq, src_tensor, vocab_en,
            beam_size=beam_size, device=device
        )
        hyp_beam_filtree = [t for t in hyp_beam
                             if t not in ('<PAD>', '<SOS>', '<EOS>', '<UNK>')]

        # Score BLEU
        bleu_g = score_bleu(ref_tokens, hyp_glouton_filtree)
        bleu_b = score_bleu(ref_tokens, hyp_beam_filtree)
        bleu_glouton_total += bleu_g
        bleu_beam_total    += bleu_b

        src_court     = src_txt[:28]
        ref_court     = " ".join(ref_tokens)[:23]
        glouton_court = " ".join(hyp_glouton_filtree)[:23]
        beam_court    = " ".join(hyp_beam_filtree)[:23]

        print(f"  {src_court:<30} {ref_court:<25} {glouton_court:<25} {beam_court}")

    bleu_moy_g = bleu_glouton_total / nb_exemples
    bleu_moy_b = bleu_beam_total    / nb_exemples

    print(f"\n{'-'*70}")
    print(f"  BLEU moyen - Glouton  : {bleu_moy_g*100:.2f}%")
    print(f"  BLEU moyen - Beam Search (k={beam_size}) : {bleu_moy_b*100:.2f}%")
    print(f"{'-'*70}")
    print(f"""
  Note sur le BLEU score :
    • BLEU < 10%  : qualité très faible (traduction automatique naïve)
    • BLEU 10-30% : certaines phrases intelligibles
    • BLEU > 30%  : bonne qualité (systèmes commerciaux)
    • Score bas attendu ici : modèle mini entraîné sur ~50 paires seulement.
      Avec un grand corpus (100k+ paires), BLEU > 25% est atteignable.
    """)

    return bleu_moy_g, bleu_moy_b


def tracer_courbes_seq2seq(historique):
    """Trace les courbes d'apprentissage du Seq2Seq."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(historique['train_loss']) + 1)

    ax1.plot(epochs, historique['train_loss'], 'b-',  label='Train Loss', linewidth=2)
    ax1.plot(epochs, historique['val_loss'],   'r--', label='Val Loss',   linewidth=2)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title('Seq2Seq - Loss d\'entraînement', fontsize=12, fontweight='bold')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [math.exp(l) for l in historique['train_loss']], 'b-',
             label='Perplexité Train', linewidth=2)
    ax2.plot(epochs, [math.exp(l) for l in historique['val_loss']],   'r--',
             label='Perplexité Val',   linewidth=2)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Perplexité')
    ax2.set_title('Seq2Seq - Perplexité', fontsize=12, fontweight='bold')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    chemin_c = os.path.join(BASE_DIR, 'courbes_seq2seq.png')
    plt.savefig(chemin_c, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Courbes sauvegardées : {chemin_c}")


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import random as rng
    from data_prep_text import PAIRES_TRADUCTION, tokeniser

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")

    # Chargement des données
    (loader_train, loader_val, loader_test,
     vocab_fr, vocab_en) = pipeline_traduction(batch_size=8)

    # Hyperparamètres
    DIM_EMB  = 64
    DIM_CACHE = 128
    NB_COUCHES = 2
    DROPOUT    = 0.3

    # Construction du modèle
    encodeur = Encodeur(
        taille_vocab_src=len(vocab_fr),
        dim_embedding=DIM_EMB,
        dim_cachee=DIM_CACHE,
        nb_couches=NB_COUCHES,
        dropout=DROPOUT
    )
    decodeur = Decodeur(
        taille_vocab_tgt=len(vocab_en),
        dim_embedding=DIM_EMB,
        dim_cachee=DIM_CACHE,
        nb_couches=NB_COUCHES,
        dropout=DROPOUT
    )
    modele = Seq2Seq(encodeur, decodeur, device=str(device))

    nb_params = sum(p.numel() for p in modele.parameters())
    print(f"\n  Paramètres total Seq2Seq : {nb_params:,}")
    print(f"  Vocab source (FR) : {len(vocab_fr):,} tokens")
    print(f"  Vocab cible  (EN) : {len(vocab_en):,} tokens")

    # Entraînement
    historique = entrainer_seq2seq(
        modele, loader_train, loader_val,
        vocab_tgt=vocab_en, nb_epochs=50, lr=0.001, device=str(device)
    )
    tracer_courbes_seq2seq(historique)

    # Évaluation
    paires_test = list(PAIRES_TRADUCTION[-10:])
    evaluer_et_demonstrer(
        modele, paires_test, vocab_fr, vocab_en,
        device=str(device), beam_size=3
    )

    print("\n  [OK] seq2seq.py exécuté avec succès.")
