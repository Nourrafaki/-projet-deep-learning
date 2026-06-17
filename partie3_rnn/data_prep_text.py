"""
=============================================================================
PARTIE III - RNN : Préparation des données textuelles
Dataset : IMDb (analyse de sentiment) + Tatoeba fra-eng (traduction)
EMSI Casablanca - Module Deep Learning 2025-2026
=============================================================================
Contenu :
  - Tokenisation et construction du vocabulaire
  - Tokens spéciaux : <PAD>, <SOS>, <EOS>, <UNK>
  - Padding et masquage
  - DataLoaders PyTorch
=============================================================================
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import re
import os
import urllib.request
from collections import Counter
import random


# -----------------------------------------------------------------------------
# 1. Tokens spéciaux
# -----------------------------------------------------------------------------

PAD_TOKEN = '<PAD>'   # Rembourrage pour uniformiser les longueurs
SOS_TOKEN = '<SOS>'   # Start of Sequence : début de séquence
EOS_TOKEN = '<EOS>'   # End of Sequence   : fin de séquence
UNK_TOKEN = '<UNK>'   # Unknown           : mot inconnu du vocabulaire

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


# -----------------------------------------------------------------------------
# 2. Classe Vocabulaire
# -----------------------------------------------------------------------------

class Vocabulaire:
    """
    Gère le mappage mot ↔ indice.
    Construit le vocabulaire à partir d'un corpus de textes.
    """

    def __init__(self, frequence_min=2):
        """
        Args:
            frequence_min : Un mot doit apparaître au moins N fois pour être gardé.
                            Les mots rares sont remplacés par <UNK>.
        """
        self.frequence_min = frequence_min

        # Initialisation avec les tokens spéciaux (indices fixes)
        self.mot2idx = {
            PAD_TOKEN: PAD_IDX,
            SOS_TOKEN: SOS_IDX,
            EOS_TOKEN: EOS_IDX,
            UNK_TOKEN: UNK_IDX,
        }
        self.idx2mot = {v: k for k, v in self.mot2idx.items()}
        self.compteur = Counter()

    def construire(self, corpus):
        """
        Construit le vocabulaire depuis une liste de phrases (déjà tokenisées).
        Args:
            corpus : liste de listes de tokens
        """
        for phrase in corpus:
            self.compteur.update(phrase)

        # On ne garde que les mots avec fréquence >= frequence_min
        for mot, freq in self.compteur.items():
            if freq >= self.frequence_min and mot not in self.mot2idx:
                idx = len(self.mot2idx)
                self.mot2idx[mot] = idx
                self.idx2mot[idx] = mot

        print(f"  Vocabulaire construit : {len(self.mot2idx):,} tokens "
              f"(min_freq={self.frequence_min})")
        print(f"  Mots uniques dans le corpus : {len(self.compteur):,}")
        print(f"  Tokens spéciaux : PAD={PAD_IDX}, SOS={SOS_IDX}, "
              f"EOS={EOS_IDX}, UNK={UNK_IDX}")
        return self

    def encoder(self, tokens, ajouter_sos=False, ajouter_eos=False):
        """Convertit une liste de tokens en liste d'indices."""
        indices = []
        if ajouter_sos:
            indices.append(SOS_IDX)
        for tok in tokens:
            indices.append(self.mot2idx.get(tok, UNK_IDX))
        if ajouter_eos:
            indices.append(EOS_IDX)
        return indices

    def decoder(self, indices):
        """Convertit une liste d'indices en liste de tokens."""
        return [self.idx2mot.get(idx, UNK_TOKEN) for idx in indices]

    def __len__(self):
        return len(self.mot2idx)


# -----------------------------------------------------------------------------
# 3. Tokenisation
# -----------------------------------------------------------------------------

def tokeniser(texte, langue='en'):
    """
    Tokenisation simple par règles (sans dépendance externe lourde).
    Gère la ponctuation et la casse.
    """
    texte = texte.lower().strip()
    # Séparation de la ponctuation des mots
    texte = re.sub(r"([.!?,;:])", r" \1 ", texte)
    # Suppression des caractères non-alphabétiques restants (sauf espaces)
    texte = re.sub(r"[^a-zàâäéèêëîïôùûüç .!?,;:0-9]", " ", texte)
    # Suppression des espaces multiples
    texte = re.sub(r"\s+", " ", texte).strip()
    return texte.split()


# -----------------------------------------------------------------------------
# 4. Dataset IMDb (Analyse de sentiment) - version synthétique représentative
# -----------------------------------------------------------------------------

def generer_imdb_synthetique(nb_exemples=2000, seed=42):
    """
    Génère un dataset IMDb simplifié avec des critiques positives/négatives.
    Utilisé quand le téléchargement IMDb n'est pas disponible.
    """
    random.seed(seed)

    mots_positifs = [
        "excellent", "brilliant", "amazing", "fantastic", "great", "wonderful",
        "outstanding", "superb", "magnificent", "beautiful", "perfect", "love",
        "enjoyed", "impressive", "remarkable", "masterpiece", "compelling",
        "powerful", "touching", "emotional", "inspiring", "entertaining",
        "hilarious", "thrilling", "captivating", "moving", "stunning"
    ]
    mots_negatifs = [
        "terrible", "awful", "bad", "horrible", "disappointing", "boring",
        "waste", "pathetic", "dreadful", "poor", "worst", "hate",
        "disliked", "failed", "mediocre", "predictable", "forgettable",
        "dull", "tedious", "ridiculous", "absurd", "nonsense", "stupid",
        "annoying", "confusing", "weak", "flawed"
    ]
    mots_neutres = [
        "movie", "film", "story", "acting", "director", "scenes", "plot",
        "characters", "performance", "script", "audience", "watch", "seen",
        "minutes", "hours", "times", "really", "very", "quite", "rather",
        "thought", "felt", "seems", "looks", "appears", "shows"
    ]

    donnees = []
    for _ in range(nb_exemples):
        sentiment = random.randint(0, 1)
        longueur  = random.randint(15, 40)

        if sentiment == 1:  # Positif
            mots_cls = random.choices(mots_positifs, k=longueur//3)
        else:               # Négatif
            mots_cls = random.choices(mots_negatifs, k=longueur//3)

        mots_fil = random.choices(mots_neutres, k=longueur - len(mots_cls))
        tous_mots = mots_cls + mots_fil
        random.shuffle(tous_mots)
        critique = " ".join(tous_mots)
        donnees.append((critique, sentiment))

    return donnees


class DatasetIMDb(Dataset):
    """Dataset PyTorch pour l'analyse de sentiment IMDb."""

    def __init__(self, donnees, vocabulaire, longueur_max=100):
        """
        Args:
            donnees       : liste de (texte, label)
            vocabulaire   : objet Vocabulaire
            longueur_max  : longueur maximale des séquences (troncature)
        """
        self.donnees      = donnees
        self.vocabulaire  = vocabulaire
        self.longueur_max = longueur_max

    def __len__(self):
        return len(self.donnees)

    def __getitem__(self, idx):
        texte, label = self.donnees[idx]
        tokens = tokeniser(texte)[:self.longueur_max]

        # Encodage avec SOS et EOS
        indices = self.vocabulaire.encoder(tokens, ajouter_sos=True, ajouter_eos=True)
        return torch.LongTensor(indices), label


def collate_imdb(batch):
    """
    Fonction de collation pour le DataLoader IMDb.
    Gère le padding des séquences à longueur variable.
    pad_sequence aligne les tenseurs sur la longueur maximale du batch.
    """
    sequences, labels = zip(*batch)
    # Padding : toutes les séquences atteignent la longueur du plus long élément
    sequences_paddees = pad_sequence(sequences, batch_first=True,
                                     padding_value=PAD_IDX)
    # Masque : 1 = token réel, 0 = padding
    masque = (sequences_paddees != PAD_IDX).float()
    labels = torch.LongTensor(labels)
    return sequences_paddees, masque, labels


# -----------------------------------------------------------------------------
# 5. Dataset Tatoeba fra-eng (Traduction) - version synthétique
# -----------------------------------------------------------------------------

PAIRES_TRADUCTION = [
    ("je suis heureux", "i am happy"),
    ("il fait beau aujourd'hui", "it is nice today"),
    ("je mange une pomme", "i am eating an apple"),
    ("elle aime les chats", "she loves cats"),
    ("nous allons à l'école", "we are going to school"),
    ("il parle français", "he speaks french"),
    ("j'aime la musique", "i love music"),
    ("le chat est sur la table", "the cat is on the table"),
    ("il fait froid dehors", "it is cold outside"),
    ("je veux dormir", "i want to sleep"),
    ("elle lit un livre", "she reads a book"),
    ("nous mangeons ensemble", "we eat together"),
    ("il court vite", "he runs fast"),
    ("je parle anglais", "i speak english"),
    ("tu es mon ami", "you are my friend"),
    ("il pleut beaucoup", "it rains a lot"),
    ("j'ai faim", "i am hungry"),
    ("elle est belle", "she is beautiful"),
    ("nous voyageons souvent", "we travel often"),
    ("il joue au football", "he plays football"),
    ("je lis des livres", "i read books"),
    ("tu parles bien français", "you speak french well"),
    ("il est très intelligent", "he is very intelligent"),
    ("nous sommes des étudiants", "we are students"),
    ("elle travaille dur", "she works hard"),
    ("je dors bien", "i sleep well"),
    ("tu joues de la guitare", "you play guitar"),
    ("il est gentil", "he is kind"),
    ("nous habitons à paris", "we live in paris"),
    ("elle chante magnifiquement", "she sings beautifully"),
    ("je cours chaque matin", "i run every morning"),
    ("tu aimes le chocolat", "you like chocolate"),
    ("il prend son café", "he takes his coffee"),
    ("nous regardons la télévision", "we watch television"),
    ("elle fait du sport", "she does sports"),
    ("je vais au marché", "i go to the market"),
    ("tu lis le journal", "you read the newspaper"),
    ("il écoute de la musique", "he listens to music"),
    ("nous parlons plusieurs langues", "we speak several languages"),
    ("elle visite sa famille", "she visits her family"),
    ("je prépare le dîner", "i prepare dinner"),
    ("tu étudies beaucoup", "you study a lot"),
    ("il est médecin", "he is a doctor"),
    ("nous aimons voyager", "we love to travel"),
    ("elle apprend l'anglais", "she is learning english"),
    ("je regarde les étoiles", "i watch the stars"),
    ("tu habites en ville", "you live in the city"),
    ("il vient de france", "he comes from france"),
    ("nous prenons le train", "we take the train"),
    ("elle boit du thé", "she drinks tea"),
]


class DatasetTraduction(Dataset):
    """Dataset pour la traduction français → anglais (Seq2Seq)."""

    def __init__(self, paires, vocab_src, vocab_tgt):
        self.paires    = paires
        self.vocab_src = vocab_src
        self.vocab_tgt = vocab_tgt

    def __len__(self):
        return len(self.paires)

    def __getitem__(self, idx):
        src_txt, tgt_txt = self.paires[idx]

        src_tokens = tokeniser(src_txt, langue='fr')
        tgt_tokens = tokeniser(tgt_txt, langue='en')

        # Source : avec EOS (le décodeur sait quand s'arrêter)
        src_indices = self.vocab_src.encoder(src_tokens, ajouter_eos=True)
        # Cible entrée (teacher forcing) : commence par SOS
        tgt_in  = self.vocab_tgt.encoder(tgt_tokens, ajouter_sos=True)
        # Cible sortie (labels) : se termine par EOS
        tgt_out = self.vocab_tgt.encoder(tgt_tokens, ajouter_eos=True)

        return (torch.LongTensor(src_indices),
                torch.LongTensor(tgt_in),
                torch.LongTensor(tgt_out))


def collate_traduction(batch):
    """Collation pour Seq2Seq : pad source, cible_in, cible_out."""
    src_list, tgt_in_list, tgt_out_list = zip(*batch)

    src_pad     = pad_sequence(src_list,     batch_first=True, padding_value=PAD_IDX)
    tgt_in_pad  = pad_sequence(tgt_in_list,  batch_first=True, padding_value=PAD_IDX)
    tgt_out_pad = pad_sequence(tgt_out_list, batch_first=True, padding_value=PAD_IDX)

    src_masque = (src_pad != PAD_IDX).float()

    return src_pad, tgt_in_pad, tgt_out_pad, src_masque


# -----------------------------------------------------------------------------
# 6. Pipelines complets
# -----------------------------------------------------------------------------

def pipeline_imdb(nb_exemples=2000, batch_size=32, longueur_max=100):
    """Pipeline complet pour le dataset IMDb."""
    print(f"\n{'='*60}")
    print(f"  PIPELINE IMDb - Analyse de Sentiment")
    print(f"{'='*60}")

    donnees = generer_imdb_synthetique(nb_exemples)

    # Split train / val / test (70/15/15)
    random.shuffle(donnees)
    n_train = int(0.70 * len(donnees))
    n_val   = int(0.15 * len(donnees))

    train_data = donnees[:n_train]
    val_data   = donnees[n_train : n_train + n_val]
    test_data  = donnees[n_train + n_val:]

    # Construction du vocabulaire sur le train uniquement
    vocab = Vocabulaire(frequence_min=1)
    corpus_train = [tokeniser(txt) for txt, _ in train_data]
    vocab.construire(corpus_train)

    # Création des datasets et dataloaders
    ds_train = DatasetIMDb(train_data, vocab, longueur_max)
    ds_val   = DatasetIMDb(val_data,   vocab, longueur_max)
    ds_test  = DatasetIMDb(test_data,  vocab, longueur_max)

    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_imdb)
    loader_val   = DataLoader(ds_val,   batch_size=batch_size, shuffle=False,
                              collate_fn=collate_imdb)
    loader_test  = DataLoader(ds_test,  batch_size=batch_size, shuffle=False,
                              collate_fn=collate_imdb)

    print(f"\n  Train : {len(ds_train)} | Val : {len(ds_val)} | Test : {len(ds_test)}")
    print(f"  Taille du vocabulaire : {len(vocab):,} tokens")
    print(f"  Batch size : {batch_size}")

    # Exemple de batch
    seq, masque, labels = next(iter(loader_train))
    print(f"\n  Exemple de batch :")
    print(f"    Séquences : {seq.shape}  (batch × longueur_max_batch)")
    print(f"    Masque    : {masque.shape}")
    print(f"    Labels    : {labels.shape}  (0=négatif, 1=positif)")
    print(f"    Exemple tokens : {vocab.decoder(seq[0][:10].tolist())}...")

    return loader_train, loader_val, loader_test, vocab


def pipeline_traduction(batch_size=16):
    """Pipeline complet pour le dataset de traduction fra-eng."""
    print(f"\n{'='*60}")
    print(f"  PIPELINE TRADUCTION fra-eng (Tatoeba)")
    print(f"{'='*60}")

    # Construction des vocabulaires source (FR) et cible (EN)
    vocab_fr = Vocabulaire(frequence_min=1)
    vocab_en = Vocabulaire(frequence_min=1)

    corpus_fr = [tokeniser(p[0], 'fr') for p in PAIRES_TRADUCTION]
    corpus_en = [tokeniser(p[1], 'en') for p in PAIRES_TRADUCTION]

    print(f"  Langue source : Français")
    vocab_fr.construire(corpus_fr)
    print(f"  Langue cible  : Anglais")
    vocab_en.construire(corpus_en)

    # Split 80/10/10
    paires = list(PAIRES_TRADUCTION)
    random.shuffle(paires)
    n_train = int(0.8 * len(paires))
    n_val   = int(0.1 * len(paires))

    ds_train = DatasetTraduction(paires[:n_train],          vocab_fr, vocab_en)
    ds_val   = DatasetTraduction(paires[n_train:n_train+n_val], vocab_fr, vocab_en)
    ds_test  = DatasetTraduction(paires[n_train+n_val:],    vocab_fr, vocab_en)

    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_traduction)
    loader_val   = DataLoader(ds_val,   batch_size=batch_size, shuffle=False,
                              collate_fn=collate_traduction)
    loader_test  = DataLoader(ds_test,  batch_size=batch_size, shuffle=False,
                              collate_fn=collate_traduction)

    print(f"\n  Train : {len(ds_train)} | Val : {len(ds_val)} | Test : {len(ds_test)}")
    print(f"  Vocab FR : {len(vocab_fr):,} | Vocab EN : {len(vocab_en):,}")

    return loader_train, loader_val, loader_test, vocab_fr, vocab_en


# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  PRÉPARATION DES DONNÉES TEXTE - EMSI Deep Learning")
    print("=" * 60)

    loader_train_imdb, _, _, vocab_imdb = pipeline_imdb()
    loader_train_trad, _, _, vocab_fr, vocab_en = pipeline_traduction()

    print(f"\n  Décodage exemple (IMDb vocab) :")
    exemple = [SOS_IDX, vocab_imdb.mot2idx.get('excellent', UNK_IDX),
               vocab_imdb.mot2idx.get('movie', UNK_IDX), EOS_IDX]
    print(f"    {exemple} → {vocab_imdb.decoder(exemple)}")

    print("\n  [OK] data_prep_text.py exécuté avec succès.")
