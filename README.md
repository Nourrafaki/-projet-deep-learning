# Projet Deep Learning - EMSI Casablanca 2025-2026

Module : Deep Learning | Évaluation Finale Individuelle

---

## Structure du projet

```
projet-deep-learning/
├── requirements.txt
├── README.md
├── partie1_mlp/
│   ├── data_preparation.py     # Chargement + prétraitement Breast Cancer Wisconsin
│   ├── mlp_sequential.py       # MLP avec nn.Sequential
│   ├── mlp_custom.py           # MLP personnalisé (nn.Module) + métriques complètes
│   └── notebook_partie1.ipynb  # Notebook interactif Partie I
├── partie2_cnn/
│   ├── conv_manual.py          # Convolution manuelle + comparaison PyTorch
│   ├── cnn_lenet.py            # Architecture LeNet-5 sur MNIST
│   ├── experiments_cnn.py      # Expériences comparatives (padding/stride/pooling/filtres)
│   └── notebook_partie2.ipynb  # Notebook interactif Partie II
├── partie3_rnn/
│   ├── data_prep_text.py       # Tokenisation, vocabulaire, DataLoaders texte
│   ├── rnn_models.py           # RNN / LSTM / GRU + BPTT + gradient clipping
│   ├── seq2seq.py              # Seq2Seq + Teacher Forcing + Beam Search + BLEU
│   └── notebook_partie3.ipynb  # Notebook interactif Partie III
└── rapport/
    └── annexes/
```

---

## Environnement

- Python 3.14
- PyTorch 2.11.0+cpu
- scikit-learn 1.8.0 | numpy 2.4.3 | pandas 3.0.2
- matplotlib 3.10.8 | seaborn 0.13.2 | nltk 3.9.4

Installation :
```bash
pip install -r requirements.txt
```

---

## Partie I - MLP (30 pts) — Breast Cancer Wisconsin

| Fichier | Contenu |
|---|---|
| `data_preparation.py` | Chargement sklearn, StandardScaler, split 70/15/15, DataLoader |
| `mlp_sequential.py` | MLP `nn.Sequential` Input→64→32→Output, boucle train complète |
| `mlp_custom.py` | Classe `nn.Module`, 3 initialisations, save/load, accuracy/precision/recall/F1 |

Exécution :
```bash
cd partie1_mlp
python data_preparation.py
python mlp_sequential.py
python mlp_custom.py
```

---

## Partie II - CNN (35 pts) — MNIST

| Fichier | Contenu |
|---|---|
| `conv_manual.py` | Corrélation croisée 2D + max/avg pooling manuels, comparaison PyTorch |
| `cnn_lenet.py` | LeNet-5 adapté, conv 1×1, visualisation feature maps |
| `experiments_cnn.py` | MLP vs CNN, padding/stride/pooling/nb_filtres, tableau comparatif |

Exécution :
```bash
cd partie2_cnn
python conv_manual.py
python cnn_lenet.py
python experiments_cnn.py
```

---

## Partie III - RNN/LSTM/GRU/Seq2Seq (35 pts) — IMDb + Tatoeba

| Fichier | Contenu |
|---|---|
| `data_prep_text.py` | Tokenisation, vocabulaire, tokens spéciaux, padding, DataLoaders |
| `rnn_models.py` | RNN/LSTM/GRU, BPTT illustré, gradient clipping, perplexité, comparaison |
| `seq2seq.py` | Encodeur+Décodeur LSTM, teacher forcing, greedy decode, beam search (k=3), BLEU |

Exécution :
```bash
cd partie3_rnn
python data_prep_text.py
python rnn_models.py
python seq2seq.py
```

---

## Points techniques clés

- **Device automatique** : `torch.device("cuda" if torch.cuda.is_available() else "cpu")` dans tous les fichiers
- **Sauvegarde modèle** : `torch.save(model.state_dict(), path)` / `model.load_state_dict(torch.load(path))`
- **Gradient clipping** : `torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)`
- **Teacher Forcing** : ratio décroissant de 0.8 → 0.3 au fil des epochs
- **BLEU** : implémenté from scratch avec précisions n-grammes et pénalité de brièveté
