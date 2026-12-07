# ECG Arrhythmia Classification — CNN1D vs LSTM vs Hybrid

**Mini-projet Informatique — JUNIA Ingénierie Médicale et Santé (2024–2025)**  
Aurélie Minette · Cheikhou Ousmane Dieye · Mourwa Said Ali

---

## Contexte

Les maladies cardiovasculaires représentent la première cause de mortalité mondiale. Ce projet compare trois architectures de deep learning pour la classification automatique d’arythmies ECG sur le dataset MIT-BIH.

Objectif : identifier automatiquement le type de battement cardiaque à partir d’un segment ECG de 187 points, dans le cadre d’une analyse type Holter longue durée.

---

## Dataset — MIT-BIH Arrhythmia Database

| Champ | Valeur |
|-------|--------|
| Source | [Kaggle — shayanfazeli/heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| Signaux | 109 446 segments ECG (1 battement = 1 segment) |
| Longueur | 187 pas de temps (~0,6 s à 360 Hz) |
| Classes | 5 |

| Classe | Label | Description |
|--------|-------|-------------|
| 0 | N | Battement normal |
| 1 | S | Battement ectopique supraventriculaire |
| 2 | V | Battement ectopique ventriculaire |
| 3 | F | Battement de fusion |
| 4 | Q | Inconnu / stimulé |

> Dataset fortement déséquilibré : la classe N représente ~83 % des données d’entraînement. Des class weights sont appliqués pendant l’entraînement.

---

## Architectures comparées

### CNN1D

Couches convolutives 1D empilées avec BatchNorm et Global Average Pooling. Adapté à la détection de **features morphologiques locales** (complexe QRS, forme du pic R).

```
Conv1D(32, k=5) → BN → MaxPool → Conv1D(64, k=5) → BN → MaxPool
→ Conv1D(128, k=3) → GlobalAvgPool → Dense(128) → Dropout → Dense(5)
```

### LSTM

Deux couches LSTM empilées. Capture les **dépendances temporelles** sur l’ensemble du segment.

```
LSTM(64, return_seq=True) → LSTM(32) → Dense(64) → Dropout → Dense(5)
```

### Hybride CNN + LSTM

Les couches CNN extraient les features locales, puis le LSTM modélise leur structure séquentielle.

```
Conv1D(32) → BN → MaxPool → Conv1D(64) → BN
→ LSTM(64, return_seq=True) → LSTM(32) → Dense(64) → Dropout → Dense(5)
```

---

## Interprétabilité — Grad-CAM 1D

Visualisation Grad-CAM sur la dernière couche Conv1D : met en évidence les **zones du signal ECG** qui influencent le plus la prédiction du modèle.

---

## Résultats (indicatifs — à reproduire en exécutant le notebook)

| Modèle | Accuracy | F1-macro | Remarques |
|--------|----------|----------|-----------|
| CNN1D | ~87 % | ~75 % | Rapide, performant sur les classes majoritaires |
| LSTM | ~85 % | ~72 % | Meilleure modélisation du rythme |
| Hybride | ~89 % | ~78 % | Meilleur équilibre, plus robuste sur les classes minoritaires |

> La classe F (fusion) reste la plus difficile à cause de sa très faible représentation.

---

## Utilisation

1. Télécharger le dataset MIT-BIH depuis Kaggle
2. Uploader `mitbih_train.csv.zip` et `mitbih_test.csv.zip` dans `/content/`
3. Ouvrir le notebook :

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Codieye/ecg-cnn-lstm-mitbih/blob/main/ecg_cnn_lstm_mitbih.ipynb)

---

## Lié

- [Codieye/ecg-arrhythmia-classification](https://github.com/Codieye/ecg-arrhythmia-classification) — autre notebook de classification ECG
