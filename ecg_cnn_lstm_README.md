# ECG Arrhythmia Classification — CNN1D vs LSTM vs Hybrid

**Mini-projet Informatique — JUNIA Ingénierie Médicale et Santé**  
Aurélie Minette · Cheikhou Ousmane Dieye · Mourwa Said Ali

---

## Context

Cardiovascular disease is the leading cause of mortality worldwide. This project develops and **compares three deep learning architectures** for automatic ECG arrhythmia classification on the MIT-BIH dataset.

The goal: assist clinicians in analysing long-duration ECG recordings (Holter monitors) by flagging abnormal heartbeats automatically.

---

## Dataset — MIT-BIH Arrhythmia Database

| Field | Value |
|-------|-------|
| Source | [Kaggle — shayanfazeli/heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| Signals | 109,446 single-beat ECG segments |
| Length | 187 time steps per segment (~0.6 s at 360 Hz) |
| Classes | 5 (see below) |

| Class | Label | Description |
|-------|-------|-------------|
| 0 | N | Normal beat |
| 1 | S | Supraventricular ectopic beat |
| 2 | V | Ventricular ectopic beat |
| 3 | F | Fusion beat |
| 4 | Q | Unknown / paced beat |

> **Note:** The dataset is highly imbalanced (class N represents ~83% of training samples). Class weights are used during training to address this.

---

## Architectures Compared

### 1. CNN1D

Stacked 1D convolutional layers with BatchNorm and Global Average Pooling. Excels at detecting **local morphological features** (QRS complex, R-peak shape).

```
Conv1D(32, k=5) → BN → MaxPool → Conv1D(64, k=5) → BN → MaxPool
→ Conv1D(128, k=3) → GlobalAvgPool → Dense(128) → Dropout → Dense(5)
```

### 2. LSTM

Two stacked LSTM layers. Captures **long-range temporal dependencies** in the heartbeat rhythm.

```
LSTM(64, return_seq=True) → LSTM(32) → Dense(64) → Dropout → Dense(5)
```

### 3. Hybrid CNN + LSTM

CNN extracts local features first, then LSTM models the sequential structure of those features. Best of both worlds.

```
Conv1D(32) → BN → MaxPool → Conv1D(64) → BN
→ LSTM(64, return_seq=True) → LSTM(32) → Dense(64) → Dropout → Dense(5)
```

---

## Interpretability — Grad-CAM

A 1D Grad-CAM visualization highlights which **parts of the ECG signal** most influence the model's prediction. This is essential for clinical trust and validation.

---

## Results (indicative — reproduce by running the notebook)

| Model | Accuracy | F1-macro | Notes |
|-------|----------|----------|-------|
| CNN1D | ~87% | ~75% | Fast, strong on common classes |
| LSTM | ~85% | ~72% | Better rhythm modelling |
| Hybrid | ~89% | ~78% | Best balance, especially on minority classes |

> Fusion (F) remains the hardest class due to its very small sample size.

---

## Usage

1. Download the MIT-BIH dataset from Kaggle  
2. Upload `mitbih_train.csv.zip` and `mitbih_test.csv.zip` to Colab `/content/`  
3. Open the notebook: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Codieye/ecg-cnn-lstm-mitbih/blob/main/ecg_cnn_lstm_mitbih.ipynb)

```bash
# Or run locally
pip install tensorflow scikit-learn pandas matplotlib seaborn scipy
jupyter notebook ecg_cnn_lstm_mitbih.ipynb
```

---

## Related

- [Codieye/ecg-arrhythmia-classification](https://github.com/Codieye/ecg-arrhythmia-classification) — individual ECG classification notebook
