# sEMG Fatigue Classification

Multi-channel surface electromyography (sEMG) fatigue classification using a CNN-LSTM-Attention architecture with circular electrode topology.

## Task

- **Input**: 8-channel sEMG signals (1000 Hz sampling rate)
- **Output**: 5-class fatigue level (0=no fatigue → 4=extreme fatigue)
- **Electrode layout**: Circular ring (CH1-CH2-...-CH8-CH1)

## Project Structure

```
semg-fatigue/
├── config.yaml          # All hyperparameters and paths
├── dataset.py           # Data loading, indexing, PyTorch Dataset
├── preprocess.py        # Dataset scanning and preprocessing preview
├── model.py             # CNN-LSTM-Attention model
├── train.py             # Training script
├── test.py              # Evaluation and explainability
├── dataset/             # Dataset package
├── preprocessing/       # Bandpass, notch, rectification, normalization
├── features/            # Time/freq/time-freq feature extraction
├── models/              # Model package
├── training/            # Trainer, early stopping
├── evaluation/          # Metrics, plots, Grad-CAM
├── utils/               # Config, logging, seed
├── checkpoints/         # Saved models (best_model.pth)
└── outputs/             # Plots and metrics
```

## Setup

```powershell
cd D:\4-OYMotion\semg-fatigue
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

### 一键运行（推荐）

```powershell
python main.py
```

自动完成：数据加载 → 训练 → 测试集评估 → 保存训练曲线和混淆矩阵。

LOSO 模式：

```powershell
python main.py --mode subject_independent --test_subject 9
```

### 分步运行

```powershell
python preprocess.py
```

### 2. Train model

Subject-dependent split (default):

```powershell
python train.py
```

Leave-One-Subject-Out (LOSO):

```powershell
python train.py --mode subject_independent --test_subject 9
```

### 3. Test and evaluate

```powershell
python test.py --explain
```

## Configuration

Edit `config.yaml` to change:

| Section | Key options |
|---------|-------------|
| `input_mode` | `raw` (signal windows) or `feature` (extracted features) |
| `preprocessing.normalization` | `zscore`, `minmax`, `robust` |
| `model.circular.method` | `circular_padding`, `spatial_attention`, `graph` |
| `model.attention.type` | `SE` or `CBAM` |
| `validation.mode` | `subject_dependent` or `subject_independent` |

## Model Architecture

1. **Circular Conv1D** — respects ring electrode topology (CH8 adjacent to CH1)
2. **SE/CBAM Channel Attention** — learns important EMG channels
3. **Bi-LSTM** — captures fatigue evolution over time
4. **Softmax Classifier** — 5 fatigue levels

## Evaluation Metrics

Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC/AUC, Grad-CAM channel importance.

## Dataset Path

Default in `config.yaml`:

```
D:/4-OYMotion/oym8CHWave_V1.1-2-g217108b/oym8CHWave_V1.1-2-g217108b/弯举样本/弯举分割后/raw_data
```

Filename format: `{subjectID}_{weight}_{fatigueType}_fatigue_{level}_data.csv`
