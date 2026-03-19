# EEG-Based Robot Command Generation with LSTM and Transformer

This project implements a complete EEG signal processing pipeline for motor imagery-based robot command generation. It uses PyTorch to train LSTM and Transformer models on PhysioNet EEG Motor Imagery dataset, evaluates their performance, simulates robot commands, and provides explainability analysis.

## Features

- **EEG Preprocessing**: Load EDF files, apply 8-30 Hz bandpass filter, epoch into 3-second windows, z-score normalization.
- **LSTM Model**: Bidirectional LSTM classifier for EEG time-series classification.
- **Transformer Model**: Transformer encoder with positional encoding for sequence modeling.
- **Evaluation**: Accuracy, F1-score, confusion matrices, model comparison.
- **Robot Simulation**: Map predictions to robot commands (TURN LEFT, TURN RIGHT, MOVE FORWARD, STOP) and simulate trajectory.
- **Explainability**: LSTM gradient saliency maps and Transformer attention visualization.

## Prerequisites

- Python 3.8+
- Dependencies: `mne`, `torch`, `scikit-learn`, `matplotlib`, `seaborn`, `numpy`, `pandas`

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/muhammad-2/ML-ASSI-2.git
   cd ML-ASSI-2
   ```

2. Install dependencies:
   ```bash
   pip install mne torch scikit-learn matplotlib seaborn numpy pandas
   ```

3. Download EEG data (PhysioNet Motor Imagery dataset) and place in `data/` folder. The code uses local EDF files, no automatic download.

## Usage

Run the entire pipeline:
```bash
python main.py
```

This executes all tasks sequentially:
- Task 1: Preprocessing
- Task 2: LSTM Training
- Task 3: Transformer Training
- Tasks 4-6: Evaluation, Simulation, Explainability

Individual tasks can be run separately:
```bash
python task1_preprocessing.py
python task2_lstm.py
python task3_transformer.py
python task4_5_6_combined.py
```

## File Structure

```
.
├── main.py                          # Main script to run all tasks
├── task1_preprocessing.py           # EEG preprocessing
├── task2_lstm.py                    # LSTM model training
├── task3_transformer.py             # Transformer model training
├── task4_5_6_combined.py            # Evaluation, simulation, explainability
├── data/                            # EEG .edf files (not included in repo)
├── X_norm.npy                       # Preprocessed data (generated)
├── y_labels.npy                     # Labels (generated)
├── lstm_model.pth                   # Trained LSTM model (generated)
├── transformer_model.pth            # Trained Transformer model (generated)
├── *.png                            # Plots (generated)
└── README.md                        # This file
```

## Outputs

- **Models**: `lstm_model.pth`, `transformer_model.pth`
- **Data**: `X_norm.npy`, `y_labels.npy`
- **Plots**:
  - `task1_signal_plot.png`: Raw, filtered, normalized signals
  - `task2_lstm_curves.png`: LSTM training curves
  - `task3_transformer_curves.png`: Transformer training curves
  - `task4_confusion_matrices.png`: Confusion matrices
  - `task4_comparison_bar.png`: Model comparison
  - `task5_robot_trajectory.png`: Robot trajectory
  - `task6_lstm_saliency.png`: LSTM saliency map

## Dataset

Uses PhysioNet EEG Motor Imagery dataset (subjects 1-109, runs 4,8,12). Place .edf files in `data/` folder. The code loads specific files: `S001R04.edf`, `S001R08.edf`, `S001R12.edf`.

## Model Architectures

- **LSTM**: 128 units → Dropout → 64 units → Dropout → FC 32 → Output
- **Transformer**: Linear projection → Positional Encoding → 2 Encoder Layers (4 heads, d_model=64) → Global Avg Pool → FC → Output

## Results

- LSTM: ~61% accuracy on validation
- Transformer: ~39% accuracy on validation
- Commands: Rest→STOP, Left→TURN LEFT, Right→TURN RIGHT, Feet→MOVE FORWARD

## License

MIT License

## Author

Muhammad - AI Assignment 2