"""
Task 4: Training and Performance Evaluation
Task 5: Robot Command Simulation
Task 6: Explainability and Robotics Suitability
 
Run after task2 and task3 are complete.
"""
 
import numpy as np
import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset, random_split
 
# ═══════════════════════════════════════════════════════════════════════════════
# Copy model definitions (same as task2 and task3)
# ═══════════════════════════════════════════════════════════════════════════════
 
class EEG_LSTM(nn.Module):
    def __init__(self, input_size, hidden1=128, hidden2=64, n_classes=2, dropout=0.3):
        super().__init__()
        self.lstm1  = nn.LSTM(input_size, hidden1, batch_first=True)
        self.drop1  = nn.Dropout(dropout)
        self.lstm2  = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2  = nn.Dropout(dropout)
        self.fc1    = nn.Linear(hidden2, 32)
        self.relu   = nn.ReLU()
        self.fc_out = nn.Linear(32, n_classes)
 
    def forward(self, x):
        out, _  = self.lstm1(x)
        out     = self.drop1(out)
        out, _  = self.lstm2(out)
        out     = self.drop2(out[:, -1, :])
        out     = self.relu(self.fc1(out))
        return self.fc_out(out)
 
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=600, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])
 
class EEG_Transformer(nn.Module):
    def __init__(self, input_size, d_model=64, nhead=4,
                 num_layers=2, n_classes=2, dropout=0.1):
        super().__init__()
        self.input_proj  = nn.Linear(input_size, d_model)
        self.pos_enc     = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer    = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool        = nn.AdaptiveAvgPool1d(1)
        self.fc          = nn.Linear(d_model, n_classes)
    def forward(self, x):
        x = self.pos_enc(self.input_proj(x))
        x = self.transformer(x)
        return self.fc(self.pool(x.transpose(1, 2)).squeeze(-1))
 
# ═══════════════════════════════════════════════════════════════════════════════
# TASK 4: Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("TASK 4: Performance Evaluation")
print("=" * 60)
 
X  = np.load('X_norm.npy')
y  = np.load('y_labels.npy')
le = LabelEncoder()
y  = le.fit_transform(y)
n_classes  = len(np.unique(y))
n_channels = X.shape[1]
 
X_tensor = torch.FloatTensor(X.transpose(0, 2, 1))
y_tensor  = torch.LongTensor(y)
 
# Same split as during training
torch.manual_seed(42)
dataset    = TensorDataset(X_tensor, y_tensor)
_, val_ds  = torch.utils.data.random_split(dataset,
                [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))])
val_loader = DataLoader(val_ds, batch_size=32)
 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 
# Class names for display
class_names = ['Left Hand', 'Right Hand']  # adjust if more classes
 
def evaluate_model(model, loader, model_name):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            preds = model(xb).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average='weighted')
    cm  = confusion_matrix(all_labels, all_preds)
    print(f"\n{model_name}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"\n  Classification Report:\n{classification_report(all_labels, all_preds)}")
    return acc, f1, cm
 
# Load and evaluate LSTM
lstm_model = EEG_LSTM(input_size=n_channels, n_classes=n_classes).to(device)
lstm_model.load_state_dict(torch.load('lstm_model.pth', map_location=device))
acc_lstm, f1_lstm, cm_lstm = evaluate_model(lstm_model, val_loader, "LSTM Model")
 
# Load and evaluate Transformer
trans_model = EEG_Transformer(input_size=n_channels, n_classes=n_classes).to(device)
trans_model.load_state_dict(torch.load('transformer_model.pth', map_location=device))
acc_trans, f1_trans, cm_trans = evaluate_model(trans_model, val_loader, "Transformer Model")
 
# ── Plot Confusion Matrices ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, cm, title in zip(axes,
                          [cm_lstm, cm_trans],
                          ['LSTM — Confusion Matrix',
                           'Transformer — Confusion Matrix']):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(title)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
plt.tight_layout()
plt.savefig('task4_confusion_matrices.png', dpi=150)
plt.show()
 
# ── Bar Chart Comparison ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
models  = ['LSTM', 'Transformer']
accs    = [acc_lstm, acc_trans]
f1s     = [f1_lstm, f1_trans]
x       = np.arange(len(models))
w       = 0.35
ax.bar(x - w/2, accs, w, label='Accuracy', color='steelblue')
ax.bar(x + w/2, f1s,  w, label='F1-Score', color='darkorange')
ax.set_xticks(x); ax.set_xticklabels(models)
ax.set_ylim(0, 1.1)
ax.set_title('LSTM vs Transformer — Performance Comparison')
ax.set_ylabel('Score')
ax.legend(); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('task4_comparison_bar.png', dpi=150)
plt.show()
print("\nPlots saved.")