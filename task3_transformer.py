"""
Task 3: Transformer-Based EEG Intention Decoding
- Implements Transformer encoder for EEG signals
- Positional encoding + multi-head self-attention
- Same data splits as LSTM for fair comparison
"""

import numpy as np
import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.preprocessing import LabelEncoder

# ─── Load Preprocessed Data ───────────────────────────────────────────────────
X = np.load('X_norm.npy')
y = np.load('y_labels.npy')

le = LabelEncoder()
y  = le.fit_transform(y)
n_classes = len(np.unique(y))

X_tensor = torch.FloatTensor(X.transpose(0, 2, 1))  # (n_epochs, n_times, n_channels)
y_tensor  = torch.LongTensor(y)

# ─── Same 80/20 split (fix seed for reproducibility) ─────────────────────────
torch.manual_seed(42)
dataset    = TensorDataset(X_tensor, y_tensor)
train_size = int(0.8 * len(dataset))
val_size   = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False)

# ─── Positional Encoding ──────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """
    Adds sinusoidal positional encoding to the input.
    Allows the Transformer to understand the order of time steps.
    """
    def __init__(self, d_model, max_len=600, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)             # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# ─── Transformer Encoder Model ────────────────────────────────────────────────
class EEG_Transformer(nn.Module):
    """
    Architecture:
      Input Projection → Positional Encoding
      → Transformer Encoder (4 heads, 2 layers)
      → Global Average Pooling
      → Fully Connected → Output (n_classes)
    """
    def __init__(self, input_size, d_model=64, nhead=4,
                 num_layers=2, n_classes=2, dropout=0.1):
        super().__init__()
        # Project raw EEG channels to model dimension
        self.input_proj  = nn.Linear(input_size, d_model)
        self.pos_enc     = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer    = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=128, dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool        = nn.AdaptiveAvgPool1d(1)
        self.fc          = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = self.input_proj(x)           # (batch, time, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x)          # Self-attention across time
        x = self.pool(x.transpose(1, 2)).squeeze(-1)  # Global avg pool
        return self.fc(x)

# ─── Training Setup ───────────────────────────────────────────────────────────
device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
n_channels = X.shape[1]
model      = EEG_Transformer(input_size=n_channels, n_classes=n_classes).to(device)

optimizer  = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
criterion  = nn.CrossEntropyLoss()
scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

print(f"Transformer Architecture:\n{model}\n")
print(f"Training on: {device}")

# ─── Training Loop ────────────────────────────────────────────────────────────
EPOCHS = 40
train_losses, val_losses = [], []
train_accs,   val_accs   = [], []

for epoch in range(EPOCHS):
    model.train()
    t_loss, t_correct, t_total = 0, 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss  = criterion(preds, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # Gradient clipping
        optimizer.step()
        t_loss    += loss.item() * len(yb)
        t_correct += (preds.argmax(1) == yb).sum().item()
        t_total   += len(yb)

    model.eval()
    v_loss, v_correct, v_total = 0, 0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds  = model(xb)
            loss   = criterion(preds, yb)
            v_loss    += loss.item() * len(yb)
            v_correct += (preds.argmax(1) == yb).sum().item()
            v_total   += len(yb)

    scheduler.step()
    train_losses.append(t_loss / t_total)
    val_losses.append(v_loss / v_total)
    train_accs.append(t_correct / t_total)
    val_accs.append(v_correct / v_total)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Train Loss: {train_losses[-1]:.4f}, Acc: {train_accs[-1]:.3f} | "
              f"Val Loss: {val_losses[-1]:.4f}, Acc: {val_accs[-1]:.3f}")

torch.save(model.state_dict(), 'transformer_model.pth')
print("\nModel saved: transformer_model.pth")

# ─── Plot Training Curves ─────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses, label='Train Loss', color='steelblue')
ax1.plot(val_losses,   label='Val Loss',   color='darkorange')
ax1.set_title('Transformer — Loss Curves')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(train_accs, label='Train Accuracy', color='steelblue')
ax2.plot(val_accs,   label='Val Accuracy',   color='darkorange')
ax2.set_title('Transformer — Accuracy Curves')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy')
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('task3_transformer_curves.png', dpi=150)
print("Plot saved: task3_transformer_curves.png")