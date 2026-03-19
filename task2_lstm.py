"""
Task 2: LSTM-Based EEG Intention Decoding (25%)
- Builds LSTM classifier for EEG time-series
- Two LSTM layers + fully connected layers
- Trains and validates on motor imagery data
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# ─── Load Preprocessed Data ───────────────────────────────────────────────────
X = np.load('X_norm.npy')   # Shape: (n_epochs, n_channels, n_times)
y = np.load('y_labels.npy') # Shape: (n_epochs,)

# Encode labels to 0, 1, 2 ...
le = LabelEncoder()
y = le.fit_transform(y)
n_classes = len(np.unique(y))

print(f"Data shape: {X.shape}")
print(f"Classes: {n_classes}, Label mapping: {dict(zip(le.classes_, range(n_classes)))}")

# LSTM expects (batch, seq_len, features)
# We treat time as sequence and channels as features
X_tensor = torch.FloatTensor(X.transpose(0, 2, 1))  # (n_epochs, n_times, n_channels)
y_tensor  = torch.LongTensor(y)

# ─── Train/Validation Split ───────────────────────────────────────────────────
dataset    = TensorDataset(X_tensor, y_tensor)
train_size = int(0.8 * len(dataset))
val_size   = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False)

# ─── LSTM Model Definition ────────────────────────────────────────────────────
class EEG_LSTM(nn.Module):
    """
    Architecture:
      Input → LSTM Layer 1 (128 units) → Dropout
            → LSTM Layer 2 (64 units)  → Dropout
            → Fully Connected (64 → 32) → ReLU
            → Output (n_classes)
    """
    def __init__(self, input_size, hidden1=128, hidden2=64, n_classes=2, dropout=0.3):
        super().__init__()
        self.lstm1   = nn.LSTM(input_size, hidden1, batch_first=True)
        self.drop1   = nn.Dropout(dropout)
        self.lstm2   = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2   = nn.Dropout(dropout)
        self.fc1     = nn.Linear(hidden2, 32)
        self.relu    = nn.ReLU()
        self.fc_out  = nn.Linear(32, n_classes)

    def forward(self, x):
        out, _  = self.lstm1(x)
        out     = self.drop1(out)
        out, _  = self.lstm2(out)
        out     = self.drop2(out[:, -1, :])   # Last time-step output
        out     = self.relu(self.fc1(out))
        return self.fc_out(out)

# ─── Training Setup ───────────────────────────────────────────────────────────
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
n_channels = X.shape[1]
model      = EEG_LSTM(input_size=n_channels, n_classes=n_classes).to(device)

optimizer  = torch.optim.Adam(model.parameters(), lr=0.001)
criterion  = nn.CrossEntropyLoss()
scheduler  = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

print(f"\nModel Architecture:\n{model}")
print(f"\nTraining on: {device}")

# ─── Training Loop ────────────────────────────────────────────────────────────
EPOCHS = 50
train_losses, val_losses   = [], []
train_accs,   val_accs     = [], []

for epoch in range(EPOCHS):
    # --- Training ---
    model.train()
    t_loss, t_correct, t_total = 0, 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss  = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        t_loss    += loss.item() * len(yb)
        t_correct += (preds.argmax(1) == yb).sum().item()
        t_total   += len(yb)

    # --- Validation ---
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

torch.save(model.state_dict(), 'lstm_model.pth')
print("\nModel saved: lstm_model.pth")

# ─── Plot Training Curves ─────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(train_losses, label='Train Loss', color='steelblue')
ax1.plot(val_losses,   label='Val Loss',   color='darkorange')
ax1.set_title('LSTM — Loss Curves')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(train_accs, label='Train Accuracy', color='steelblue')
ax2.plot(val_accs,   label='Val Accuracy',   color='darkorange')
ax2.set_title('LSTM — Accuracy Curves')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy')
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('task2_lstm_curves.png', dpi=150)
print("Plot saved: task2_lstm_curves.png")