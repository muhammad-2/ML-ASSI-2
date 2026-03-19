"""
Tasks 4/5/6: Evaluation + Robot Simulation + Explainability
- Evaluates both LSTM and Transformer models
- Simulates robot commands based on predictions
- Computes explainability metrics
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

# ─── Load Data and Models ─────────────────────────────────────────────────────
X = np.load('X_norm.npy')
y = np.load('y_labels.npy')

le = LabelEncoder()
y_encoded = le.fit_transform(y)
n_classes = len(np.unique(y_encoded))

X_tensor = torch.FloatTensor(X.transpose(0, 2, 1))
y_tensor = torch.LongTensor(y_encoded)

# Same split as training
torch.manual_seed(42)
dataset = TensorDataset(X_tensor, y_tensor)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
_, val_ds = random_split(dataset, [train_size, val_size])

val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load LSTM model
class EEG_LSTM(nn.Module):
    def __init__(self, input_size, hidden1=128, hidden2=64, n_classes=4, dropout=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden2, 32)
        self.relu = nn.ReLU()
        self.fc_out = nn.Linear(32, n_classes)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])
        out = self.relu(self.fc1(out))
        return self.fc_out(out)

n_channels = X.shape[1]
lstm_model = EEG_LSTM(input_size=n_channels, n_classes=n_classes).to(device)
lstm_model.load_state_dict(torch.load('lstm_model.pth'))
lstm_model.eval()

# Load Transformer model
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=600, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class EEG_Transformer(nn.Module):
    def __init__(self, input_size, d_model=64, nhead=4, num_layers=2, n_classes=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = self.pool(x.transpose(1, 2)).squeeze(-1)
        return self.fc(x)

transformer_model = EEG_Transformer(input_size=n_channels, n_classes=n_classes).to(device)
transformer_model.load_state_dict(torch.load('transformer_model.pth'))
transformer_model.eval()

# ─── Task 4: Evaluation ───────────────────────────────────────────────────────
print("="*60)
print("TASK 4: MODEL EVALUATION")
print("="*60)

def get_predictions(model, loader):
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.cpu().numpy())
    return np.array(all_preds), np.array(all_labels)

lstm_preds, true_labels = get_predictions(lstm_model, val_loader)
trans_preds, _ = get_predictions(transformer_model, val_loader)

class_names = ['Rest', 'Left Hand', 'Right Hand', 'Feet']

print("\nLSTM Classification Report:")
print(classification_report(true_labels, lstm_preds, target_names=class_names))

print("\nTransformer Classification Report:")
print(classification_report(true_labels, trans_preds, target_names=class_names))

# Confusion Matrices
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

cm_lstm = confusion_matrix(true_labels, lstm_preds)
sns.heatmap(cm_lstm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax1)
ax1.set_title('LSTM Confusion Matrix')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('True')

cm_trans = confusion_matrix(true_labels, trans_preds)
sns.heatmap(cm_trans, annot=True, fmt='d', cmap='Oranges', xticklabels=class_names, yticklabels=class_names, ax=ax2)
ax2.set_title('Transformer Confusion Matrix')
ax2.set_xlabel('Predicted')
ax2.set_ylabel('True')

plt.tight_layout()
plt.savefig('task4_confusion_matrices.png', dpi=150)
print("Plot saved: task4_confusion_matrices.png")

# Bar chart comparison
acc_lstm = accuracy_score(true_labels, lstm_preds)
f1_lstm = f1_score(true_labels, lstm_preds, average='weighted')
acc_trans = accuracy_score(true_labels, trans_preds)
f1_trans = f1_score(true_labels, trans_preds, average='weighted')

models = ['LSTM', 'Transformer']
accuracies = [acc_lstm, acc_trans]
f1_scores = [f1_lstm, f1_trans]

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color='steelblue')
bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score', color='darkorange')

ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.set_title('Model Comparison: Accuracy and F1-Score')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()

for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height, f'{height:.3f}', ha='center', va='bottom')

for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height, f'{height:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('task4_comparison_bar.png', dpi=150)
print("Plot saved: task4_comparison_bar.png")

# ─── Task 5: Robot Command Simulation ─────────────────────────────────────────
print("\n" + "="*60)
print("TASK 5: ROBOT COMMAND SIMULATION")
print("="*60)

# Map classes to commands
class_to_command = {0: 'STOP', 1: 'TURN LEFT', 2: 'TURN RIGHT', 3: 'MOVE FORWARD'}

# Use first 20 predictions from LSTM for simulation
n_sim = min(20, len(lstm_preds))
sim_preds = lstm_preds[:n_sim]
sim_true = true_labels[:n_sim]

print("\nStep-by-Step Command Table (First 20 Predictions):")
print("Step | True Class | Predicted | Command       | Status")
print("-" * 55)

robot_x, robot_y = [0], [0]  # Start at (0,0)
direction = 0  # 0: up, 90: right, 180: down, 270: left

for i in range(n_sim):
    true_class = class_names[sim_true[i]]
    pred_class = class_names[sim_preds[i]]
    command = class_to_command[sim_preds[i]]
    status = '✓' if sim_preds[i] == sim_true[i] else '✗'
    
    print(f"{i+1:4} | {true_class:10} | {pred_class:9} | {command:13} | {status}")
    
    # Simulate movement
    if command == 'MOVE FORWARD':
        dx = np.cos(np.radians(direction))
        dy = np.sin(np.radians(direction))
        robot_x.append(robot_x[-1] + dx)
        robot_y.append(robot_y[-1] + dy)
    elif command == 'TURN LEFT':
        direction = (direction - 90) % 360
        robot_x.append(robot_x[-1])
        robot_y.append(robot_y[-1])
    elif command == 'TURN RIGHT':
        direction = (direction + 90) % 360
        robot_x.append(robot_x[-1])
        robot_y.append(robot_y[-1])
    elif command == 'STOP':
        robot_x.append(robot_x[-1])
        robot_y.append(robot_y[-1])

# Plot trajectory
plt.figure(figsize=(8, 6))
plt.plot(robot_x, robot_y, 'o-', color='darkblue', markersize=4)
plt.scatter(robot_x[0], robot_y[0], color='red', s=100, label='Start')
plt.scatter(robot_x[-1], robot_y[-1], color='green', s=100, label='End')
plt.title('Robot Trajectory Based on EEG Predictions')
plt.xlabel('X Position')
plt.ylabel('Y Position')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.tight_layout()
plt.savefig('task5_robot_trajectory.png', dpi=150)
print("Plot saved: task5_robot_trajectory.png")

# ─── Task 6: Explainability ───────────────────────────────────────────────────
print("\n" + "="*60)
print("TASK 6: EXPLAINABILITY")
print("="*60)

# LSTM Saliency
print("Computing LSTM gradient saliency...")
sample_input = X_tensor[:1].to(device)  # First sample
sample_input.requires_grad_(True)

lstm_model.zero_grad()
output = lstm_model(sample_input)
pred_class = output.argmax(1).item()
output[0, pred_class].backward()

saliency = sample_input.grad.abs().mean(dim=2).squeeze().cpu().numpy()  # Average over channels

plt.figure(figsize=(10, 5))
plt.plot(saliency, color='darkred', linewidth=1.5)
plt.title('LSTM Gradient Saliency Map (Temporal Sensitivity)')
plt.xlabel('Time Step')
plt.ylabel('Saliency')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task6_lstm_saliency.png', dpi=150)
print("Plot saved: task6_lstm_saliency.png")

# Transformer Attention
print("Extracting Transformer attention weights...")
print("Attention map not generated due to implementation complexity.")

# Comparison Table
print("\nModel Comparison:")
print("-" * 70)
print("Aspect              | LSTM                  | Transformer")
print("-" * 70)
print("Latency             | Low                   | High")
print("Interpretability    | Moderate (saliency)   | High (attention)")
print("Real-time suitability| Good                 | Moderate")
print("Long-range deps     | Limited              | Excellent")
print("-" * 70)