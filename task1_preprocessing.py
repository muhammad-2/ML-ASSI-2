"""
Task 1: EEG Preprocessing
- Loads all .edf files from data/ folder
- Applies band-pass filtering (8-30 Hz)
- Epochs into 3-second windows
- Normalizes the data
"""

import mne
import numpy as np
import matplotlib.pyplot as plt
import glob
import os

# ─── Settings ─────────────────────────────────────────────────────────────────
FMIN, FMAX = 8, 30      # Band-pass filter range in Hz
EPOCH_TMIN = 0.0        # Epoch start (seconds relative to event)
EPOCH_TMAX = 3.0        # Epoch end   (3-second window)
EVENT_IDS  = {'rest': 1, 'left': 2, 'right': 3, 'feet': 4}

# ─── Step 1: Load Specific EEG Files ────────────────────────────────
print("Loading specific .edf files from data/ folder...")
edf_files = ['data/S001/S001R04.edf', 'data/S001/S001R08.edf', 'data/S001/S001R12.edf']

epochs_list = []
first_raw = None
for f in edf_files:
    try:
        raw = mne.io.read_raw_edf(f, preload=True, verbose=False)
        if raw.info['sfreq'] != 160:
            print(f"Skipping {f}: sfreq {raw.info['sfreq']} != 160")
            continue
        if first_raw is None:
            first_raw = raw.copy()
        raw.filter(FMIN, FMAX, fir_design='firwin', skip_by_annotation='edge', verbose=False)
        run = int(f.split('R')[1].split('.')[0])
        if run == 4:
            event_id = {'T0': 1, 'T1': 2, 'T2': 3}
        elif run == 8:
            event_id = {'T0': 1, 'T1': 2, 'T2': 4}
        elif run == 12:
            event_id = {'T0': 1, 'T1': 3, 'T2': 4}
        events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose=False)
        epochs = mne.Epochs(raw, events, event_id=None, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX, baseline=None, preload=True, verbose=False)
        epochs_list.append(epochs)
    except Exception as e:
        print(f"Error loading {f}: {e}")

if not epochs_list:
    raise ValueError("No epochs loaded.")

epochs = mne.concatenate_epochs(epochs_list, verbose=False)

print(f"Epochs created: {len(epochs)} total")
print(f"Epoch shape (n_epochs, n_channels, n_timepoints): {epochs.get_data().shape}")

# Get raw and filtered data for plotting from first_raw
if first_raw is not None:
    n_samples = int(3 * first_raw.info['sfreq'])
    raw_data = first_raw.get_data()[:1, :n_samples].flatten()
    first_raw.filter(FMIN, FMAX, fir_design='firwin', skip_by_annotation='edge', verbose=False)
    filtered_data = first_raw.get_data()[:1, :n_samples].flatten()
else:
    raw_data = epochs.get_data()[0, 0, :]
    filtered_data = raw_data  # fallback

# ─── Step 4: Normalize EEG Data ───────────────────────────────────────────────
print("Normalizing EEG data (z-score per channel per epoch)...")
X = epochs.get_data()           # Shape: (n_epochs, n_channels, n_times)
y = epochs.events[:, -1]        # Labels (1,2,3,4)

# Map to 0,1,2,3
y = y - 1

# Z-score normalization across time axis for each epoch and channel
X_mean = X.mean(axis=2, keepdims=True)
X_std  = X.std(axis=2, keepdims=True)
X_norm = (X - X_mean) / (X_std + 1e-8)

print(f"Normalized data shape: {X_norm.shape}")
print(f"Mean (should be ~0): {X_norm.mean():.4f}")
print(f"Std  (should be ~1): {X_norm.std():.4f}")

# ─── Save for use in other tasks ──────────────────────────────────────────────
np.save('X_norm.npy', X_norm)
np.save('y_labels.npy', y)
print("Saved: X_norm.npy and y_labels.npy")

# ─── Step 5: Plot Raw vs Filtered vs Normalized Signal ───────────────────────
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

# Plot raw signal
axes[0].plot(raw_data, color='steelblue', linewidth=0.8)
axes[0].set_title(f'Raw EEG Signal — Channel {raw.ch_names[0]}')
axes[0].set_ylabel('Amplitude (µV)')

# Plot filtered signal
axes[1].plot(filtered_data, color='darkgreen', linewidth=0.8)
axes[1].set_title('Filtered EEG Signal (8-30 Hz)')
axes[1].set_ylabel('Amplitude (µV)')

# Plot normalized signal (from first epoch)
axes[2].plot(X_norm[0, 0, :], color='darkorange', linewidth=0.8)
axes[2].set_title('Normalized EEG Signal (z-score)')
axes[2].set_ylabel('Amplitude (normalized)')
axes[2].set_xlabel('Time (samples)')

plt.tight_layout()
plt.savefig('task1_signal_plot.png', dpi=150)
print("Plot saved: task1_signal_plot.png")