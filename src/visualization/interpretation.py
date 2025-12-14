import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_FILE = os.path.join(BASE_DIR, "data", "processed", "preprocessed_spectra_data.csv")
PLOT_FILE = os.path.join(BASE_DIR, "output", "plots", "interpretation_zoom.png")
WAVE_NUM_1 = 1172.39  # The numerator found by your SVM
WAVE_NUM_2 = 1178.09  # The denominator found by your SVM

# ==========================================
# LOAD DATA
# ==========================================
df = pd.read_csv(DATA_FILE)
y_labels = df['Diagnosis'].apply(lambda x: 'AD' if str(x).lower() in ['ad', 'alzheimers'] else 'Control')
wavenumbers = df.columns[2:].astype(float)
X = df.iloc[:, 2:].values

# Find exact indices for the "Winning Ratio"
# We look for the closest existing column to the float values
idx1 = (np.abs(wavenumbers - WAVE_NUM_1)).argmin()
idx2 = (np.abs(wavenumbers - WAVE_NUM_2)).argmin()

real_wave1 = wavenumbers[idx1]
real_wave2 = wavenumbers[idx2]

print(f"Plotting Region: {real_wave1:.2f} cm-1  vs  {real_wave2:.2f} cm-1")

# ==========================================
# PLOT 1: SPECTRAL ZOOM (The Physics)
# ==========================================
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
# Plot average AD spectrum in this region
ad_indices = df[y_labels == 'AD'].index
ctrl_indices = df[y_labels == 'Control'].index

# Define zoom window (e.g., +/- 20 cm-1 around the feature)
zoom_mask = (wavenumbers > (real_wave1 - 30)) & (wavenumbers < (real_wave2 + 30))
zoom_waves = wavenumbers[zoom_mask]
zoom_X = X[:, zoom_mask]

# Plot Individual Lines (faint)
for i in ad_indices:
    plt.plot(zoom_waves, X[i, zoom_mask], color='red', alpha=0.1)
for i in ctrl_indices:
    plt.plot(zoom_waves, X[i, zoom_mask], color='blue', alpha=0.1)

# Plot Averages (Bold)
plt.plot(zoom_waves, X[ad_indices].mean(axis=0)[zoom_mask], color='darkred', linewidth=3, label='AD Mean')
plt.plot(zoom_waves, X[ctrl_indices].mean(axis=0)[zoom_mask], color='navy', linewidth=3, label='Ctrl Mean')

# Draw vertical lines at the feature wavenumbers
plt.axvline(x=real_wave1, color='black', linestyle='--', label=f'{real_wave1:.1f}')
plt.axvline(x=real_wave2, color='black', linestyle=':', label=f'{real_wave2:.1f}')

plt.title("Spectral Shape: 1150-1200 cm⁻¹ Region")
plt.xlabel("Wavenumber (cm⁻¹)")
plt.ylabel("Absorbance")
plt.legend()
plt.gca().invert_xaxis() # Standard IR plotting convention

# ==========================================
# PLOT 2: THE RATIO SEPARATION (The Statistics)
# ==========================================
plt.subplot(1, 2, 2)

# Calculate the ratio for everyone
ratios = X[:, idx1] / (X[:, idx2] + 1e-9)

# Create DataFrame for Boxplot
plot_df = pd.DataFrame({'Diagnosis': y_labels, 'Ratio': ratios})

sns.boxplot(x='Diagnosis', y='Ratio', data=plot_df, palette={'AD': 'red', 'Control': 'blue'})
sns.stripplot(x='Diagnosis', y='Ratio', data=plot_df, color='black', alpha=0.5, jitter=True)

plt.title(f"Ratio Distribution: {real_wave1:.1f} / {real_wave2:.1f}")
plt.ylabel("Ratio Value")

plt.tight_layout()
plt.savefig(PLOT_FILE)