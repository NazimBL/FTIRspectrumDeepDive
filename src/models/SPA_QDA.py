import os
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneOut
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, accuracy_score


# --- CLASS: Successive Projection Algorithm (SPA) ---
class SPA:
    def __init__(self, n_features_to_select=2):
        self.n_features = n_features_to_select
        self.selected_indices_ = []

    def fit(self, X, y=None):
        n_samples, n_vars = X.shape
        selected = []

        # Step 1: Initialize with variable having max variance
        start_idx = np.argmax(np.var(X, axis=0))
        selected.append(start_idx)

        X_projected = X.copy()

        for i in range(1, self.n_features):
            x_last = X_projected[:, selected[-1]].reshape(-1, 1)

            numerator = np.dot(x_last.T, X_projected)
            denominator = np.dot(x_last.T, x_last)
            if denominator == 0: denominator = 1e-10

            projection_factor = numerator / denominator
            X_projected = X_projected - np.dot(x_last, projection_factor)

            norms = np.linalg.norm(X_projected, axis=0)
            norms[selected] = -1

            best_new_idx = np.argmax(norms)
            selected.append(best_new_idx)

        self.selected_indices_ = selected
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


# --- MAIN SCRIPT ---

# 1. Load Data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_file = os.path.join(BASE_DIR, "data", "processed", "preprocessed_spectra_data.csv")
PLOT_FILE_HIST = os.path.join(BASE_DIR, "output", "plots", "SPA_hist.png")
PLOT_FILE_SEP = os.path.join(BASE_DIR, "output", "plots", "paper_features_separation.png")

if not os.path.exists(data_file):
    print(f"Error: {data_file} not found. Run the preprocessing script first.")
    exit()

df = pd.read_csv(data_file)
y_labels = df['Diagnosis'].apply(lambda x: 1 if str(x).lower() == 'ad' else 0).values
X_spectra = df.iloc[:, 2:].values
wavenumbers = df.columns[2:].astype(float)

print(f"Loaded Data: {X_spectra.shape}")
print(f"Class Balance: {np.sum(y_labels)} AD, {len(y_labels) - np.sum(y_labels)} Control")

# 2. Setup LOOCV
loo = LeaveOneOut()
y_true = []
y_pred = []
selected_waves_history = []

print("\nStarting LOOCV with Forced Features (1628, 1181) & Balanced Priors...")
print("-" * 80)
print(f"{'Test Patient':<15} | {'True':<8} | {'Pred':<8} | {'Result':<10} | {'Features (cm-1)'}")
print("-" * 80)

for train_index, test_index in loo.split(X_spectra):
    X_train, X_test = X_spectra[train_index], X_spectra[test_index]
    y_train, y_test = y_labels[train_index], y_labels[test_index]
    test_patient_id = df.iloc[test_index[0]]['Patient']

    # --- STEP A: Manual Feature Selection (Replicating Paper) ---
    target_waves = [1628.0, 1181.0]
    selected_indices = []
    for target in target_waves:
        # Find index closest to target wavenumber
        idx = (np.abs(wavenumbers - target)).argmin()
        selected_indices.append(idx)

    X_train_spa = X_train[:, selected_indices]
    X_test_spa = X_test[:, selected_indices]

    selected_waves = wavenumbers[selected_indices]
    selected_waves_history.append(selected_waves)

    # --- STEP B: QDA Classification ---
    # priors=[0.5, 0.5] FORCES the model to treat classes equally, fixing the 0% specificity
    qda = QuadraticDiscriminantAnalysis(reg_param=0.05, priors=[0.5, 0.5])
    qda.fit(X_train_spa, y_train)

    # Predict
    prediction = qda.predict(X_test_spa)[0]
    y_true.append(y_test[0])
    y_pred.append(prediction)

    # Log
    result_str = "CORRECT" if prediction == y_test[0] else "WRONG"
    true_str = "AD" if y_test[0] == 1 else "Ctrl"
    pred_str = "AD" if prediction == 1 else "Ctrl"
    waves_str = ", ".join([f"{w:.1f}" for w in selected_waves])
    print(f"{test_patient_id:<15} | {true_str:<8} | {pred_str:<8} | {result_str:<10} | {waves_str}")

# --- 3. EVALUATION ---
print("-" * 80)
conf_matrix = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = conf_matrix.ravel()

sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
accuracy = accuracy_score(y_true, y_pred)

print("\n--- FINAL RESULTS (LOOCV) ---")
print(f"Confusion Matrix:\n{conf_matrix}")
print(f"True Positives (AD):      {tp}")
print(f"False Negatives (AD):     {fn}")
print(f"True Negatives (Ctrl):    {tn}")
print(f"False Positives (Ctrl):   {fp}")
print("-" * 30)
print(f"Accuracy:    {accuracy:.2%}")
print(f"Sensitivity: {sensitivity:.2%}")
print(f"Specificity: {specificity:.2%}")

# --- 4. VISUALIZATION ---
# Plot 1: Histogram (Will show just the two forced features)
all_selected_waves = np.concatenate(selected_waves_history)
plt.figure(figsize=(10, 5))
plt.hist(all_selected_waves, bins=50, color='purple', alpha=0.7)
plt.title("Forced Features Histogram (Validation)")
plt.xlim(1800, 900)
plt.savefig(PLOT_FILE_HIST)

# Plot 2: Scatter Plot of the Paper's Features
# This visualizes if 1628 and 1181 ACTUALLY separate the data
indices_forced = selected_indices  # Taken from last loop iteration
f1_idx, f2_idx = indices_forced[0], indices_forced[1]
f1_wave, f2_wave = wavenumbers[f1_idx], wavenumbers[f2_idx]

plt.figure(figsize=(8, 6))
plt.scatter(X_spectra[y_labels == 1, f1_idx], X_spectra[y_labels == 1, f2_idx],
            color='red', label='AD', alpha=0.7, edgecolors='k')
plt.scatter(X_spectra[y_labels == 0, f1_idx], X_spectra[y_labels == 0, f2_idx],
            color='blue', label='Control', alpha=0.7, edgecolors='k')
plt.xlabel(f"Absorbance at {f1_wave:.1f} cm-1")
plt.ylabel(f"Absorbance at {f2_wave:.1f} cm-1")
plt.title(f"Separation using Paper's Features ({f1_wave:.0f} & {f2_wave:.0f})")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.3)
plt.savefig(PLOT_FILE_SEP)