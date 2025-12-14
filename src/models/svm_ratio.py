import os
import pandas as pd
import numpy as np
import matplotlib
from itertools import permutations

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import confusion_matrix, accuracy_score

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_FILE = os.path.join(BASE_DIR, "data", "processed", "preprocessed_spectra_data.csv")
PLOT_FILE = os.path.join(BASE_DIR, "output", "plots", "svm_ratio_distribution.png")
DOWNSAMPLE_STEP = 1
TOP_K_CANDIDATES =10  # Only let the SVM see the top 20 ratios (Replicates "Feature Selection")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def generate_ratios_robust(X, column_names):
    """
    Generates ratios with protection against infinity/NaNs
    """
    n_features = X.shape[1]
    ratio_data = []
    ratio_names = []

    # Use Float64 for precision during division
    X_matrix = X.astype(np.float64)
    idx_pairs = list(permutations(range(n_features), 2))

    print(f"Generating {len(idx_pairs)} ratio features...")

    for idx_num, idx_den in idx_pairs:
        numerator = X_matrix[:, idx_num]
        denominator = X_matrix[:, idx_den]

        # 1. Protect against Division by Zero
        # Replace 0 with a tiny number (epsilon)
        denominator = np.where(np.abs(denominator) < 1e-9, 1e-9, denominator)

        ratio = numerator / denominator

        # 2. Clip Exploding Values (e.g., 0.1 / 0.000001 = 100,000)
        # We clip ratios to [-100, 100] to stop the SVM from crashing
        ratio = np.clip(ratio, -100, 100)

        ratio_data.append(ratio)
        ratio_names.append(f"{column_names[idx_num]}/{column_names[idx_den]}")

    return np.column_stack(ratio_data), np.array(ratio_names)


# ==========================================
# MAIN SCRIPT
# ==========================================

if not os.path.exists(DATA_FILE):
    print(f"Error: {DATA_FILE} not found.")
    exit()

df = pd.read_csv(DATA_FILE)
y_labels = df['Diagnosis'].apply(lambda x: 1 if str(x).lower() in ['ad', 'alzheimers'] else 0).values
raw_wavenumbers = df.columns[2:].astype(float)
X_raw = df.iloc[:, 2:].values

print(f"Data: {X_raw.shape} | Class Balance: {np.sum(y_labels)} AD, {len(y_labels) - np.sum(y_labels)} Ctrl")

# --- Step 1: Generate Ratios ---
X_downsampled = X_raw[:, ::DOWNSAMPLE_STEP]
wavenumbers_downsampled = raw_wavenumbers[::DOWNSAMPLE_STEP]
X_ratios, ratio_names = generate_ratios_robust(X_downsampled, wavenumbers_downsampled)

print(f"Total Ratios: {X_ratios.shape[1]}")

# --- Step 2: LOOCV with T-Test Pre-Screening ---
loo = LeaveOneOut()
y_true, y_pred = [], []
top_feature_log = []

print(f"\n--- Starting SVM LOOCV (Pre-Screening Top {TOP_K_CANDIDATES} Ratios) ---")
print("-" * 110)
print(f"{'Patient':<10} | {'True':<5} | {'Pred':<5} | {'Result':<8} | {'Best Ratio found in Training'}")
print("-" * 110)

for train_idx, test_idx in loo.split(X_ratios):
    X_train, X_test = X_ratios[train_idx], X_ratios[test_idx]
    y_train, y_test = y_labels[train_idx], y_labels[test_idx]

    # A. PRE-SCREENING (The Paper's "Selection" Step)
    # We use ANOVA F-value (standard for T-test filtering) to pick the Top K candidates
    # This removes the 3,980 "useless" ratios that confuse the model
    selector = SelectKBest(score_func=f_classif, k=TOP_K_CANDIDATES)

    # Handle potential warnings in f_classif (div by zero variance)
    with np.errstate(divide='ignore', invalid='ignore'):
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)

    # Get names of selected features
    current_names = ratio_names[selector.get_support()]
    top_feature_log.append(current_names[0])  # Log the #1 best ratio for this fold

    # B. Scaling (Crucial for SVM convergence)
    # Use RobustScaler to handle outliers in ratios
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_test_scaled = scaler.transform(X_test_selected)

    # C. SVM Classification
    # Increased max_iter to 100,000 to FIX CONVERGENCE WARNINGS
    svm = SVC(kernel='linear', class_weight='balanced', max_iter=100000, tol=1e-4)

    # Light tuning of C on the small candidate set
    param_grid = {'C': [0.01, 0.1, 1, 10]}
    grid = GridSearchCV(svm, param_grid, cv=3, scoring='accuracy', n_jobs=1)
    grid.fit(X_train_scaled, y_train)

    best_model = grid.best_estimator_
    prediction = best_model.predict(X_test_scaled)[0]

    y_true.append(y_test[0])
    y_pred.append(prediction)

    # Log
    res = "CORRECT" if prediction == y_test[0] else "WRONG"
    t_lbl = "AD" if y_test[0] == 1 else "Ctrl"
    p_lbl = "AD" if prediction == 1 else "Ctrl"
    print(f"{df.iloc[test_idx[0]]['Patient']:<10} | {t_lbl:<5} | {p_lbl:<5} | {res:<8} | {current_names[0]}")

# ==========================================
# EVALUATION
# ==========================================
print("-" * 110)
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
acc = accuracy_score(y_true, y_pred)
sens = tp / (tp + fn) if (tp + fn) > 0 else 0
spec = tn / (tn + fp) if (tn + fp) > 0 else 0

print(f"\nFinal Accuracy: {acc:.2%}")
print(f"Sensitivity:    {sens:.2%}")
print(f"Specificity:    {spec:.2%}")
print(f"Confusion Matrix:\n{cm}")

# ==========================================
# PLOT THE MOST CONSISTENT RATIO
# ==========================================
from collections import Counter

counts = Counter(top_feature_log)
best_ratio_name, count = counts.most_common(1)[0]

print(f"\nMost Selected Ratio: {best_ratio_name} (Selected in {count}/{len(y_labels)} folds)")

# Find index and Plot
idx = np.where(ratio_names == best_ratio_name)[0][0]
plt.figure(figsize=(8, 6))

# Plot AD
ad_vals = X_ratios[y_labels == 1, idx]
plt.scatter(range(len(ad_vals)), ad_vals, color='red', label='AD', s=50, edgecolors='k')

# Plot Ctrl
ctrl_vals = X_ratios[y_labels == 0, idx]
plt.scatter(range(len(ctrl_vals)), ctrl_vals, color='blue', label='Ctrl', s=50, edgecolors='k')

plt.title(f"Distribution of {best_ratio_name}")
plt.ylabel("Ratio Value")
plt.xlabel("Sample Index")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(PLOT_FILE)