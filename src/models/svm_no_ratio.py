import os
import pandas as pd
import numpy as np
import matplotlib
from itertools import permutations

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import confusion_matrix, accuracy_score

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_FILE = os.path.join(BASE_DIR, "data", "processed", "preprocessed_spectra_data.csv")
PLOT_FILE = os.path.join(BASE_DIR, "output", "plots", "svm_raw_distribution.png")
DOWNSAMPLE_STEP = 1  # Keeping consistency with your Ratio run
TOP_K_CANDIDATES = 10  # Keeping consistency: Select Top 2 Raw Wavenumbers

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

# --- NO RATIO GENERATION STEP ---
# We use the raw absorbance values directly
X_features = X_raw[:, ::DOWNSAMPLE_STEP]
feature_names = raw_wavenumbers[::DOWNSAMPLE_STEP].astype(str)

print(f"Total Raw Features: {X_features.shape[1]}")

# --- Step 2: LOOCV ---
loo = LeaveOneOut()
y_true, y_pred = [], []
top_feature_log = []

print(f"\n--- Starting SVM LOOCV (Raw Wavenumbers Only) ---")
print("-" * 110)
print(f"{'Patient':<10} | {'True':<5} | {'Pred':<5} | {'Result':<8} | {'Best Raw Wavenumber Found'}")
print("-" * 110)

for train_idx, test_idx in loo.split(X_features):
    X_train, X_test = X_features[train_idx], X_features[test_idx]
    y_train, y_test = y_labels[train_idx], y_labels[test_idx]

    # A. FEATURE SELECTION (SelectKBest)
    # Pick the top 2 individual wavenumbers that best separate the training set
    selector = SelectKBest(score_func=f_classif, k=TOP_K_CANDIDATES)

    with np.errstate(divide='ignore', invalid='ignore'):
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)

    # Log the best feature
    current_names = feature_names[selector.get_support()]
    top_feature_log.append(current_names[0])

    # B. SCALING (RobustScaler)
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_test_scaled = scaler.transform(X_test_selected)

    # C. SVM CLASSIFICATION
    # Exact same parameters as your successful Ratio run
    svm = SVC(kernel='linear', class_weight='balanced', max_iter=100000, tol=1e-4)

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
    print(f"{df.iloc[test_idx[0]]['Patient']:<10} | {t_lbl:<5} | {p_lbl:<5} | {res:<8} | {current_names[0]} cm-1")

# ==========================================
# EVALUATION
# ==========================================
print("-" * 110)
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
acc = accuracy_score(y_true, y_pred)
sens = tp / (tp + fn) if (tp + fn) > 0 else 0
spec = tn / (tn + fp) if (tn + fp) > 0 else 0

print(f"\nFinal Accuracy (RAW): {acc:.2%}")
print(f"Sensitivity:        {sens:.2%}")
print(f"Specificity:        {spec:.2%}")
print(f"Confusion Matrix:\n{cm}")

# ==========================================
# PLOT THE BEST RAW FEATURE
# ==========================================
from collections import Counter

counts = Counter(top_feature_log)
best_feat_name, count = counts.most_common(1)[0]

print(f"\nMost Selected Raw Feature: {best_feat_name} cm-1 (Selected in {count}/{len(y_labels)} folds)")

# Find index and Plot
idx = np.where(feature_names == best_feat_name)[0][0]
plt.figure(figsize=(8, 6))

# Plot AD
ad_vals = X_features[y_labels == 1, idx]
plt.scatter(range(len(ad_vals)), ad_vals, color='red', label='AD', s=50, edgecolors='k')

# Plot Ctrl
ctrl_vals = X_features[y_labels == 0, idx]
plt.scatter(range(len(ctrl_vals)), ctrl_vals, color='blue', label='Ctrl', s=50, edgecolors='k')

plt.title(f"Distribution of Raw Wavenumber: {best_feat_name} cm⁻¹")
plt.ylabel("Absorbance Value")
plt.xlabel("Sample Index")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(PLOT_FILE)