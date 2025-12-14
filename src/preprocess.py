import matplotlib

matplotlib.use('TkAgg')

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from brukeropusreader import read_file
from scipy.signal import savgol_filter
from scipy import sparse
from scipy.sparse.linalg import spsolve

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_folder = os.path.join(BASE_DIR, "data", "raw")
metadata_file = os.path.join(data_folder, "Metadata for AD-buccal cells study.csv")
processed_file = os.path.join(BASE_DIR, "data", "processed", "preprocessed_spectra_data.csv")
plot_file = os.path.join(BASE_DIR, "output", "plots", "processed_spectraL2.png")


# --- HELPERS ---
def baseline_als(y, lam, p, niter=10):
    """ Asymmetric Least Squares Smoothing """
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    w = np.ones(L)
    for i in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + lam * D.dot(D.transpose())
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def vector_normalize(spectrum):
    """ L2 Vector Normalization to correct for sample thickness """
    norm_factor = np.sqrt(np.sum(spectrum ** 2))
    if norm_factor == 0: return spectrum
    return spectrum / norm_factor


# --- 1. LOAD DATA ---
print("Loading Metadata...")
if not os.path.exists(metadata_file):
    print("Metadata not found.")
    exit()

meta = pd.read_csv(metadata_file)
meta['Code'] = meta['Code'].astype(str).str.strip()
diagnosis_map = dict(zip(meta['Code'], meta['Clinical diagnosis (AD/Control)']))

spectra_list = []
print("Reading raw files...")

if not os.path.exists(data_folder):
    print("Data folder not found.")
    exit()

for filename in os.listdir(data_folder):
    if filename.startswith("MP") and "." in filename and "xlsx" not in filename:
        try:
            patient_id_raw = filename.split('.')[0]
            number_part = patient_id_raw.replace("MP", "")
            if not number_part.isdigit(): continue
            patient_code = f"MP{int(number_part):02d}"

            if patient_code in diagnosis_map:
                opus_data = read_file(os.path.join(data_folder, filename))
                wavenumbers = opus_data.get_range()

                # Absorbance Extraction Logic
                if "AB" in opus_data and np.sum(np.abs(opus_data["AB"])) > 1e-5:
                    absorbance = opus_data["AB"]
                else:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        absorbance = -np.log10(opus_data["ScSm"] / opus_data["ScRf"])
                        absorbance = np.nan_to_num(absorbance)

                # Flip if decreasing
                if wavenumbers[0] > wavenumbers[-1]:
                    wavenumbers = wavenumbers[::-1]
                    absorbance = absorbance[::-1]

                spectra_list.append({
                    'Patient': patient_code,
                    'Diagnosis': diagnosis_map[patient_code],
                    'Wavenumbers': wavenumbers,
                    'Absorbance': absorbance
                })
        except Exception as e:
            print(f"Skipped {filename}: {e}")

if not spectra_list: exit()

# --- 2. AVERAGING ---
common_x = spectra_list[0]['Wavenumbers']
aligned_data = []
for entry in spectra_list:
    y_interp = np.interp(common_x, entry['Wavenumbers'], entry['Absorbance'])
    aligned_data.append([entry['Patient'], entry['Diagnosis']] + list(y_interp))

df_raw = pd.DataFrame(aligned_data, columns=['Patient', 'Diagnosis'] + list(common_x))
df_avg = df_raw.groupby(['Patient', 'Diagnosis']).mean().reset_index()
print(f"Averaged down to {len(df_avg)} unique patients.")

# --- 3. PREPROCESSING (Truncate -> Baseline -> Smooth -> NORMALIZE) ---
print("Applying Pipeline: Truncate -> Baseline -> Smooth -> Normalize...")

processed_spectra = []
mask_idx = np.where((common_x >= 900) & (common_x <= 1800))[0]
processed_wavenumbers = common_x[mask_idx]

for index, row in df_avg.iterrows():
    raw_spectrum = row.values[2:].astype(float)

    # A. Truncate
    truncated_y = raw_spectrum[mask_idx]

    # B. Baseline Correction
    baseline = baseline_als(truncated_y, lam=100000, p=0.001)
    corrected_y = truncated_y - baseline

    # C. Smoothing
    smoothed_y = savgol_filter(corrected_y, window_length=15, polyorder=2)

    # D. NORMALIZATION (The Missing Step!)
    normalized_y = vector_normalize(smoothed_y)

    processed_spectra.append(normalized_y)

df_processed = pd.DataFrame(processed_spectra, columns=processed_wavenumbers)
df_processed['Patient'] = df_avg['Patient']
df_processed['Diagnosis'] = df_avg['Diagnosis']

# --- 4. EXPORT ---
cols = list(df_processed.columns)
cols.remove('Patient')
cols.remove('Diagnosis')
new_order = ['Patient', 'Diagnosis'] + cols
df_final = df_processed[new_order]
df_final.to_csv(processed_file, index=False)
print("Saved 'preprocessed_spectra_data.csv' (Now Normalized!)")

# --- 5. PLOT ---
plt.figure(figsize=(10, 6))
colors = {'AD': 'red', 'control': 'blue', 'Control': 'blue'}
for diagnosis in ['AD', 'control']:
    subset = df_processed[df_processed['Diagnosis'].str.lower() == diagnosis.lower()]
    if not subset.empty:
        numeric_data = subset.drop(columns=['Patient', 'Diagnosis'])
        plt.plot(numeric_data.columns, numeric_data.mean(axis=0),
                 color=colors.get(diagnosis, 'black'), linewidth=2, label=f"{diagnosis} Mean")

plt.xlim(1800, 900)
plt.title("Preprocessed Spectra (Normalized)")
plt.legend()
plt.savefig(plot_file)
plt.show()