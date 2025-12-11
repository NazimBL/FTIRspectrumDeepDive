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
data_folder = "data"  # Folder containing MP files
metadata_file = "Metadata for AD-buccal cells study.csv"

# --- HELPER: WHITTAKER BASELINE CORRECTION ---
def baseline_als(y, lam, p, niter=10):
    """
    Asymmetric Least Squares Smoothing (Whittaker-Eilers smoothing)
    Reference: Eilers, P.H.C. and Boelens, H.F.M. (2005)
    """
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    w = np.ones(L)
    for i in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + lam * D.dot(D.transpose())
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z

# --- 1. LOAD DATA & METADATA ---
print("Loading Metadata...")
if not os.path.exists(metadata_file):
    print(f"ERROR: Metadata file '{metadata_file}' not found.")
    exit()

meta = pd.read_csv(metadata_file)
meta['Code'] = meta['Code'].astype(str).str.strip()
diagnosis_map = dict(zip(meta['Code'], meta['Clinical diagnosis (AD/Control)']))

spectra_list = []

print("Reading and averaging raw files...")
if not os.path.exists(data_folder):
    print(f"ERROR: Data folder '{data_folder}' not found.")
    exit()

for filename in os.listdir(data_folder):
    if filename.startswith("MP") and "." in filename and "xlsx" not in filename:
        try:
            # Parse Patient ID
            patient_id_raw = filename.split('.')[0]
            number_part = patient_id_raw.replace("MP", "")
            if not number_part.isdigit(): continue
            patient_code = f"MP{int(number_part):02d}"

            if patient_code in diagnosis_map:
                # Read File
                opus_data = read_file(os.path.join(data_folder, filename))

                # Extract Absorbance (Calculated manually if AB is missing/flat)
                wavenumbers = opus_data.get_range()
                if "AB" in opus_data and np.sum(np.abs(opus_data["AB"])) > 1e-5:
                    absorbance = opus_data["AB"]
                else:
                    # Fallback to ScSm/ScRf calculation
                    with np.errstate(divide='ignore', invalid='ignore'):
                        absorbance = -np.log10(opus_data["ScSm"] / opus_data["ScRf"])
                        absorbance = np.nan_to_num(absorbance)

                # FIX: Flip data if wavenumbers are decreasing (4000 -> 400)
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

if not spectra_list:
    print("No spectra loaded. Check your data folder path and filenames.")
    exit()

# --- 2. STEP 1: AVERAGING (By Patient) ---
# First, align all to common x-axis
common_x = spectra_list[0]['Wavenumbers']
aligned_data = []

for entry in spectra_list:
    # Interpolate to common axis
    y_interp = np.interp(common_x, entry['Wavenumbers'], entry['Absorbance'])
    aligned_data.append([entry['Patient'], entry['Diagnosis']] + list(y_interp))

# Create DataFrame
columns = ['Patient', 'Diagnosis'] + list(common_x)
df_raw = pd.DataFrame(aligned_data, columns=columns)

# Group by Patient and Mean
df_avg = df_raw.groupby(['Patient', 'Diagnosis']).mean().reset_index()
print(f"Averaged down to {len(df_avg)} unique patients.")

# --- 3. PREPROCESSING PIPELINE ---
print("Applying Preprocessing (Truncate -> Baseline -> Smooth)...")

processed_spectra = []
processed_wavenumbers = []

# Prepare Truncation Mask (1800 - 900 cm-1)
mask_idx = np.where((common_x >= 900) & (common_x <= 1800))[0]
processed_wavenumbers = common_x[mask_idx]

for index, row in df_avg.iterrows():
    # Get the raw averaged spectrum (skip Patient/Diagnosis columns)
    raw_spectrum = row.values[2:].astype(float)

    # A. TRUNCATION
    truncated_y = raw_spectrum[mask_idx]

    # B. BASELINE CORRECTION (Whittaker)
    baseline = baseline_als(truncated_y, lam=100000, p=0.001)
    corrected_y = truncated_y - baseline

    # C. SMOOTHING (Savitzky-Golay)
    smoothed_y = savgol_filter(corrected_y, window_length=15, polyorder=2)

    processed_spectra.append(smoothed_y)

# Create final dataframe
df_processed = pd.DataFrame(processed_spectra, columns=processed_wavenumbers)
df_processed['Patient'] = df_avg['Patient']
df_processed['Diagnosis'] = df_avg['Diagnosis']

# --- 4. EXPORT TO CSV ---
print("Saving to CSV...")

# Reorder columns: Patient, Diagnosis, then Wavenumbers
cols = list(df_processed.columns)
# Remove Patient and Diagnosis from the list
cols.remove('Patient')
cols.remove('Diagnosis')
# Create new order
new_order = ['Patient', 'Diagnosis'] + cols

df_final = df_processed[new_order]
df_final.to_csv("preprocessed_spectra_data.csv", index=False)

print("Successfully saved 'preprocessed_spectra_data.csv'")

# --- 5. PLOTTING ---
plt.figure(figsize=(10, 6))
colors = {'AD': 'red', 'control': 'blue', 'Control': 'blue'}

for diagnosis in ['AD', 'control']:
    subset = df_processed[df_processed['Diagnosis'].str.lower() == diagnosis.lower()]

    if not subset.empty:
        numeric_data = subset.drop(columns=['Patient', 'Diagnosis'])

        # Plot Mean
        plt.plot(numeric_data.columns, numeric_data.mean(axis=0),
                 color=colors.get(diagnosis, 'black'), linewidth=2, label=f"{diagnosis} Mean")

        # Plot individual traces faint
        for _, row in numeric_data.iterrows():
            plt.plot(numeric_data.columns, row, color=colors.get(diagnosis, 'black'), alpha=0.1)

plt.xlim(1800, 900)  # Inverted X-axis
plt.xlabel("Wavenumber ($cm^{-1}$)")
plt.ylabel("Absorbance (Processed)")
plt.title("Preprocessed Spectra (Truncated, Baseline Corrected, Smoothed)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("processed_spectra.png")
plt.show()
print("Processing Complete.")