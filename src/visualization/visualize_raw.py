import matplotlib

matplotlib.use('TkAgg')  # Keeps the plot window working

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from brukeropusreader import read_file

# --- CONFIGURATION ---
# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_folder = os.path.join(BASE_DIR, "data", "raw")
metadata_file = os.path.join(data_folder, "Metadata for AD-buccal cells study.csv")
PLOT_FILE = os.path.join(BASE_DIR, "output", "plots", "mean_spectra_raw.png")

# --- 1. LOAD METADATA ---
print("Loading Metadata...")
meta = pd.read_csv(metadata_file)
meta.columns = meta.columns.str.strip()
meta['Code'] = meta['Code'].astype(str).str.strip()
diagnosis_map = dict(zip(meta['Code'], meta['Clinical diagnosis (AD/Control)']))

# --- 2. LOAD SPECTRA ---
spectra_data = []
print("Scanning files...")

for filename in os.listdir(data_folder):
    if filename.startswith("MP") and "." in filename and "xlsx" not in filename:
        try:
            # Parse Patient ID (e.g. MP2.0 -> MP02)
            patient_id_raw = filename.split('.')[0]
            number_part = patient_id_raw.replace("MP", "")

            if not number_part.isdigit(): continue

            # Normalize to MP01, MP02...
            patient_code = f"MP{int(number_part):02d}"

            if patient_code in diagnosis_map:
                # Read Data
                file_path = os.path.join(data_folder, filename)
                opus_data = read_file(file_path)

                # --- DATA EXTRACTION ---
                # We saw in the inspection that 'AB' exists. Use it.
                if "AB" in opus_data:
                    absorbance = opus_data["AB"]
                    wavenumbers = opus_data.get_range()
                else:
                    print(f"Skipping {filename} (No AB block)")
                    continue

                # --- CRITICAL FIX: SORT WAVENUMBERS ---
                # np.interp requires X to be increasing. FTIR is usually decreasing.
                if wavenumbers[0] > wavenumbers[-1]:
                    wavenumbers = wavenumbers[::-1]  # Flip X
                    absorbance = absorbance[::-1]  # Flip Y to match

                spectra_data.append({
                    'Patient': patient_code,
                    'Diagnosis': diagnosis_map[patient_code],
                    'Wavenumbers': wavenumbers,
                    'Absorbance': absorbance
                })

        except Exception as e:
            print(f"Error reading {filename}: {e}")

if not spectra_data:
    print("No data found! Check folder path.")
    exit()

print(f"Loaded {len(spectra_data)} spectra.")

# --- 3. AGGREGATE & PLOT ---
print("Aggregating...")

# Use the first file's wavenumbers as the "Master X-Axis"
common_x = spectra_data[0]['Wavenumbers']
aligned_rows = []
patient_labels = []
diagnosis_labels = []

for entry in spectra_data:
    # Interpolate current file to the Master X-Axis
    # This aligns files even if they have slightly different starting points
    interp_y = np.interp(common_x, entry['Wavenumbers'], entry['Absorbance'])

    aligned_rows.append(interp_y)
    patient_labels.append(entry['Patient'])
    diagnosis_labels.append(entry['Diagnosis'])

# Create DataFrame
df = pd.DataFrame(aligned_rows, columns=common_x)
df['Patient'] = patient_labels
df['Diagnosis'] = diagnosis_labels

# Average by Patient
df_avg = df.groupby(['Patient', 'Diagnosis']).mean().reset_index()

# --- 4. VISUALIZATION ---
print("Plotting...")
plt.figure(figsize=(10, 6))

colors = {'AD': 'red', 'control': 'blue', 'Control': 'blue'}  # Handle capitalization

# Plot
for diagnosis in ['AD', 'control']:  # Explicit order
    subset = df_avg[df_avg['Diagnosis'].str.lower() == diagnosis.lower()]

    if not subset.empty:
        # Get just the numeric spectral data
        numeric_data = subset.drop(columns=['Patient', 'Diagnosis'])
        x_axis = numeric_data.columns

        # Plot individual patients (thin lines)
        for _, row in numeric_data.iterrows():
            plt.plot(x_axis, row, color=colors.get(diagnosis, 'black'), alpha=0.15)

        # Plot Group Mean (thick line)
        plt.plot(x_axis, numeric_data.mean(axis=0), color=colors.get(diagnosis, 'black'), linewidth=2.5,
                 label=f"{diagnosis} Mean")

#  - The paper focuses on 1800-900 cm-1
plt.xlim(1800, 900)  # Inverted X-axis standard for FTIR
plt.ylim(0, 0.3)  # Set Y-axis to match the scale seen in Inspect output (approx 0.06)
plt.xlabel("Wavenumber ($cm^{-1}$)")
plt.ylabel("Absorbance (AB)")
plt.title("Mean Spectra: Alzheimer's vs Control")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(PLOT_FILE)