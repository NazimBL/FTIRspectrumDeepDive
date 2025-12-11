import os
import numpy as np
from brukeropusreader import read_file

# --- CONFIGURATION ---
data_folder = "."  # Change if your files are in a subfolder

# 1. Find the first available MP file
target_file = None
for f in os.listdir(data_folder):
    if f.startswith("MP") and "." in f and "xlsx" not in f and "csv" not in f:
        target_file = f
        break

if not target_file:
    print("No MP files found in the current folder.")
    exit()

print(f"--- INSPECTING FILE: {target_file} ---")

# 2. Read the file
try:
    opus_data = read_file(os.path.join(data_folder, target_file))
except Exception as e:
    print(f"Error reading file: {e}")
    exit()

# 3. Print all available Data Blocks
print(f"\n{'BLOCK NAME':<10} | {'TYPE':<20} | {'SIZE/INFO'}")
print("-" * 50)

# The library returns a dictionary-like object. We iterate over its keys.
# Note: brukeropusreader might store the raw dictionary in opus_data itself or expose keys directly.
# We will inspect the keys directly exposed by the library wrapper.

# Get all attributes that are not private (do not start with _)
all_keys = [k for k in dir(opus_data) if not k.startswith("_") and not callable(getattr(opus_data, k))]

# Also check for dictionary keys if it behaves like a dict
if hasattr(opus_data, "keys"):
    all_keys = list(opus_data.keys())

for key in all_keys:
    try:
        val = opus_data[key]

        # Determine the "Type" of data in this block
        if isinstance(val, np.ndarray):
            info = f"Array shape: {val.shape}"
            # Check if it's all zeros
            if np.sum(np.abs(val)) == 0:
                info += " [ALL ZEROS]"
            else:
                info += f" [Max: {np.max(val):.4f}]"
        elif isinstance(val, (int, float, str)):
            info = str(val)[:30] + "..." if len(str(val)) > 30 else str(val)
        else:
            info = str(type(val))

        print(f"{key:<10} | {type(val).__name__:<20} | {info}")

    except Exception:
        # Some keys might be methods or inaccessible
        pass

print("-" * 50)
print("\nINTERPRETATION GUIDE:")
print("AB   = Absorbance (The final processed spectrum)")
print("ScSm = Sample Single Beam (Raw light intensity through sample)")
print("ScRf = Reference Single Beam (Raw light intensity through background)")
print("IgSm = Interferogram (Rawest data, before Fourier Transform)")