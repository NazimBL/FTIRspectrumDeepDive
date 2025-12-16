# FTIR Data Analysis Project

This project focuses on the analysis of FTIR (Fourier Transform Infrared) spectroscopy data to differentiate between Alzheimer patients and Control subjects. It includes pipelines for data preprocessing, visualization, and machine learning modeling.
The data I used here is available at the publicly accessible data repository Figshare (https://figshare.com/articles/dataset/ATR-FTIR_data_of_buccal_cells_-_OPUS/22048109).

## Project Structure

The codebase is organized into the following directories within `src/`:

- **`src/`**: Root source directory.
    - **`preprocess.py`**: Main script for cleaning and processing raw FTIR data.
    - **`visualization/`**: Scripts for generating plots and visual analysis.
    - **`models/`**: Machine learning models for classification.

---

##  Workflow

1.  **Preprocessing**: Raw data (Bruker OPUS binary files) is read, filtered, and processed.
    - Run `src/preprocess.py` to generate `data/processed/preprocessed_spectra_data.csv`.
2.  **Visualization**:
    - Use `visualize_raw.py` or `visualize_patients.py` to inspect the raw data.
    - Use `visualize_preprocessed.py` to verify the cleaned data.
3.  **Modeling**:
    - Run different model scripts in `src/models/` to train classifiers and evaluate performance (Accuracy, Sensitivity, Specificity).

---

##  Script Descriptions

### 1. Preprocessing
*   **`src/preprocess.py`**:
    *   **Function**: Reads raw OPUS files, performs L2 normalization (vector normalization), baseline correction (Asymmetric Least Squares), and truncates the spectra to the 900-1800 cm⁻¹ range (fingerprint region).
    *   **Output**: Saves the processed matrix to `data/processed/preprocessed_spectra_data.csv`.

### 2. Visualization (`src/visualization/`)
*   **`visualize_raw.py`**:
    *   **Function**: Loads raw data, aligns spectra via interpolation, calculates the mean spectrum for AD vs Control groups, and generates a comparative plot.
    *   **Output**: `output/plots/mean_spectra_raw.png`, `output/plots/boxplot_diagnosis.png`.

*   **`visualize_preprocessed.py`**:
    *   **Function**: Similar to `visualize_raw` but works on the already processed CSV file. It's faster and confirms the effect of preprocessing.
    *   **Output**: `output/plots/mean_spectra_preprocessed.png`, `output/plots/boxplot_diagnosis_preprocessed.png`.

*   **`visualize_patients.py`**:
    *   **Function**: Generates individual spectral plots for *each* patient, showing all their scans. Useful for outlier detection.
    *   **Output**: Saves individual patient plots in `output/plots/patients/`.

*   **`interpretation.py`**:
    *   **Function**: A specialized script to visualize specific spectral regions or ratios found to be significant by the models (e.g., zooming into 1150-1200 cm⁻¹).

### 3. Models (`src/models/`)
*   **`svm_ratio.py`**:
    *   **Method**: **SVM with Ratio Features**. It generates all possible pairs of wavenumbers, computes their ratio, and selects the best ratio using `SelectKBest`.
    *   **Validation**: Leave-One-Out Cross-Validation (LOOCV).
    *   **Output**: Prints accuracy metrics and plots the distribution of the winning ratio.

*   **`svm_no_ratio.py`**:
    *   **Method**: **SVM with Raw Wavenumbers**. It feeds individual wavenumber intensities directly into the SVM.
    *   **Validation**: LOOCV.
    *   **Output**: Prints metrics and plots the distribution of the most selected individual wavenumber.

*   **`spa_qda_legacy.py`**:
    *   **Method**: **SPA-QDA**. A reproduction of a legacy approach using the **Successive Projections Algorithm (SPA)** for feature selection followed by **Quadratic Discriminant Analysis (QDA)**.
    *   **Validation**: Refactored to use LOOCV for robustness on small datasets.
    *   **Output**: Prints metrics and generates boxplots for the most consistently selected features (`output/plots/spa_discriminating_peaks.png`).
