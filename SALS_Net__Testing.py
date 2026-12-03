"""
SALS-Net: High-Throughput Inference & Phenotypic Vector Extraction Pipeline
===========================================================================
Author: David et al.
Year: 2026
Description: Handles fast GPU/CPU batch inference on label-free single-cell
             scattering datasets. Loads a frozen SALS-Net model checkpoint,
             streams grayscale snapshots through sample-wise min-max normalization,
             and exports single-cell classification probability matrices (.csv).
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import keras

# ==============================================================================
# 1. COMPUTE HARDWARE INITIALIZATION
# ==============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print(f"Active Hardware Accelerator Detected: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU hardware detected. Running batch inference on host CPU.")

# ==============================================================================
# 2. RUNTIME PARAMETERS & DIRECTORY RESOLUTION
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()

# Repository-relative default paths for clean cloning across environments
MODEL_PATH = os.path.join(BASE_DIR, "best_sals_model_weights__trained__2.keras")
INPUT_FOLDER = os.path.join(BASE_DIR, "Data", "Test_Dataset")

DIM = 150
BATCH_SIZE = 64

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"SALS-Net weight file missing at: {MODEL_PATH}.\n"
        "Please ensure the frozen checkpoint is generated or downloaded before running inference."
    )

if not os.path.exists(INPUT_FOLDER):
    raise FileNotFoundError(
        f"Source evaluation directory missing at: {INPUT_FOLDER}.\n"
        "Please organize experimental snapshots into subdirectories corresponding to treatment/condition labels."
    )

# ==============================================================================
# 3. LOAD FROZEN MODEL & STREAM SNAPSHOTS WITH SAMPLE-WISE MIN-MAX SCALING
# ==============================================================================
print(f"Loading frozen Keras model checkpoint from: {MODEL_PATH}...")
model = keras.models.load_model(MODEL_PATH)
num_outputs = model.output_shape[-1]

if num_outputs == 2:
    CLASS_NAMES = ["acute stim.", "chronic stim."]
elif num_outputs == 3:
    CLASS_NAMES = ["pre-stim.", "acute stim.", "chronic stim."]
else:
    CLASS_NAMES = [f"Class_{i}" for i in range(num_outputs)]

print(f"Detected {num_outputs}-class checkpoint -> Classes: {CLASS_NAMES}")
print("Indexing single-cell scattering snapshots...")

dataset = keras.utils.image_dataset_from_directory(
    INPUT_FOLDER,
    label_mode=None,       # No ground-truth categorical labels required for experimental screens
    image_size=(DIM, DIM),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    shuffle=False          # CRITICAL: Keep files sequentially aligned with file_paths
)

file_paths = dataset.file_paths
treatment_labels = [os.path.basename(os.path.dirname(p)) for p in file_paths]
filenames = [os.path.basename(p) for p in file_paths]

imgs_list = []
for batch in dataset:
    arr = batch.numpy().astype(np.float32)
    # Sample-wise [0.0, 1.0] min-max normalization
    b_min = arr.min(axis=(1, 2, 3), keepdims=True)
    b_max = arr.max(axis=(1, 2, 3), keepdims=True)
    arr_norm = (arr - b_min) / (b_max - b_min + 1e-7)
    imgs_list.append(arr_norm)

x_eval = np.concatenate(imgs_list, axis=0)
eval_tensor = torch.tensor(x_eval, dtype=torch.float32, device=device)
eval_loader = DataLoader(eval_tensor, batch_size=BATCH_SIZE, shuffle=False)

# ==============================================================================
# 4. PARALLELIZED BATCH INFERENCE
# ==============================================================================
print(f"\nProcessing forward evaluation arrays for {len(file_paths)} single-cell snapshots...")
all_preds = model.predict(eval_loader, verbose=1)

# ==============================================================================
# 5. DATA AGGREGATION & VECTOR TRANSFORMATION
# ==============================================================================
class_indices = np.argmax(all_preds, axis=1)

if num_outputs == 2:
    acute_probs = all_preds[:, 0]
    chronic_probs = all_preds[:, 1]
    results_data = {
        "Treatment": treatment_labels,
        "Filename": filenames,
        "Predicted_Class": [CLASS_NAMES[i] for i in class_indices],
        "Acute_Prob": np.round(acute_probs, 4),
        "Chronic_Prob": np.round(chronic_probs, 4),
        "Verdict": ["More Acute" if a > c else "More Chronic" for a, c in zip(acute_probs, chronic_probs)]
    }
else:
    results_data = {
        "Treatment": treatment_labels,
        "Filename": filenames,
        "Predicted_Class": [CLASS_NAMES[i] for i in class_indices],
    }
    for idx, cname in enumerate(CLASS_NAMES):
        results_data[f"Prob_{cname}"] = np.round(all_preds[:, idx], 4)

df_full = pd.DataFrame(results_data)
df_activated = df_full.copy()

# ==============================================================================
# 6. CSV DATA ARCHIVING & EXPORT SUMMARIES
# ==============================================================================
out_full = os.path.join(BASE_DIR, "Full_Predictions.csv")
out_activated = os.path.join(BASE_DIR, "Activated_Only_Results.csv")

df_full.to_csv(out_full, index=False)
df_activated.to_csv(out_activated, index=False)

print("\n" + "=" * 60)
print("             SALS-NET PIPELINE INFERENCE SUMMARY             ")
print("=" * 60)

if num_outputs == 2:
    summary = df_activated.groupby(["Treatment", "Verdict"]).size().unstack(fill_value=0)
    print(summary)
    print("\n--- PHENOTYPIC SHIFT EFFICIENCY (Acute-like % per condition) ---")
    efficiency = (
        df_activated.groupby(["Treatment", "Verdict"])
        .size()
        .groupby(level=0)
        .apply(lambda x: 100 * x / float(x.sum()))
        .unstack(fill_value=0)
    )
    print(efficiency.round(2).astype(str) + " %")
else:
    summary = df_full.groupby(["Treatment", "Predicted_Class"]).size().unstack(fill_value=0)
    print(summary)

print("=" * 60)
print("\nInference operation concluded successfully.")
print(f"    Raw tracking tables saved to:\n    -> {out_full}\n    -> {out_activated}")
