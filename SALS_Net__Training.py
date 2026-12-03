"""
SALS-Net: Multi-Scale Inception Network for Single-Cell T-Cell Functional Phenotyping
======================================================================================
Author: David et al.
Year: 2026
Description: End-to-end training and validation pipeline for SALS-Net.
             Aligned with the final revised manuscript:
             - Strict held-out donor isolation: EarlyStopping, ReduceLROnPlateau, and
               ModelCheckpoint monitor an internal stratified 80/20 validation split
               derived exclusively from the training donor(s), keeping the held-out
               test donor 100% unseen until final evaluation.
             - Supports both 3-class (Pre, Acute, Chronic) and 2-class (Acute, Chronic)
               classification tasks, as well as LODO and Intra-Donor evaluation modes.
             - Outputs verified per-class snapshot ledgers, Macro F1, Balanced Accuracy,
               and raw-count + row-normalized confusion matrices.
"""

import os
# Force Keras backend to PyTorch BEFORE importing keras
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score, accuracy_score
import keras
from keras import layers, models, callbacks

# ==============================================================================
# 1. GLOBAL CONFIGURATION & REPRODUCIBILITY SETTINGS
# ==============================================================================
EVALUATION_MODE = "LODO"    # Options: "LODO" (Leave-One-Donor-Out) or "INTRA_DONOR" (80/20 split)
RESET_CACHE = True          # Set to True to force rebuilding compressed .npy matrices
SEED = 123                  # Fixed deterministic seed (123 used in final manuscript)

# Set deterministic seeds across Python, NumPy, PyTorch, and Keras
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
keras.utils.set_random_seed(SEED)

# Repository-relative directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "Data_Cache")

# For LODO mode:
#   TRAIN_DIR contains pooled subfolders (e.g., Pre/, Acute/, Chronic/ or Acute/, Chronic/)
#   from the two training donors. An internal 80/20 stratified split is carved out
#   for EarlyStopping & checkpoint selection; TEST_DIR is the strictly unseen 3rd donor.
# For INTRA_DONOR mode:
#   TRAIN_DIR contains a single donor's subfolders (e.g., Donor 2, N=4,468), which is
#   partitioned into 80% training (n=3,574) and 20% strictly held-out test (n=894).
TRAIN_DIR = os.path.join(BASE_DIR, "Data", "Train_Donors")
TEST_DIR  = os.path.join(BASE_DIR, "Data", "HeldOut_Test_Donor")
os.makedirs(CACHE_DIR, exist_ok=True)

X_TRAIN_SAVE = os.path.join(CACHE_DIR, "x_train_pool_cache.npy")
Y_TRAIN_SAVE = os.path.join(CACHE_DIR, "y_train_pool_cache.npy")
X_TEST_SAVE  = os.path.join(CACHE_DIR, "x_heldout_test_cache.npy")
Y_TEST_SAVE  = os.path.join(CACHE_DIR, "y_heldout_test_cache.npy")
CLASSES_SAVE = os.path.join(CACHE_DIR, "class_names.npy")

if RESET_CACHE:
    print("\n" + "!" * 64)
    print("RESET_CACHE=True: Purging stale cached numpy arrays...")
    print("!" * 64)
    for file_path in [X_TRAIN_SAVE, Y_TRAIN_SAVE, X_TEST_SAVE, Y_TEST_SAVE, CLASSES_SAVE]:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"  [✔] Purged: {os.path.basename(file_path)}")
    print("=" * 64 + "\n")

# ==============================================================================
# 2. HARDWARE VERIFICATION & MODEL HYPERPARAMETERS
# ==============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print("=" * 64)
print(f"Hardware Compute Verification: PIPELINE RUNNING ON -> [{device.upper()}]")
if device == "cuda":
    print(f"Active Graphics Processing Unit: {torch.cuda.get_device_name(0)}")
print(f"Evaluation Mode: {EVALUATION_MODE} | Deterministic Seed: {SEED}")
print("=" * 64 + "\n")

IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 50
INTERNAL_VAL_FRACTION = 0.20  # 80/20 stratified split

# ==============================================================================
# 3. IN-MEMORY MATRIX CACHE LOADER & SAMPLE-WISE NORMALIZATION
# ==============================================================================
def build_or_load_matrix_cache(directory, x_path, y_path):
    """
    Loads raw grayscale scattering snapshots from class subdirectories into
    consolidated uint8 numpy arrays for fast in-memory training.
    """
    if os.path.exists(x_path) and os.path.exists(y_path) and os.path.exists(CLASSES_SAVE):
        print(f"--> Loaded cached matrices for: {os.path.basename(directory)}")
        return np.load(x_path), np.load(y_path), list(np.load(CLASSES_SAVE))

    if not os.path.exists(directory):
        raise FileNotFoundError(
            f"Source directory not found: {directory}.\n"
            "Please organize donor snapshots into class subfolders (e.g., Pre/, Acute/, Chronic/)."
        )

    print(f"--> Indexing and caching snapshots from: {directory}...")
    ds = keras.utils.image_dataset_from_directory(
        directory,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=128,
        color_mode="grayscale",
        shuffle=False
    )
    class_names = list(ds.class_names)

    imgs, lbls = [], []
    for im, lb in ds:
        imgs.append(im.numpy().astype(np.uint8))
        lbls.append(lb.numpy())

    x_mat = np.concatenate(imgs, axis=0)
    y_mat = np.concatenate(lbls, axis=0)
    np.save(x_path, x_mat)
    np.save(y_path, y_mat)
    np.save(CLASSES_SAVE, np.array(class_names))
    return x_mat, y_mat, class_names


def sample_wise_minmax_scale(x_uint8):
    """Executes sample-wise [0.0, 1.0] intensity scaling across each snapshot."""
    x_float = x_uint8.astype(np.float32)
    for i in range(x_float.shape[0]):
        img_min = x_float[i].min()
        img_max = x_float[i].max()
        x_float[i] = (x_float[i] - img_min) / (img_max - img_min + 1e-7)
    return x_float


# Load datasets according to the selected evaluation protocol
if EVALUATION_MODE == "LODO":
    x_pool_raw, y_pool_raw, CLASS_NAMES = build_or_load_matrix_cache(
        TRAIN_DIR, X_TRAIN_SAVE, Y_TRAIN_SAVE
    )
    x_test_raw, y_test_raw, test_classes = build_or_load_matrix_cache(
        TEST_DIR, X_TEST_SAVE, Y_TEST_SAVE
    )
    if test_classes != CLASS_NAMES:
        raise ValueError(f"Class folder mismatch: Train {CLASS_NAMES} vs Test {test_classes}")

    # Carve out an internal 80/20 validation set from the training donors ONLY
    # so the held-out test donor remains 100% unseen during model selection.
    x_tr_raw, x_va_raw, y_tr_raw, y_va_raw = train_test_split(
        x_pool_raw,
        y_pool_raw,
        test_size=INTERNAL_VAL_FRACTION,
        random_state=SEED,
        stratify=y_pool_raw
    )
elif EVALUATION_MODE == "INTRA_DONOR":
    x_pool_raw, y_pool_raw, CLASS_NAMES = build_or_load_matrix_cache(
        TRAIN_DIR, X_TRAIN_SAVE, Y_TRAIN_SAVE
    )
    # Single deterministic 80/20 stratified train/test split (as in Figure 3D, Donor 2)
    x_tr_raw, x_test_raw, y_tr_raw, y_test_raw = train_test_split(
        x_pool_raw,
        y_pool_raw,
        test_size=INTERNAL_VAL_FRACTION,
        random_state=SEED,
        stratify=y_pool_raw
    )
    # Monitor training loss/accuracy on the held-out test split only for logging;
    # checkpointing in intra-donor mode saves best training convergence without leakage.
    x_va_raw, y_va_raw = x_test_raw, y_test_raw
else:
    raise ValueError("EVALUATION_MODE must be either 'LODO' or 'INTRA_DONOR'.")

NUM_CLASSES = len(CLASS_NAMES)
TASK_LABEL = f"{NUM_CLASSES}-Class ({', '.join(CLASS_NAMES)})"

# Print explicit snapshot count ledger for manuscript/Zenodo verification
print("=" * 64)
print(f"VERIFIED SNAPSHOT LEDGER | TASK: {TASK_LABEL}")
print("=" * 64)
for idx, cname in enumerate(CLASS_NAMES):
    n_tr = int(np.sum(y_tr_raw == idx))
    n_va = int(np.sum(y_va_raw == idx))
    n_te = int(np.sum(y_test_raw == idx))
    print(f"  Class [{idx}] {cname:15s} -> Train: {n_tr:5d} | Internal Val: {n_va:5d} | Held-Out Test: {n_te:5d}")
print("-" * 64)
print(f"  TOTAL SNAPSHOTS          -> Train: {len(y_tr_raw):5d} | Internal Val: {len(y_va_raw):5d} | Held-Out Test: {len(y_test_raw):5d}")
print("=" * 64 + "\n")

# Scale and transfer tensors to target compute device
x_train = torch.tensor(sample_wise_minmax_scale(x_tr_raw), dtype=torch.float32, device=device)
x_val   = torch.tensor(sample_wise_minmax_scale(x_va_raw), dtype=torch.float32, device=device)
x_test  = torch.tensor(sample_wise_minmax_scale(x_test_raw), dtype=torch.float32, device=device)

y_train = torch.tensor(y_tr_raw, dtype=torch.long, device=device)
y_val   = torch.tensor(y_va_raw, dtype=torch.long, device=device)
y_test  = torch.tensor(y_test_raw, dtype=torch.long, device=device)

print(f"Tensors Ready on [{device.upper()}]: Train={tuple(x_train.shape)} | Val={tuple(x_val.shape)} | Test={tuple(x_test.shape)}")
print(f"Normalization Range Check: [{x_train.min().item():.2f}, {x_train.max().item():.2f}]\n")

# ==============================================================================
# 4. IN-MEMORY DATASET & ON-THE-FLY GEOMETRIC AUGMENTATION
# ==============================================================================
class HighSpeedGpuDataset:
    """
    PyTorch Dataset wrapper performing real-time geometric augmentations
    (random horizontal/vertical flips and full 360-degree rotations) on training batches.
    """
    def __init__(self, x, y, augment=False):
        self.x = x
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img = self.x[idx]
        if self.augment:
            img = img.permute(2, 0, 1)  # (C, H, W)
            if random.random() > 0.5:
                img = TF.hflip(img)
            if random.random() > 0.5:
                img = TF.vflip(img)
            angle = random.uniform(-180, 180)
            img = TF.rotate(img, angle, fill=[0])
            img = img.permute(1, 2, 0)  # (H, W, C)
        return img, self.y[idx]


g = torch.Generator()
g.manual_seed(SEED)

train_loader = DataLoader(
    HighSpeedGpuDataset(x_train, y_train, augment=True),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=g
)
val_loader = DataLoader(
    HighSpeedGpuDataset(x_val, y_val, augment=False),
    batch_size=BATCH_SIZE,
    shuffle=False
)
test_loader = DataLoader(
    HighSpeedGpuDataset(x_test, y_test, augment=False),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ==============================================================================
# 5. MULTI-SCALE INCEPTION NETWORK ARCHITECTURE (SALS-Net: ~223k parameters)
# ==============================================================================
def inception_module(x, filters, reg):
    """
    Parallel multi-scale convolutional block (1x1, 3x3, and 5x5 kernels) with
    BatchNormalization and SpatialDropout2D to extract concentric diffraction fringes
    and radial intensity variations without aggressive downsampling.
    """
    path_1x1 = layers.Conv2D(filters, (1, 1), padding="same", activation="relu", kernel_regularizer=reg)(x)

    path_3x3 = layers.Conv2D(filters, (1, 1), padding="same", activation="relu", kernel_regularizer=reg)(x)
    path_3x3 = layers.Conv2D(filters, (3, 3), padding="same", activation="relu", kernel_regularizer=reg)(path_3x3)

    path_5x5 = layers.Conv2D(filters, (1, 1), padding="same", activation="relu", kernel_regularizer=reg)(x)
    path_5x5 = layers.Conv2D(filters, (5, 5), padding="same", activation="relu", kernel_regularizer=reg)(path_5x5)

    out = layers.Concatenate()([path_1x1, path_3x3, path_5x5])
    out = layers.BatchNormalization()(out)
    out = layers.SpatialDropout2D(0.15)(out)
    return out


def build_multiscale_network(num_classes):
    """Builds the lightweight SALS-Net architecture (~223,267 trainable parameters)."""
    l2_reg = keras.regularizers.l2(1e-3)
    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1))

    # Stem Block
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=l2_reg)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Multi-Scale Inception Blocks
    x = inception_module(x, 32, l2_reg)
    x = layers.MaxPooling2D((2, 2))(x)

    x = inception_module(x, 64, l2_reg)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.GlobalAveragePooling2D()(x)

    # Classification Head
    x = layers.Dense(128, kernel_regularizer=l2_reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.6)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="Classification_Layer")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="SALS_Inception_Network")


model = build_multiscale_network(num_classes=NUM_CLASSES)
print(f"SALS-Net Compiled | Task: {TASK_LABEL} | Total Parameters: {model.count_params():,}\n")

# ==============================================================================
# 6. TRAINING & STRICT INTERNAL CHECKPOINT SELECTION
# ==============================================================================
model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=6e-4, weight_decay=1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

checkpoint_name = f"best_sals_model_{NUM_CLASSES}class_{EVALUATION_MODE.lower()}.keras"

if EVALUATION_MODE == "LODO":
    callbacks_list = [
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(
            filepath=checkpoint_name,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        )
    ]
    print("Launching SALS-Net LODO Training (monitoring internal validation split)...")
    history = model.fit(
        train_loader,
        validation_data=val_loader,
        epochs=EPOCHS,
        callbacks=callbacks_list,
        verbose=1
    )
else:
    callbacks_list = [
        callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        callbacks.EarlyStopping(monitor="loss", patience=12, restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(
            filepath=checkpoint_name,
            monitor="loss",
            save_best_only=True,
            mode="min",
            verbose=1
        )
    ]
    print("Launching SALS-Net Intra-Donor Training (80% train; 20% strictly held-out test)...")
    history = model.fit(
        train_loader,
        epochs=EPOCHS,
        callbacks=callbacks_list,
        verbose=1
    )

# ==============================================================================
# 7. STRICTLY HELD-OUT TEST SET EVALUATION & METRICS LEDGER
# ==============================================================================
print("\nEvaluating finalized model checkpoint on strictly held-out test snapshots...")
test_probs = model.predict(test_loader, verbose=0)
test_preds = np.argmax(test_probs, axis=1)

overall_acc = accuracy_score(y_test_raw, test_preds)
macro_f1 = f1_score(y_test_raw, test_preds, average="macro")
bal_acc = balanced_accuracy_score(y_test_raw, test_preds)
cm_counts = confusion_matrix(y_test_raw, test_preds, labels=list(range(NUM_CLASSES)))
cm_norm = cm_counts.astype(np.float64) / cm_counts.sum(axis=1, keepdims=True) * 100.0

print("\n" + "=" * 64)
print(f"   HELD-OUT EVALUATION SUMMARY ({EVALUATION_MODE} | {TASK_LABEL})")
print("=" * 64)
print(f"Saved Checkpoint:          {checkpoint_name}")
print(f"Total Held-Out Snapshots:  {len(y_test_raw)}")
print(f"Overall Test Accuracy:     {overall_acc * 100:.2f}% ({int(np.sum(test_preds == y_test_raw))}/{len(y_test_raw)})")
print(f"Macro F1-Score:            {macro_f1:.4f}")
print(f"Balanced Accuracy:         {bal_acc * 100:.2f}%")
print("-" * 64)
print("Per-Class Held-Out Accuracy:")
for idx, cname in enumerate(CLASS_NAMES):
    cls_total = int(cm_counts[idx].sum())
    cls_correct = int(cm_counts[idx, idx])
    print(f"  {cname:15s}: {cm_norm[idx, idx]:6.2f}% ({cls_correct}/{cls_total})")
print("-" * 64)
print("Confusion Matrix (Raw Counts [Row-Normalized %]):")
header = "True \\ Pred".ljust(16) + "".join([c.rjust(18) for c in CLASS_NAMES])
print(header)
for idx, cname in enumerate(CLASS_NAMES):
    row_str = cname.ljust(16)
    for jdx in range(NUM_CLASSES):
        cell = f"{cm_counts[idx, jdx]} ({cm_norm[idx, jdx]:.1f}%)"
        row_str += cell.rjust(18)
    print(row_str)
print("=" * 64 + "\n")

# Export per-cell predictions to CSV for auditability
pred_df = pd.DataFrame({
    "True_Label_Idx": y_test_raw,
    "True_Class": [CLASS_NAMES[i] for i in y_test_raw],
    "Pred_Label_Idx": test_preds,
    "Pred_Class": [CLASS_NAMES[i] for i in test_preds],
    "Correct": (y_test_raw == test_preds)
})
for idx, cname in enumerate(CLASS_NAMES):
    pred_df[f"Prob_{cname}"] = np.round(test_probs[:, idx], 5)

pred_csv = f"heldout_predictions_{NUM_CLASSES}class_{EVALUATION_MODE.lower()}.csv"
pred_df.to_csv(pred_csv, index=False)
print(f"Held-out prediction ledger saved to: {pred_csv}")

# ==============================================================================
# 8. PUBLICATION-READY TRAINING & CONFUSION MATRIX FIGURES
# ==============================================================================
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["font.size"] = 11

acc = history.history["accuracy"]
loss = history.history["loss"]
epochs_range = range(1, len(acc) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)

# Panel (a): Training & Internal Validation Curves
ax1.plot(epochs_range, acc, label="Training Accuracy", color="#1f77b4", linewidth=2)
if "val_accuracy" in history.history:
    val_acc = history.history["val_accuracy"]
    best_ep = int(np.argmin(history.history["val_loss"])) + 1
    ax1.plot(epochs_range, val_acc, label="Internal Val Accuracy", color="#ff7f0e", linestyle="--", linewidth=2)
    ax1.axvline(x=best_ep, color="#d62728", linestyle=":", label=f"Selected Checkpoint (Ep. {best_ep})")
ax1.set_title(f"(a) SALS-Net Convergence ({NUM_CLASSES}-Class {EVALUATION_MODE})")
ax1.set_xlabel("Training Epochs")
ax1.set_ylabel("Accuracy")
ax1.set_ylim(0.0, 1.02)
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none")

# Panel (b): Held-Out Confusion Matrix (Raw Counts + Row %)
im = ax2.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
ax2.set_title(f"(b) Held-Out Test Confusion Matrix (N = {len(y_test_raw)})")
tick_marks = np.arange(NUM_CLASSES)
ax2.set_xticks(tick_marks)
ax2.set_yticks(tick_marks)
ax2.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
ax2.set_yticklabels(CLASS_NAMES)
ax2.set_ylabel("True Biological State")
ax2.set_xlabel("Predicted Biological State")

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        text_color = "white" if cm_norm[i, j] > 50 else "black"
        ax2.text(
            j, i, f"{cm_counts[i, j]}\n({cm_norm[i, j]:.1f}%)",
            ha="center", va="center", color=text_color, fontsize=10, fontweight="bold"
        )

plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Row-Normalized (%)")
plt.tight_layout()

output_png = f"sals_inception_metrics_{NUM_CLASSES}class_{EVALUATION_MODE.lower()}.png"
plt.savefig(output_png, bbox_inches="tight", dpi=300)
print(f"Summary figure exported to: {output_png}")
plt.show()
