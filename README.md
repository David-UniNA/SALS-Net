# SALS-Net: Resolving Single-Cell T-Cell State Transitions and Pharmacological Remodeling via Optical Scattering

**SALS-Net** is an end-to-end, physics-informed deep learning framework designed to process raw, label-free single-shot Small-Angle Light Scattering (SALS) snapshots. By bypassing computationally heavy digital phase or image reconstruction and overcoming the information bottleneck of low-dimensional biophysical descriptors, SALS-Net extracts multi-scale spatial representations directly from far-field wave-diffraction patterns.

This platform delivers **rapid, single-cell predictions** to resolve quiescent (pre-stimulated), acutely activated, and repeatedly stimulated (chronically dysfunctional) CD8+ T-cell states, as well as intermediate pharmacologically modulated phenotypes across independent primary human donors.

---

## Key Features

* **Label-Free & Non-Destructive:** Interrogates flowing cells optically without exogenous biomarkers or destructive processing, keeping cells structurally pristine and viable for downstream molecular assays or therapeutic applications.
* **Lightweight, Diffraction-Adapted Architecture:** Uses parallel multi-scale convolutional branches (`1x1`, `3x3`, and `5x5`) with **223,267 trainable parameters**—avoiding aggressive early downsampling and preventing overfitting to acquisition-specific background noise.
* **Automated Optical Preprocessing Pipeline:** Integrates algebraic circle-fitting center alignment, anisotropic vertical microfluidic shadow subtraction, static camera-sensor defect inpainting, and sample-wise min–max normalization.
* **Post-Hoc Spatial Attribution:** Supports Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize radial diffraction zones contributing to classification decisions.

---

## Repository Structure

```bash
├── LICENSE                                  # Terms of use (MIT License)
├── README.md                                # Repository documentation
├── SALS_Net__PreProcessing.py               # Phase 1: Image centering, alignment, & artifact cleaning
├── SALS_Net__Training.py                    # Phase 2: Model compilation & cross-donor optimization
├── SALS_Net__Testing.py                     # Phase 3: High-throughput batch inference & validation
│
# Trained Model Weights (Leave-One-Donor-Out Validation Schema)
├── best_sals_model_weights_Train_1.keras    # Baseline training checkpoint (Set 1)
├── best_sals_model_weights_Train_2.keras    # Baseline training checkpoint (Set 2)
├── best_sals_model_weights_Train_3.keras    # Baseline training checkpoint (Set 3)
├── best_sals_model_weights_trained__1.keras # LODO weights (Trained on Donors 2 & 3; Tested on Donor 1)
├── best_sals_model_weights_trained__2.keras # LODO weights (Trained on Donors 1 & 3; Tested on Donor 2)
└── best_sals_model_weights_trained__3.keras # LODO weights (Trained on Donors 1 & 2; Tested on Donor 3)
```

---

## Getting Started

### 1. Prerequisites & Installation

SALS-Net is built in Python using Keras 3 with a PyTorch GPU backend (and TensorFlow dataset utilities). Install the required dependencies via `pip`:

```bash
pip install torch torchvision keras tensorflow numpy pandas scikit-learn opencv-python pillow matplotlib
```

### 2. Step 1: Preprocessing Raw SALS Snapshots

Run the unified preprocessing pipeline to align, crop, denoise, and normalize raw diffraction patterns into standardized `300x300` grayscale images (which are subsequently ingested at the `150x150` network input resolution):

```bash
python SALS_Net__PreProcessing.py
```

*This will launch a native file explorer window. Select your raw measurement folder, and the script will export the cleaned images directly to a sibling folder named `<Folder_Name>_SALS_Preprocessed`.*

### 3. Step 2: Training the Network

Train the multi-scale Inception model using GPU-accelerated in-VRAM augmentation (random flips and 360° rotations), `AdamW` optimization, and early stopping:

```bash
python SALS_Net__Training.py
```

*To ensure strict test-set independence during Leave-One-Donor-Out (LODO) validation, learning-rate scheduling, early stopping, and checkpoint selection are driven exclusively by an internal 80/20 stratified validation split within the training donors—keeping the held-out test donor completely unseen throughout training.*

### 4. Step 3: Batch Inference & Cross-Donor Validation

Deploy a trained `.keras` checkpoint to perform high-throughput batch inference and export single-cell classification probabilities (`Full_Predictions.csv` and `Activated_Only_Results.csv`):

```bash
python SALS_Net__Testing.py
```

---

## Dataset Schema & Model Weights

The pre-trained checkpoints included in this repository correspond to the **Leave-One-Donor-Out (LODO)** validation benchmarks across three primary human donors:

* **`best_sals_model_weights_trained__1.keras`**: Trained on Donors 2 and 3; evaluated independently on **Donor 1**.
* **`best_sals_model_weights_trained__2.keras`**: Trained on Donors 1 and 3; evaluated independently on **Donor 2** (also applied for the independent pharmacological evaluation of Donor 2).
* **`best_sals_model_weights_trained__3.keras`**: Trained on Donors 1 and 2; evaluated independently on **Donor 3**.

### Reconciled Single-Cell Snapshot Counts

All baseline snapshots archived on Zenodo are standardized to `150x150` grayscale `.png` images matching the SALS-Net input layer:

| Cohort | Pre-Stimulated (Day 0) | Acutely Stimulated (Day 8) | Chronically Stimulated (Day 8) | 3-Class Total | 2-Class Total (Acute vs. Chronic) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Donor 1** | 3,805 | 3,382 | 2,697 | **9,884** | **6,079** |
| **Donor 2** | 1,007 | 1,650 | 1,811 | **4,468** | **3,461** |
| **Donor 3** | 1,279 | 2,128 | 2,368 | **5,775** | **4,496** |
| **Pooled Total** | **6,091** | **7,160** | **6,876** | **20,127** | **14,036** |

*The complete single-cell scattering image datasets supporting these benchmarks are permanently archived on Zenodo at [https://doi.org/10.5281/zenodo.21456365](https://doi.org/10.5281/zenodo.21456365).*

---

## License

This project is licensed under the MIT License. See `LICENSE` for details.

---

## Citation

If you use SALS-Net, our preprocessing pipeline, or our scattering datasets in your research, please cite our manuscript:

...
