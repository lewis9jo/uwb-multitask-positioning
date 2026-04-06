# Multi-Task Learning for Joint UWB Positioning and NLOS Classification

Official implementation for:

> **Multi-Task Learning for Joint UWB Positioning and NLOS Classification**  
> Aaron Lim and Jae Hyung Cho  
> Department of Industrial Engineering, Dankook University

## Results

### Classroom (3-class: LOS, Static NLOS, Dynamic NLOS)

| Method | MAE (cm) | RMSE (cm) | Acc. (%) | F1 |
|--------|----------|-----------|----------|-----|
| **Proposed** | **5.19 +/- 0.70** | **20.14 +/- 0.77** | **96.64** | **0.960** |
| LSTM | 10.66 +/- 0.40 | 16.13 +/- 0.64 | 96.49 | 0.958 |
| Att-LSTM | 13.39 +/- 0.62 | 24.28 +/- 2.18 | 93.23 | 0.919 |
| DNN-EKF | 24.35 +/- 0.51 | 32.17 +/- 0.84 | - | - |
| CNN-MLP | 26.76 +/- 0.96 | 37.50 +/- 1.27 | 90.04 | 0.883 |
| FC-SVM | 35.44 | 46.31 | 84.62 | 0.821 |
| BO-FDT | 60.34 | 86.70 | 68.62 | 0.647 |
| EKF | 84.14 | 103.30 | - | - |
| WLS | 89.14 | 107.23 | - | - |

### Lab (2-class: Static NLOS, Dynamic NLOS)

| Method | MAE (cm) | RMSE (cm) | Acc. (%) | F1 |
|--------|----------|-----------|----------|-----|
| **Proposed** | **4.64 +/- 1.32** | **13.58 +/- 1.67** | **92.12** | **0.920** |
| LSTM | 8.06 +/- 0.22 | 11.94 +/- 0.52 | 91.95 | 0.918 |
| DNN-EKF | 11.01 +/- 0.70 | 17.06 +/- 1.01 | - | - |
| Att-LSTM | 11.47 +/- 0.48 | 19.40 +/- 1.23 | 91.02 | 0.909 |

All results: 60/20/20 point-wise temporal split, 5 seeds (42-46), val_mae checkpoint selection.

## Setup

### Requirements

```
Python >= 3.10
PyTorch >= 2.0
scikit-learn
pandas
numpy
scipy
openpyxl
```

### Data

Place UWB measurement files in `1_data/raw/`:
- Classroom: `los.xlsx`, `nlos_static.xlsx`, `nlos_dynamic.xlsx`
- Lab: `cad_static_nlos.xlsx`, `cad_dynamic_nlos.xlsx`

## Quick Start

### Reproduce Full Comparison (Classroom)

```powershell
cd uwb_multitask_release

# val_mae selection (recommended, stable)
python -m runner.run_paper_compare_602020 --selection-metric val_mae

# val_total selection
python -m runner.run_paper_compare_602020 --selection-metric val_total
```

### Reproduce Full Comparison (Lab)

```powershell
python -m runner.run_paper_compare_lab_602020 --selection-metric val_mae
python -m runner.run_paper_compare_lab_602020 --selection-metric val_total
```

### Load Pre-trained Checkpoint

```python
import torch
from models.proposed.multitask_attention import UWBHyperTunedModel

# Classroom (3-class)
model = UWBHyperTunedModel(num_classes=3, use_attention=False)
ckpt = torch.load("checkpoints/val_mae/classroom/seed_42/proposed_best_c3.pth",
                   map_location="cpu")
model.load_state_dict(ckpt, strict=True)
model.eval()
```

## Pre-trained Checkpoints

```
checkpoints/
  val_mae/                    # Best validation MAE (recommended)
    classroom/seed_{42-46}/proposed_best_c3.pth
    lab/seed_{42-46}/proposed_best_c2.pth
  val_total/                  # Best validation total loss
    classroom/seed_{42-46}/proposed_best_c3.pth
    lab/seed_{42-46}/proposed_best_c2.pth
```

### Checkpoint Selection Note

The proposed model uses a multi-task loss:
```
L_total = 3.0 * L_pos + 2.5 * L_cls + 0.7 * L_conf
```

Two checkpoint selection strategies are provided:
- **val_mae**: Selects the epoch with lowest validation positioning error. Produces stable results across seeds (std < 1 cm).
- **val_total**: Selects the epoch with lowest validation total loss. Follows the multi-task design philosophy but is sensitive to confidence loss dynamics in some seeds.

## Model Architecture

```
Input (20D) = Main Anchor (8D) + Sub Anchors (3 x 4D)
       |                    |
  Main Branch          Sub Branch
  8->160->80->40      12->160->80->40
       |                    |
       +--- Concat (80D) ---+
                |
         Shared Trunk
       80->640->320->160
          /     |      \
   Position   Class   Confidence
   160->2    160->3    160->1
```

- Parameters: 312K
- Training: AdamW, CosineAnnealingLR, early stopping (patience=45, min 60 epochs)

## Project Structure

```
uwb_multitask_release/
  data/             # Data loading, filtering, splitting
  models/           # All model implementations
    proposed/       # Proposed multi-task model
    dl/             # Deep learning baselines (LSTM, CNN-MLP, etc.)
    ml/             # Machine learning baselines (FC-SVM, BO-FDT)
    traditional/    # Traditional methods (EKF, WLS, PF, LMKF)
    hybrid/         # Hybrid methods (DNN-EKF)
  runner/           # Experiment execution scripts
  output/           # Evaluation and statistics
  checkpoints/      # Pre-trained model weights
  results/          # Experiment result CSVs
  1_data/raw/       # Raw UWB measurement data (not included)
```

## Citation

```bibtex
@article{lim2025uwb,
  title={Multi-Task Learning for Joint UWB Positioning and NLOS Classification},
  author={Lim, Aaron and Cho, Jae Hyung},
  journal={IEEE Access},
  year={2025}
}
```
