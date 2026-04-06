# Proposed_V2_NoAttention Checkpoints

Pre-trained checkpoints for the proposed multi-task UWB positioning model
(Proposed_V2_NoAttention) from:

> **Multi-Task Learning for Joint UWB Positioning and NLOS Classification**

## Structure

```
checkpoints_release/
  val_mae/                   # Checkpoint selection: best validation MAE
    classroom/               # 3-class (LOS, Static NLOS, Dynamic NLOS)
      seed_42..46/proposed_best_c3.pth
      summary.csv
    lab/                     # 2-class (Static NLOS, Dynamic NLOS)
      seed_42..46/proposed_best_c2.pth
      summary.csv
  val_total/                 # Checkpoint selection: best validation total loss
    classroom/
      seed_42..46/proposed_best_c3.pth
      summary.csv
    lab/
      seed_42..46/proposed_best_c2.pth
      summary.csv
```

## Results Summary

### Classroom (60/20/20 split, 5-seed mean +/- std)

| Selection   | MAE (cm)      | Accuracy (%)  |
|-------------|---------------|---------------|
| val_mae     | 5.19 +/- 0.70 | 96.64 +/- 0.20 |
| val_total   | 6.46 +/- 1.95 | 96.76 +/- 0.19 |
| Paper       | 5.91 +/- 0.71 | 96.46 +/- 0.32 |

### Lab (60/20/20 split, 5-seed mean +/- std)

| Selection   | MAE (cm)      | Accuracy (%)  |
|-------------|---------------|---------------|
| val_mae     | 4.64 +/- 1.32 | 92.12 +/- 0.06 |
| val_total   | 6.82 +/- 0.86 | 92.01 +/- 0.10 |
| Paper       | 6.64 +/- 1.27 | 92.15 +/- 0.29 |

## Checkpoint Selection

- **val_mae**: Select the epoch with lowest validation MAE. More stable across seeds.
- **val_total**: Select the epoch with lowest validation total loss
  (3.0*pos + 2.5*cls + 0.7*conf). Follows multi-task loss design but
  sensitive to confidence loss dynamics.

The paper checkpoint selection criterion was not explicitly stated.
Both versions are provided for reproducibility.

## Model Configuration

- Architecture: Dual-branch (8D main + 12D sub), no attention, shared trunk 160D
- Loss: L_total = 3.0*L_pos + 2.5*L_cls + 0.7*L_conf
- Optimizer: AdamW (lr=8e-4, wd=2e-4)
- Scheduler: CosineAnnealingLR (eta_min=1e-6)
- Batch size: 96, Max epochs: 200, Patience: 45, Min epochs: 60
- Parameters: 312K (classroom 3-class), 312K (lab 2-class)
- Seeds: 42, 43, 44, 45, 46

## Loading Example

```python
import torch
from new_bench_03.models.proposed.multitask_attention import UWBHyperTunedModel

# Classroom (3-class)
model = UWBHyperTunedModel(num_classes=3, use_attention=False)
ckpt = torch.load("checkpoints_release/val_mae/classroom/seed_42/proposed_best_c3.pth",
                   map_location="cpu")
model.load_state_dict(ckpt, strict=True)
model.eval()

# Lab (2-class)
model_lab = UWBHyperTunedModel(num_classes=2, use_attention=False)
ckpt_lab = torch.load("checkpoints_release/val_mae/lab/seed_42/proposed_best_c2.pth",
                       map_location="cpu")
model_lab.load_state_dict(ckpt_lab, strict=True)
model_lab.eval()
```

## Data Split

- Point-wise temporal split (deterministic, no random seed dependency)
- Train 60% / Val 20% / Test 20%
- Classroom test: 7,211 samples, Lab test: 6,365 samples
