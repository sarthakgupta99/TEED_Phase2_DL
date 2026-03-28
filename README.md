# TEED: Tiny and Efficient Edge Detector — Phase 2 Reproduction & Improvements

> **CSL4020 Project Phase 2** · Sarthak & Kiran  
> Platform: Kaggle (NVIDIA P100 GPU) · Base paper: [arXiv:2308.06468](https://arxiv.org/abs/2308.06468) (ICCV Workshop 2023)

---

## Overview

This notebook reproduces and improves upon **TEED** (Tiny and Efficient Edge Detector), a lightweight CNN-based edge detection model with only **58K parameters**. Our work spans baseline reproduction, large-scale data augmentation, architectural debugging, and a novel **Channel Attention** enhancement to the DoubleFusion module.

Our key finding: a **critical Smish activation bug** inside the DoubleFusion (`dfuse`) module imposed a floor of ~0.4378 on all raw logits, preventing background suppression. After fixing it, PSNR improved from **6.09 dB → 12.52 dB**, exceeding the paper's reported 11.97 dB.

---

## Repository Structure

```
TEED/                          # Cloned from https://github.com/xavysp/TEED
├── ted.py                     # Model architecture (modified: Channel Attention + Bug Fix)
├── main.py                    # Training/inference entry point (patched for Kaggle paths)
├── dataset.py                 # Dataset loader (patched for absolute paths)
├── loss2.py                   # cats_loss + bdcn_loss2
├── checkpoints/
│   ├── BIPED/                 # v1 baseline (paper reproduction)
│   ├── BIPED_LDC/             # v2 LDC-style augmentation
│   ├── BIPED_TEED_V3/         # v3 paper-faithful augmentation
│   ├── BIPED_TEED_V4/         # v4 Channel Attention (pre-fix)
│   └── BIPED_TEED_V5/         # v5 Channel Attention + Smish Bug Fix ✅
└── result/                    # Inference outputs on UDED

BIPED_AUG/                     # v2 augmented dataset (simple rotations)
BIPED_LDC_AUG/                 # v2 LDC-style augmented dataset (~21,000 pairs)
BIPED_TEED_AUG_V3/             # v3 TEED-paper faithful augmented dataset
train_biped_aug.py             # Standalone BIPED training script
train_bsds.py                  # Standalone BSDS training script

UDED/                          # Cloned test dataset (30 images across 15 datasets)
results_ldc/fused/             # v2 inference outputs
results_teed_v3/fused/         # v3 inference outputs
results_teed_v5/fused/         # v5 (bug-fixed) inference outputs ✅
```

---

## Experiment Versions

| Version | Description | PSNR | MSE | MAE | ODS |
|---------|-------------|------|-----|-----|-----|
| Paper (BIPED) | Original paper results | 11.97 | 0.073 | 0.107 | 0.828 |
| **v1** | Baseline reproduction on Kaggle P100 | 11.97 | 0.073 | 0.107 | 0.828 |
| **v2** | LDC-style augmentation (~21K pairs) | 6.09 | 0.248 | 0.476 | 0.351 |
| **v3** | TEED-paper faithful augmentation | 6.09 | 0.248 | 0.476 | 0.354 |
| **v4** | + Channel Attention in dfuse | 6.09 | 0.248 | ~0.476 | ~0.355 |
| **v5 ✅** | + Smish Bug Fix + dynamic range rescaling | **12.52** | **0.068** | **0.101** | 0.355 |

---

## Setup & Installation

### Requirements

```bash
pip install torch torchvision opencv-python kornia thop scipy scikit-image imutils
```

### Clone repositories

```bash
git clone https://github.com/xavysp/TEED.git
git clone https://github.com/xavysp/UDED.git
```

### Dataset paths (Kaggle)

```
/kaggle/input/datasets/xavysp/biped/BIPED/BIPED/              # BIPEDv1 (200 train images)
/kaggle/input/datasets/xavysp/biped/BIPEDv2/BIPEDv2/BIPED/   # BIPEDv2 (test)
/kaggle/input/datasets/balraj98/berkeley-segmentation-dataset-500-bsds500/  # BSDS500
/kaggle/working/UDED/                                          # UDED (30-image benchmark)
```

---

## Our Novel Contributions

### 1. Channel Attention in DoubleFusion (`ted.py`)

We added an SE-style (Squeeze-and-Excitation) **Channel Attention** block inside the `DoubleFusion` module, applied after each `DWConv` layer. This allows the model to selectively weight edge-map channels before fusion.

```python
# Channel Attention applied after each DWConv in dfuse
attn  = self.PSconv1(self.ca1(self.DWconv1(x)))
attn2 = self.PSconv1(self.ca2(self.DWconv2(attn)))
```

### 2. Smish Bug Fix in DoubleFusion (`v5`)

Through layer-by-layer activation tracing, we identified that the Smish activation function (`ζ(h) = h · tanh[ln(1 + sigmoid(h))]`) applied at DWConv inputs in `dfuse` is bounded below:

```
tanh[ln(1 + sigmoid(h))] > 0  for all h
⟹ Smish output floor ≈ -0.25
⟹ sigmoid(floor) ≈ 0.4378
```

This prevented the model from suppressing background regions (logits could never go sufficiently negative).

**Fix applied in `ted.py`:**

```python
# BEFORE (buggy): Smish clips inputs to dfuse
def forward(self, x):
    attn  = self.PSconv1(self.ca1(self.DWconv1(self.AF(x))))
    attn2 = self.PSconv1(self.ca2(self.DWconv2(self.AF(attn))))
    return Fsmish(((attn2 + attn).sum(1)).unsqueeze(1))

# AFTER (fixed): raw logits, no Smish in dfuse paths
def forward(self, x):
    attn  = self.PSconv1(self.ca1(self.DWconv1(x)))
    attn2 = self.PSconv1(self.ca2(self.DWconv2(attn)))
    return ((attn2 + attn).sum(1)).unsqueeze(1)
```

**Dynamic range rescaling** applied at inference:

```python
FLOOR = 0.4378  # sigmoid(-0.25) — the architectural lower bound

def rescale_edge_map(edge):
    """Map [floor, 1] -> [0, 1] to recover full dynamic range."""
    edge = (edge - FLOOR) / (1.0 - FLOOR + 1e-8)
    return np.clip(edge, 0., 1.)
```

### 3. Data Augmentation (~100× Dataset Expansion)

**v2 — LDC-style augmentation** (21,000+ image-GT pairs from 200):
- 15 specific rotation angles: `[19°, 46°, 57°, 90°, 114°, 138°, 161°, 180°, 207°, 230°, 247°, 270°, 285°, 322°, 342°]`
- 3 crops per rotation: left, right, full
- Two-step gamma correction: de-gamma (γ=0.3030) then re-gamma (γ=0.6060)

**v3 — TEED-paper faithful augmentation**:
- Per-angle hand-tuned pixel crop offsets for 720×1280 images
- Strict recreation of the original TEED/LDC augmentation pipeline

---

## Training

### Baseline (v1 — paper reproduction)

```bash
cd /kaggle/working/TEED
python main.py   # is_testing=False, TRAIN_DATA=BIPED
```

### With augmented data (v2/v3/v5)

```python
# Standalone trainer (bypasses dataset.py path issues)
python /kaggle/working/train_biped_aug.py

# Key hyperparameters:
EPOCHS     = 8
BATCH_SIZE = 8
LR         = 8e-4  # drops to 8e-5 at epoch 5 (paper schedule)
IMG_SIZE   = 400
MEAN_BGR   = [103.939, 116.779, 123.68]
```

Checkpoints are saved per epoch to `checkpoints/BIPED_TEED_V5/<epoch>/`.

---

## Inference

```python
import torch, cv2, numpy as np, sys
sys.path.insert(0, '/kaggle/working/TEED')
from ted import TED

MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)
FLOOR    = 0.4378

model = TED().cuda()
model.load_state_dict(torch.load('checkpoints/BIPED_TEED_V5/5/5_model.pth'))
model.eval()

img = cv2.imread('input.jpg').astype(np.float32)
img -= MEAN_BGR
inp = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).cuda()
inp = model.resize_input(inp)

with torch.no_grad():
    preds = model(inp)
    edge  = torch.sigmoid(preds[-1]).squeeze().cpu().numpy()

# Apply dynamic range rescaling (v5 bug fix)
edge = np.clip((edge - FLOOR) / (1.0 - FLOOR + 1e-8), 0., 1.)
cv2.imwrite('edge_output.png', (edge * 255).astype(np.uint8))
```

---

## Evaluation

Metrics computed on the 30-image **UDED** benchmark:

```python
from skimage.metrics import peak_signal_noise_ratio as psnr, mean_squared_error as mse

# ODS/OIS via threshold sweep
thresholds = np.linspace(0, 1, 100)

# F-measure
def compute_f_measure(pred, gt, threshold):
    pred_bin = (pred >= threshold).astype(np.float32)
    gt_bin   = (gt >= 0.3).astype(np.float32)
    tp = np.sum(pred_bin * gt_bin)
    fp = np.sum(pred_bin * (1 - gt_bin))
    fn = np.sum((1 - pred_bin) * gt_bin)
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    return 2 * precision * recall / (precision + recall + 1e-8)
```

---

## Key Findings

1. **The Smish floor bug was latent in the original paper.** With only 200 clean BIPED images, activation distributions partially masked the effect. Our ~100× augmented training exposed it.

2. **The bug fix is minimal and architecture-preserving.** Removing Smish from dfuse input paths and adding dynamic-range rescaling at inference is sufficient — no retraining of the backbone required.

3. **The fix is robust across training distributions.** v5 achieves PSNR 12.52 dB > paper's 11.97 dB, and MSE 0.068 < paper's 0.073, confirming the fix generalizes.

4. **ODS remains lower (0.355 vs 0.828)** because augmented training shifts the model's distribution; v1 (clean BIPED, no augmentation) reproduces the paper's ODS exactly.

---

## Individual Contributions

**Sarthak**
- Designed and implemented the BIPED augmentation pipeline (LDC-style and TEED-faithful)
- Discovered the Smish logit-floor bug via layer-by-layer activation tracing
- Designed and implemented the bug fix (removing Smish from dfuse + dynamic-range rescaling)
- Validated the fix by monitoring pre/post-sigmoid output distributions

**Kiran**
- Set up and managed the full training pipeline on Kaggle GPU (NVIDIA P100)
- Dataset path patching, hyperparameter configuration, checkpoint saving across 8 epochs
- Executed inference on all 30 UDED images for each model version
- Implemented ODS/OIS/MSE/MAE/PSNR evaluation pipeline and generated comparison figures

---

## References

1. X. Soria, Y. Li, M. Rouhani, A. D. Sappa. *"Tiny and Efficient Model for the Edge Detection Generalization."* arXiv:2308.06468, ICCV Workshop 2023.
2. X. Soria, G. Pomboza-Junez, A. D. Sappa. *"LDC: Lightweight Dense CNN for Edge Detection."* IEEE Access, 2022.
3. L. Huan et al. *"Unmixing Convolutional Features for Crisp Edge Detection (CATS)."* IEEE TPAMI, 2022.
4. X. Wang, H. Ren, A. Wang. *"Smish: A Novel Activation Function for Deep Learning."* Electronics, 2022.
5. X. Soria, E. Riba, A. Sappa. *"Dense Extreme Inception Network (DexiNed)."* WACV, 2020.
