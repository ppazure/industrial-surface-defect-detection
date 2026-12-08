---
license: mit
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - image-segmentation
  - unet
  - defect-detection
  - pytorch
---

# SurfaceGuard AI: Industrial Surface Defect Segmentation

Segmentation models for the IIT Madras course "Intro to Deep Learning and Generative AI" (T3-2026)
Kaggle competition **SurfaceGuard AI: Industrial Surface Anomaly Segmentation**.

The models mark the exact defect pixels in grayscale images of steel sheets (128 × 800 pixels),
for four defect types: `defect_a`, `defect_b`, `defect_c` and `defect_d`.

## Models

| File | Model | Parameters | Validation score |
|---|---|---|---|
| `scratch_unet.pth` | U-Net written by hand, trained from scratch (baseline) | 7.8 M | 0.7260 |
| `pretrained_r34.pth` | U-Net with ImageNet-pretrained ResNet-34 encoder | 24.4 M | 0.7567 |
| `effb0_unet.pth` | U-Net with ImageNet-pretrained EfficientNet-B0 encoder | 6.3 M | 0.7659 |
| **Final model** | **Ensemble of ResNet-34 + EfficientNet-B0 U-Nets** | 30.7 M | **0.7734** |

**Kaggle leaderboard score of the final ensemble: 0.69071** (cutoff 0.65).

The architectures and the full inference pipeline are in `model.py`.

## Training

- Data: competition training set only (11,393 images), 88% training / 12% validation
- Input: grayscale, divided by 255 and standardised (mean 0.340, std 0.196)
- Training on 128 × 256 crops, 70% placed on a defect; random flips, brightness/contrast, sharpening and noise
- Loss: binary cross-entropy + Dice loss (per batch and per image)
- AdamW (weight decay 1e-4), one-cycle learning rate, mixed precision, batch size 32
- Epochs / max learning rate: scratch U-Net 40 / 1e-3, ResNet-34 80 / 3e-4, EfficientNet-B0 80 / 5e-4
- Best checkpoint chosen by the validation competition score; runs tracked with Weights & Biases

## Prediction

1. Predict probabilities for the full 128 × 800 image, plus left-right, up-down and both flips (flipped back and averaged).
2. Average the probabilities of the two pretrained models.
3. Post-process each defect type with tuned settings (pixel threshold, presence cut, minimum area).
4. Encode each mask as RLE (pixels numbered from 1, down each column).

## Usage

```python
import numpy as np
from PIL import Image
from model import load_ensemble, predict_masks, rle_encode, CLASSES

models = load_ensemble(".")                                   # folder with the .pth files
image = np.array(Image.open("example.jpg").convert("L"))      # (128, 800) uint8
masks = predict_masks(models, image)                          # (4, 128, 800) True / False

for name, mask in zip(CLASSES, masks):
    print(name, mask.sum(), "defect pixels |", rle_encode(mask)[:60])
```

Requirements: `torch`, `segmentation-models-pytorch`, `numpy`, `pillow` (see `requirements.txt`).

## Limitations

- `defect_b` is the hardest type (only 313 training images); thin lines next to the edge of the steel strip are often missed.
- The model raises false alarms for `defect_a` and `defect_c`.
- Validation scores are higher than the leaderboard score, so the test images seem to differ slightly from the training images.

## Author

Pavithra (24f1002525), IIT Madras BS Degree in Data Science and Applications.
