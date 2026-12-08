"""
SurfaceGuard AI - industrial surface defect segmentation (4 defect types).

Final model: ensemble of two U-Nets with ImageNet-pretrained encoders
(ResNet-34 and EfficientNet-B0), trained on 128 x 800 grayscale steel images.
The hand-written scratch U-Net (baseline) is included as well.

Usage:
    from model import load_ensemble, predict_masks, rle_encode
    models = load_ensemble(".")                       # folder with the .pth files
    masks = predict_masks(models, image)              # image: (128, 800) uint8 array
    rle = rle_encode(masks[0])                        # RLE of defect_a
"""

import os
import numpy as np
import torch
import torch.nn as nn

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
IMAGE_HEIGHT, IMAGE_WIDTH = 128, 800
PIXEL_MEAN, PIXEL_STD = 0.340, 0.196          # computed from the training images

# Post-processing tuned per defect type on the validation set (final ensemble)
SETTINGS = {
    "defect_a": {"threshold": 0.20, "presence": 0.40, "min_area": 0},
    "defect_b": {"threshold": 0.05, "presence": 0.05, "min_area": 200},
    "defect_c": {"threshold": 0.40, "presence": 0.60, "min_area": 50},
    "defect_d": {"threshold": 0.40, "presence": 0.05, "min_area": 400},
}


# ==========================================================
# Model 1: U-Net written by hand (trained from scratch)
# ==========================================================
class DoubleConv(nn.Module):
    """(3x3 convolution -> batch normalisation -> ReLU) two times."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class ScratchUNet(nn.Module):
    def __init__(self, number_of_classes=4):
        super().__init__()
        self.enc1 = DoubleConv(1, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(256, 512)
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(64, 32)
        self.output = nn.Conv2d(32, number_of_classes, kernel_size=1)
        nn.init.constant_(self.output.bias, -3.0)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


# ==========================================================
# Models 2 and 3: U-Nets with pretrained encoders
# ==========================================================
def build_model(model_name):
    """Create an empty model by name; the trained weights are loaded afterwards."""
    if model_name == "scratch_unet":
        return ScratchUNet(len(CLASSES))

    import segmentation_models_pytorch as smp
    encoders = {"pretrained_r34": "resnet34", "effb0_unet": "efficientnet-b0"}
    return smp.Unet(encoder_name=encoders[model_name], encoder_weights=None,
                    in_channels=1, classes=len(CLASSES))


def load_model(model_name, folder=".", device="cpu"):
    model = build_model(model_name)
    state = torch.load(os.path.join(folder, f"{model_name}.pth"), map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_ensemble(folder=".", device="cpu"):
    """The final model: ResNet-34 U-Net + EfficientNet-B0 U-Net."""
    return [load_model(name, folder, device) for name in ["pretrained_r34", "effb0_unet"]]


# ==========================================================
# Prediction
# ==========================================================
@torch.no_grad()
def predict_probabilities(models, image):
    """image: (128, 800) uint8 grayscale. Returns probabilities of shape (4, 128, 800)."""
    device = next(models[0].parameters()).device
    x = (image.astype(np.float32) / 255.0 - PIXEL_MEAN) / PIXEL_STD
    x = torch.from_numpy(x)[None, None].to(device)

    total = 0
    for model in models:
        probs = torch.sigmoid(model(x))
        for dims in ([3], [2], [2, 3]):                        # test-time flips
            probs = probs + torch.flip(torch.sigmoid(model(torch.flip(x, dims=dims))), dims=dims)
        total = total + probs / 4
    return (total / len(models))[0].cpu().numpy()


def postprocess(probabilities):
    """Probabilities (4, H, W) -> yes/no masks (4, H, W) with the tuned settings."""
    masks = np.zeros(probabilities.shape, dtype=bool)
    for i, name in enumerate(CLASSES):
        s = SETTINGS[name]
        mask = probabilities[i] > s["threshold"]
        if probabilities[i].max() > s["presence"] and mask.sum() >= s["min_area"]:
            masks[i] = mask
    return masks


def predict_masks(models, image):
    return postprocess(predict_probabilities(models, image))


# ==========================================================
# RLE (pixels numbered from 1, down each column)
# ==========================================================
def rle_decode(rle, height=IMAGE_HEIGHT, width=IMAGE_WIDTH):
    flat = np.zeros(height * width, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        numbers = [int(n) for n in rle.split()]
        for start, length in zip(numbers[0::2], numbers[1::2]):
            flat[start - 1:min(start - 1 + length, flat.size)] = 1
    return flat.reshape(width, height).T


def rle_encode(mask):
    flat = mask.T.flatten().astype(np.uint8)
    padded = np.concatenate([[0], flat, [0]])
    changes = np.where(padded[1:] != padded[:-1])[0] + 1
    starts, ends = changes[0::2], changes[1::2]
    return " ".join(f"{s} {e - s}" for s, e in zip(starts, ends))
