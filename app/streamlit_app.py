"""
SurfaceGuard AI - Streamlit app.
Upload a grayscale steel image and see the predicted defects of each type.
The trained weights are downloaded from my Hugging Face model repository.
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from model import CLASSES, IMAGE_HEIGHT, IMAGE_WIDTH, build_model, predict_probabilities, postprocess, rle_encode

# ----------------------------------------------------------
# CHANGE THIS to your Hugging Face model repository: "username/repo-name"
# ----------------------------------------------------------
HF_MODEL_REPO = "YOUR-HF-USERNAME/surfaceguard-defect-segmentation"

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_CHOICES = {
    "Ensemble: ResNet-34 + EfficientNet-B0 (final model)": ["pretrained_r34", "effb0_unet"],
    "EfficientNet-B0 U-Net": ["effb0_unet"],
    "ResNet-34 U-Net": ["pretrained_r34"],
    "U-Net from scratch": ["scratch_unet"],
}
COLOURS = {"defect_a": (255, 60, 60), "defect_b": (60, 220, 60), "defect_c": (60, 120, 255), "defect_d": (255, 200, 0)}
COLOUR_NAMES = {"defect_a": "red", "defect_b": "green", "defect_c": "blue", "defect_d": "yellow"}


@st.cache_resource(show_spinner="Loading the model (only the first time)...")
def get_model(model_name):
    """Download the weights once from Hugging Face, build the model and keep it in memory."""
    path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=f"{model_name}.pth")
    model = build_model(model_name)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def to_model_input(pil_image):
    """Any image -> grayscale 128 x 800 uint8, plus the original size."""
    gray = pil_image.convert("L")
    original_size = gray.size
    if original_size != (IMAGE_WIDTH, IMAGE_HEIGHT):
        gray = gray.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.BILINEAR)
    return np.array(gray), original_size


def overlay(gray, masks, alpha=0.5):
    picture = np.stack([gray] * 3, axis=-1).astype(np.float32)
    for name, mask in zip(CLASSES, masks):
        if mask.any():
            picture[mask] = (1 - alpha) * picture[mask] + alpha * np.array(COLOURS[name], dtype=np.float32)
    return picture.astype(np.uint8)


# ----------------------------------------------------------
# Page
# ----------------------------------------------------------
st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔍", layout="wide")
st.title("SurfaceGuard AI: Steel Surface Defect Segmentation")
st.write(
    "Upload a grayscale image of a steel sheet (best: 128 × 800 pixels). The model marks the pixels of four "
    "defect types: **defect_a (red)**, **defect_b (green)**, **defect_c (blue)** and **defect_d (yellow)**. "
    "Final model: ensemble of two U-Nets with pretrained encoders (Kaggle leaderboard score 0.69071)."
)

with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox("Model", list(MODEL_CHOICES))
    st.caption("Post-processing (threshold, presence cut, minimum area) was tuned per defect type on the validation set.")
    st.markdown("---")
    st.caption("Pavithra (24f1002525) · IIT Madras BS · Intro to Deep Learning and Generative AI (T3-2026)")

examples_folder = os.path.join(APP_FOLDER, "examples")
example_files = sorted(f for f in os.listdir(examples_folder) if f.lower().endswith((".jpg", ".png"))) \
    if os.path.isdir(examples_folder) else []

uploaded = st.file_uploader("Upload a steel image", type=["jpg", "jpeg", "png", "bmp"])
example = None
if example_files:
    example = st.selectbox("...or choose an example image", ["(none)"] + example_files)

pil_image = None
if uploaded is not None:
    try:
        pil_image = Image.open(uploaded)
    except Exception:
        st.error("This file could not be read as an image. Please upload a JPG or PNG file.")
elif example and example != "(none)":
    pil_image = Image.open(os.path.join(examples_folder, example))

if pil_image is None:
    st.info("Upload an image or choose an example to start.")
    st.stop()

gray, original_size = to_model_input(pil_image)
if original_size != (IMAGE_WIDTH, IMAGE_HEIGHT):
    st.warning(f"The image is {original_size[0]} × {original_size[1]} pixels; it was resized to 800 × 128 for the model.")

try:
    with st.spinner("Finding defects..."):
        models = [get_model(name) for name in MODEL_CHOICES[model_choice]]
        masks = postprocess(predict_probabilities(models, gray))
except Exception as error:
    st.error(f"Prediction failed: {error}")
    st.stop()

result = Image.fromarray(overlay(gray, masks))
if original_size != (IMAGE_WIDTH, IMAGE_HEIGHT):
    result = result.resize(original_size, Image.NEAREST)

st.subheader("Original image")
st.image(pil_image.convert("L"), use_container_width=True)
st.subheader("Predicted defects")
st.image(result, use_container_width=True)

found = [name for name, m in zip(CLASSES, masks) if m.any()]
if found:
    st.success("Defects found: " + ", ".join(f"{n} ({COLOUR_NAMES[n]})" for n in found))
else:
    st.success("No defect found.")

total = IMAGE_HEIGHT * IMAGE_WIDTH
st.dataframe(pd.DataFrame([{
    "Defect type": name,
    "Colour": COLOUR_NAMES[name],
    "Found": "yes" if masks[i].any() else "no",
    "Defect pixels": int(masks[i].sum()),
    "% of image": round(100 * masks[i].sum() / total, 2),
} for i, name in enumerate(CLASSES)]), hide_index=True, use_container_width=True)

with st.expander("Masks as RLE (competition format)"):
    st.code("\n".join(f"{name}: {rle_encode(m) or '(empty)'}" for name, m in zip(CLASSES, masks)))
