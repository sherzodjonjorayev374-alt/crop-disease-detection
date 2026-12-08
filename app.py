"""Web app: upload a leaf photo -> disease prediction + Grad-CAM heatmap."""
import gradio as gr
import numpy as np
import torch

from gradcam import GradCAM, overlay
from train import VAL_TF, make_model

ckpt = torch.load("leaf_model.pth", map_location="cpu")
CLASSES = ckpt["classes"]
model = make_model(len(CLASSES))
model.load_state_dict(ckpt["state"])
model.eval()
cam = GradCAM(model, model.features[-1])


def pretty(name):
    crop, _, disease = name.partition("___")
    return f"{crop.replace('_', ' ')} — {disease.replace('_', ' ') or 'unknown'}"


def predict(img):
    x = VAL_TF(img).unsqueeze(0)
    heat, probs = cam(x)
    small = np.array(img.resize((224, 224)))
    top = probs.topk(min(3, len(CLASSES)))
    return {pretty(CLASSES[i]): float(p) for p, i in zip(top.values, top.indices)}, overlay(small, heat)


gr.Interface(predict, gr.Image(type="pil", label="Leaf photo"),
             [gr.Label(label="Diagnosis"), gr.Image(label="Grad-CAM: where the model looked")],
             title="🌿 Crop Disease Detection").launch()
