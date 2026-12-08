<h1 align="center">🌿 Crop Disease Detection</h1>
<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/EfficientNet--B0-transfer%20learning-orange?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Grad--CAM-explainable%20AI-8A2BE2?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/AgriTech-🌾-2e7d32?style=for-the-badge"/>
</p>

<p align="center">Snap a photo of a leaf → get the likely disease and a heatmap showing <i>why</i>. Built for AgriTech in Uzbekistan and beyond.</p>

## ✨ Features
- 🧠 EfficientNet-B0 transfer learning, two-stage fine-tuning (head → full network)
- 🔄 Strong augmentation (flips, rotation, color jitter) for field photos
- 🔥 **Grad-CAM** explanations — builds trust with farmers and agronomists
- 🌐 Gradio web app, runs on CPU

## 📁 Data
Use the public **PlantVillage** dataset (Kaggle) or your own photos in `data/train/<Crop___Disease>/` and `data/val/...` folders.

## 🚀 Usage
```bash
pip install -r requirements.txt
python train.py --data data --epochs 8     # saves leaf_model.pth + metrics.json
python app.py
```

## 📄 License
MIT © Sherzodjon Jorayev
