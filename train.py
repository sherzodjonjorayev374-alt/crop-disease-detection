"""Fine-tune EfficientNet-B0 on a leaf-disease ImageFolder dataset.

Expected layout (e.g. PlantVillage from Kaggle):
data/train/<Crop___Disease>/*.jpg   data/val/<Crop___Disease>/*.jpg
"""
import argparse, json, os

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
VAL_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def make_model(n):
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1)), transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20), transforms.ColorJitter(0.3, 0.3, 0.3), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tr = datasets.ImageFolder(os.path.join(a.data, "train"), train_tf)
    va = datasets.ImageFolder(os.path.join(a.data, "val"), VAL_TF)
    tr_dl, va_dl = DataLoader(tr, a.bs, shuffle=True, num_workers=2), DataLoader(va, a.bs, num_workers=2)

    model = make_model(len(tr.classes)).to(dev)
    # Stage 1: train head only; stage 2: unfreeze everything with a lower LR.
    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 1e-3)
    loss_fn, best = nn.CrossEntropyLoss(label_smoothing=0.1), 0.0
    for ep in range(a.epochs):
        if ep == 2:
            for p in model.features.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), 2e-4)
        model.train()
        for x, y in tr_dl:
            opt.zero_grad()
            loss_fn(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in va_dl:
                correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
        acc = correct / len(va)
        print(f"epoch {ep + 1}: val acc {acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"classes": tr.classes, "state": model.state_dict()}, "leaf_model.pth")
    json.dump({"best_val_acc": best, "num_classes": len(tr.classes)}, open("metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
