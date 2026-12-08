"""Grad-CAM: highlight leaf regions that drove the prediction."""
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, cls=None):
        self.model.zero_grad()
        out = self.model(x)
        cls = int(out.argmax(1)) if cls is None else cls
        out[0, cls].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().cpu().numpy(), torch.softmax(out, 1)[0].detach()


def overlay(img_rgb: np.ndarray, cam: np.ndarray, alpha=0.45):
    import matplotlib.cm as cm
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    return (img_rgb * (1 - alpha) + heat * alpha).astype(np.uint8)
