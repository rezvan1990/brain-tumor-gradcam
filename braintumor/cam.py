"""Grad-CAM and Grad-CAM++ for the slice classifier.

Grad-CAM (Selvaraju et al., 2017) pools the gradient of the target logit
inside each feature map. Grad-CAM++ (Chattopadhyay et al., 2018) replaces
that uniform pool with pixel weights derived from the first gradient. The
implementation follows the closed form used for a convolutional feature
map, not a finite-difference estimate of higher-order derivatives.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)

    def close(self) -> None:
        self._fwd.remove()
        self._bwd.remove()

    def _save_activation(self, _module, _inputs, output) -> None:
        self.activations = output

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0]

    def maps(self, image: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return Grad-CAM and Grad-CAM++ at the input resolution.

        ``image`` is one example, shape (1, C, H, W). The target is the
        positive-class logit (tumor present).
        """
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("Grad-CAM expects a batch of one so slices do not share a backward.")
        self.model.zero_grad(set_to_none=True)
        logit = self.model(image).view(-1)[0]
        logit.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("CAM hooks did not run. Check cam_layer.")
        acts = self.activations
        grads = self.gradients
        # Grad-CAM: channel weight = mean gradient.
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        # Grad-CAM++ closed form.
        grads2 = grads * grads
        grads3 = grads2 * grads
        sum_acts = acts.sum(dim=(2, 3), keepdim=True)
        alpha = grads2 / (2.0 * grads2 + sum_acts * grads3 + 1e-8)
        alpha = torch.where(grads != 0, alpha, torch.zeros_like(alpha))
        pp_weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        campp = F.relu((pp_weights * acts).sum(dim=1, keepdim=True))
        size = image.shape[-2:]
        cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
        campp = F.interpolate(campp, size=size, mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].detach().cpu().numpy()
        campp_np = campp[0, 0].detach().cpu().numpy()
        return cam_np, campp_np
