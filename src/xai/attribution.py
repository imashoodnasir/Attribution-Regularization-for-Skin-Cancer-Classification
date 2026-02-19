
from __future__ import annotations
from typing import Optional, Tuple
import torch
import torch.nn.functional as F

def grad_x_input(model, x: torch.Tensor, target: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Gradient * input saliency. Returns Bx1xHxW normalized to [0,1]."""
    model.eval()
    x = x.clone().detach().requires_grad_(True)
    logits = model(x)
    if target is None:
        target = logits.argmax(dim=1)
    sel = logits.gather(1, target.view(-1,1)).sum()
    model.zero_grad(set_to_none=True)
    sel.backward()
    g = x.grad.detach()
    sal = (g * x).abs().mean(dim=1, keepdim=True)  # B,1,H,W
    # normalize per-sample
    B = sal.shape[0]
    sal = sal.view(B, -1)
    sal = (sal - sal.min(dim=1, keepdim=True).values) / (sal.max(dim=1, keepdim=True).values - sal.min(dim=1, keepdim=True).values + 1e-8)
    return sal.view(B, 1, x.shape[2], x.shape[3])

def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.flatten(1)
    b = b.flatten(1)
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    return (a*b).sum(dim=1)

def iou_thresh(a: torch.Tensor, b: torch.Tensor, q: float = 0.85) -> torch.Tensor:
    """IoU of top-(1-q) quantile regions."""
    B = a.shape[0]
    af = a.flatten(1)
    bf = b.flatten(1)
    ta = torch.quantile(af, q, dim=1, keepdim=True)
    tb = torch.quantile(bf, q, dim=1, keepdim=True)
    am = (af >= ta).float()
    bm = (bf >= tb).float()
    inter = (am*bm).sum(dim=1)
    union = (am + bm - am*bm).sum(dim=1) + 1e-8
    return inter / union

def total_variation(x: torch.Tensor) -> torch.Tensor:
    tv_h = (x[:,:,1:,:] - x[:,:,:-1,:]).abs().mean()
    tv_w = (x[:,:,:,1:] - x[:,:,:,:-1]).abs().mean()
    return tv_h + tv_w

def attribution_regularization_loss(attr: torch.Tensor, mask: Optional[torch.Tensor] = None,
                                   w_sparse: float = 1.0, w_tv: float = 0.5, w_mask: float = 0.5) -> torch.Tensor:
    """Compactness + smoothness + optional lesion alignment."""
    l_sparse = attr.mean()  # L1 proxy since attr >= 0
    l_tv = total_variation(attr)
    loss = w_sparse*l_sparse + w_tv*l_tv
    if mask is not None:
        # encourage attribution mass inside lesion region
        # maximize overlap -> minimize outside mass
        outside = (attr * (1.0 - mask)).mean()
        loss = loss + w_mask*outside
    return loss

def stability_loss(attr_clean: torch.Tensor, attr_pert: torch.Tensor) -> torch.Tensor:
    cs = cosine_sim(attr_clean, attr_pert)
    iou = iou_thresh(attr_clean, attr_pert, q=0.85)
    # maximize both => minimize (1 - metric)
    return (1.0 - cs).mean() + (1.0 - iou).mean()
