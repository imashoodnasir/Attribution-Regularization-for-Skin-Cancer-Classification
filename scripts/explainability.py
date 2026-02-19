
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from src.data.dataset import SkinCsvDataset
from src.models.ssm import StateSpaceVisionModel
from src.xai.attribution import grad_x_input, cosine_sim, iou_thresh
from src.utils.perturbations import PERTURBATIONS

def deletion_insertion(model, x, y, steps=20, mode="deletion"):
    """Simple deletion/insertion with attribution ordering using grad*input."""
    device = x.device
    attr = grad_x_input(model, x, target=y)  # B,1,H,W in [0,1]
    B, _, H, W = attr.shape
    flat = attr.view(B, -1)
    order = torch.argsort(flat, dim=1, descending=True)  # most important first

    # baseline: blurred image for insertion, original for deletion
    if mode == "insertion":
        # blur via avg pool
        base = torch.nn.functional.avg_pool2d(x, kernel_size=11, stride=1, padding=5)
        cur = base.clone()
        src = x
    else:
        cur = x.clone()
        src = torch.zeros_like(x)

    scores = []
    for s in range(steps+1):
        frac = s / steps
        k = int(frac * H * W)
        if k > 0:
            idx = order[:, :k]  # B,k
            # apply mask per sample
            cur2 = cur.view(B, x.shape[1], -1)
            src2 = src.view(B, x.shape[1], -1)
            for i in range(B):
                cur2[i, :, idx[i]] = src2[i, :, idx[i]]
            cur = cur2.view(B, x.shape[1], H, W)

        with torch.no_grad():
            prob = torch.softmax(model(cur), dim=1)
            p = prob.gather(1, y.view(-1,1)).squeeze(1)
            scores.append(p.detach().cpu().numpy())
    scores = np.stack(scores, axis=1)  # B,steps+1
    # area under curve proxy
    auc = scores.mean(axis=0).mean()
    return float(auc)

def pointing_game(attr, mask):
    # attr: B,1,H,W ; mask: B,1,H,W binary
    B = attr.shape[0]
    a = attr.view(B, -1)
    m = mask.view(B, -1)
    peak = torch.argmax(a, dim=1)
    hit = m[torch.arange(B), peak] > 0.5
    return float(hit.float().mean().item())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--use_masks", type=int, default=0)
    ap.add_argument("--stability_perturb", type=str, default="jpeg_compression", choices=list(PERTURBATIONS.keys()))
    ap.add_argument("--out_dir", type=str, default="runs/xai")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = SkinCsvDataset(args.data_root, split=args.split, image_size=args.img_size, use_masks=bool(args.use_masks), augment=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = StateSpaceVisionModel(img_size=args.img_size, patch=args.patch, dim=args.dim, depth=args.depth, num_classes=args.num_classes).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    pert_fn = PERTURBATIONS[args.stability_perturb]

    cos_vals, iou_vals = [], []
    del_scores, ins_scores = [], []
    pg_vals = []

    for batch in tqdm(dl):
        x = batch.image.to(device)
        y = torch.tensor(batch.label, device=device) if not isinstance(batch.label, torch.Tensor) else batch.label.to(device)
        m = batch.mask.to(device) if batch.mask is not None else None

        attr = grad_x_input(model, x, target=y)

        # stability: compare to perturbed attributions
        x_np = (x.detach().cpu().permute(0,2,3,1).numpy()*255.0).astype(np.uint8)
        x_p = []
        for i in range(x_np.shape[0]):
            x_p.append(pert_fn(x_np[i]))
        x_p = np.stack(x_p, axis=0).astype(np.float32)/255.0
        x_p = torch.from_numpy(x_p).permute(0,3,1,2).to(device)
        attr_p = grad_x_input(model, x_p, target=y)

        cos = cosine_sim(attr, attr_p)
        iou = iou_thresh(attr, attr_p, q=0.85)
        cos_vals.append(cos.detach().cpu().numpy())
        iou_vals.append(iou.detach().cpu().numpy())

        # faithfulness
        del_scores.append(deletion_insertion(model, x, y, steps=20, mode="deletion"))
        ins_scores.append(deletion_insertion(model, x, y, steps=20, mode="insertion"))

        # pointing game
        if m is not None:
            pg_vals.append(pointing_game(attr, m))

    cos_vals = np.concatenate(cos_vals)
    iou_vals = np.concatenate(iou_vals)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    res = {
        "cosine_mean": float(cos_vals.mean()),
        "cosine_std": float(cos_vals.std()),
        "iou_mean": float(iou_vals.mean()),
        "iou_std": float(iou_vals.std()),
        "deletion_score": float(np.mean(del_scores)),
        "insertion_score": float(np.mean(ins_scores)),
        "pointing_game": float(np.mean(pg_vals)) if len(pg_vals) else None,
        "num_samples": int(len(ds)),
        "perturb": args.stability_perturb,
    }
    import json
    with open(out / "xai_metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(res)

if __name__ == "__main__":
    main()
