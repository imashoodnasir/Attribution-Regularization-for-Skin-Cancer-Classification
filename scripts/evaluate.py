
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from src.utils.metrics import compute_metrics
from src.data.dataset import SkinCsvDataset
from src.models.ssm import StateSpaceVisionModel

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
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--spec_target", type=float, default=0.95)
    ap.add_argument("--out_dir", type=str, default="runs/eval")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = SkinCsvDataset(args.data_root, split=args.split, image_size=args.img_size, use_masks=False, augment=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = StateSpaceVisionModel(img_size=args.img_size, patch=args.patch, dim=args.dim, depth=args.depth, num_classes=args.num_classes).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    y_true, y_prob = [], []
    with torch.no_grad():
        for batch in tqdm(dl):
            x = batch.image.to(device)
            y = torch.tensor(batch.label, device=device) if not isinstance(batch.label, torch.Tensor) else batch.label.to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
            y_prob.append(prob)
            y_true.append(y.detach().cpu().numpy())

    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    mets = compute_metrics(y_true, y_prob, spec_target=args.spec_target)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        import json
        json.dump(mets.__dict__, f, indent=2)

    print("Metrics:", mets)

if __name__ == "__main__":
    main()
