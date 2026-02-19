
from __future__ import annotations
import argparse
import numpy as np
import torch
from tqdm import tqdm

from src.utils.metrics import compute_metrics
from src.data.dataset import SkinCsvDataset
from src.models.ssm import StateSpaceVisionModel
from src.utils.perturbations import PERTURBATIONS

def run(model, dl, device, perturb=None):
    y_true, y_prob = [], []
    with torch.no_grad():
        for batch in tqdm(dl, leave=False):
            x = batch.image.to(device)
            y = torch.tensor(batch.label, device=device) if not isinstance(batch.label, torch.Tensor) else batch.label.to(device)

            if perturb is not None:
                x_np = (x.detach().cpu().permute(0,2,3,1).numpy()*255.0).astype(np.uint8)
                x_p = []
                for i in range(x_np.shape[0]):
                    x_p.append(perturb(x_np[i]))
                x_p = np.stack(x_p, axis=0).astype(np.float32)/255.0
                x = torch.from_numpy(x_p).permute(0,3,1,2).to(device)

            logits = model(x)
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
            y_prob.append(prob)
            y_true.append(y.detach().cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_prob)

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
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = SkinCsvDataset(args.data_root, split=args.split, image_size=args.img_size, use_masks=False, augment=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = StateSpaceVisionModel(img_size=args.img_size, patch=args.patch, dim=args.dim, depth=args.depth, num_classes=args.num_classes).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    # clean
    yt, yp = run(model, dl, device, perturb=None)
    clean = compute_metrics(yt, yp, spec_target=args.spec_target)
    print("Clean:", clean)

    # perturbations
    for name, fn in PERTURBATIONS.items():
        yt2, yp2 = run(model, dl, device, perturb=fn)
        mets = compute_metrics(yt2, yp2, spec_target=args.spec_target)
        print(name, "->", mets)
        print("drops:",
              "bacc", clean.bacc - mets.bacc,
              "f1", clean.f1_macro - mets.f1_macro,
              "auc", clean.auc_ovr - mets.auc_ovr,
              "sens", clean.sens_at_spec - mets.sens_at_spec)

if __name__ == "__main__":
    main()
