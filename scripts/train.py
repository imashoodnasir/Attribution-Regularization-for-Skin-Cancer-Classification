
from __future__ import annotations
import argparse, os, time
from pathlib import Path
import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm

from src.utils.seed import seed_everything
from src.utils.logger import JsonlLogger
from src.utils.metrics import compute_metrics
from src.data.loader import make_loaders
from src.models.ssm import StateSpaceVisionModel
from src.train.losses import class_balanced_ce
from src.xai.attribution import grad_x_input, attribution_regularization_loss, stability_loss
from src.utils.perturbations import PERTURBATIONS

def to_device(batch, device):
    x = batch.image.to(device)
    y = torch.tensor(batch.label).to(device) if not isinstance(batch.label, torch.Tensor) else batch.label.to(device)
    m = batch.mask.to(device) if batch.mask is not None else None
    return x, y, m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="runs/exp")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--num_classes", type=int, required=True)

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--lambda_attr", type=float, default=0.10)
    ap.add_argument("--lambda_stab", type=float, default=0.05)
    ap.add_argument("--use_masks", type=int, default=0)

    ap.add_argument("--spec_target", type=float, default=0.95)
    ap.add_argument("--perturb_for_stability", type=str, default="jpeg_compression",
                   choices=list(PERTURBATIONS.keys()))
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out = Path(args.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(str(out / "metrics.jsonl"))

    train_loader, val_loader, _ = make_loaders(
        args.data_root, image_size=args.img_size, batch_size=args.batch_size,
        num_workers=args.num_workers, use_masks=bool(args.use_masks),
        stratified_batches=True, class_balanced=True, seed=args.seed
    )

    model = StateSpaceVisionModel(
        img_size=args.img_size, patch=args.patch, dim=args.dim, depth=args.depth,
        num_classes=args.num_classes
    ).to(device)

    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best = -1.0
    perturb_fn = PERTURBATIONS[args.perturb_for_stability]

    for epoch in range(1, args.epochs+1):
        model.train()
        t0 = time.time()
        losses = []

        for batch in tqdm(train_loader, desc=f"Train {epoch}/{args.epochs}", leave=False):
            x = batch.image.to(device)
            y = torch.tensor(batch.label, device=device) if not isinstance(batch.label, torch.Tensor) else batch.label.to(device)
            m = batch.mask.to(device) if (batch.mask is not None) else None

            logits = model(x)
            loss_cls = class_balanced_ce(logits, y, num_classes=args.num_classes)

            # attribution map on clean inputs (cheap)
            attr = grad_x_input(model, x, target=y)

            loss_attr = attribution_regularization_loss(attr, mask=m, w_sparse=1.0, w_tv=0.5, w_mask=0.5)

            # stability: compare clean vs perturbed attribution
            if args.lambda_stab > 0:
                # create a perturbed version on CPU using numpy/cv2, then back to tensor
                x_np = (x.detach().cpu().permute(0,2,3,1).numpy() * 255.0).astype(np.uint8)
                x_pert = []
                for i in range(x_np.shape[0]):
                    x_pert.append(perturb_fn(x_np[i]))
                x_pert = np.stack(x_pert, axis=0).astype(np.float32) / 255.0
                x_pert = torch.from_numpy(x_pert).permute(0,3,1,2).to(device)
                attr_pert = grad_x_input(model, x_pert, target=y)
                loss_stab = stability_loss(attr, attr_pert)
            else:
                loss_stab = torch.tensor(0.0, device=device)

            loss = loss_cls + args.lambda_attr * loss_attr + args.lambda_stab * loss_stab

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            losses.append(float(loss.detach().cpu()))

        # validation
        model.eval()
        y_true, y_prob = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Val", leave=False):
                x = batch.image.to(device)
                y = torch.tensor(batch.label, device=device) if not isinstance(batch.label, torch.Tensor) else batch.label.to(device)
                logits = model(x)
                prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
                y_prob.append(prob)
                y_true.append(y.detach().cpu().numpy())
        y_true = np.concatenate(y_true)
        y_prob = np.concatenate(y_prob)
        mets = compute_metrics(y_true, y_prob, spec_target=args.spec_target)

        rec = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else None,
            "bacc": mets.bacc,
            "f1_macro": mets.f1_macro,
            "auc_ovr": mets.auc_ovr,
            "sens_at_spec": mets.sens_at_spec,
            "spec_target": mets.spec_target,
            "time_sec": round(time.time()-t0, 2),
        }
        logger.log(rec)
        print(rec)

        score = mets.auc_ovr
        if score > best:
            best = score
            ckpt = {"model": model.state_dict(), "args": vars(args)}
            torch.save(ckpt, out / "checkpoints" / "best.pt")

    print(f"Best AUC: {best:.4f}  | saved to {out/'checkpoints'/'best.pt'}")

if __name__ == "__main__":
    main()
