# Explainable State-Space Foundation Model with Attribution Regularization (PyTorch)

This repository provides a **reproducible reference implementation** of the proposed methodology:
an image **State-Space Vision Model** trained with **attribution regularization** and optional
**attribution stability** under perturbations.

It is designed for dermoscopic **skin lesion classification** (PH2 / HAM10000 / ISIC2019 / ISIC2020),
but it works with any dataset laid out as a folder-of-images + CSV labels.

---

## 1) Environment

Tested with Python 3.10+.

```bash
pip install -r requirements.txt
```

---

## 2) Data format (generic and dataset-agnostic)

Create a dataset directory, e.g. `data/HAM10000/`, with:

- `images/` : all images (jpg/png)
- `labels.csv` : at minimum two columns:
  - `image` : filename relative to `images/` (e.g. `ISIC_0000000.jpg`)
  - `label` : integer class id (0..C-1)
- optional `masks/` : segmentation masks aligned to images (png), used for pointing-game + boundary losses
- optional columns in `labels.csv`:
  - `split` : one of `train`, `val`, `test` (otherwise random split is performed)

Example `labels.csv`:

```csv
image,label,split
ISIC_0000000.jpg,0,train
ISIC_0000001.jpg,1,val
ISIC_0000002.jpg,0,test
```

---

## 3) Train

```bash
python -m scripts.train   --data_root data/HAM10000   --num_classes 7   --epochs 100   --batch_size 32   --lr 3e-4   --weight_decay 1e-4   --lambda_attr 0.10   --lambda_stab 0.05   --use_masks 1   --out_dir runs/ham10000
```

The training script saves:
- `runs/.../checkpoints/best.pt`
- logs in `runs/.../metrics.jsonl`

---

## 4) Evaluate

```bash
python -m scripts.evaluate   --data_root data/HAM10000   --num_classes 7   --ckpt runs/ham10000/checkpoints/best.pt   --split test   --out_dir runs/ham10000_eval
```

---

## 5) Robustness evaluation under perturbations

```bash
python -m scripts.robustness   --data_root data/HAM10000   --num_classes 7   --ckpt runs/ham10000/checkpoints/best.pt   --split test
```

---

## 6) Explainability evaluation (stability, faithfulness, pointing-game)

```bash
python -m scripts.explainability   --data_root data/HAM10000   --num_classes 7   --ckpt runs/ham10000/checkpoints/best.pt   --split test   --use_masks 1
```

---

## Notes

- This is a **paper-faithful reference** implementation focusing on:
  1) patch-tokenization
  2) state-space sequence modeling over tokens
  3) attribution-regularized training (compactness + smoothness + optional lesion alignment)
  4) attribution stability under perturbations

- Replace datasets freely; all scripts work as long as the CSV is correct.
