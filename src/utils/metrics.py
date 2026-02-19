
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve

@dataclass
class ClsMetrics:
    bacc: float
    f1_macro: float
    auc_ovr: float
    sens_at_spec: float
    spec_target: float

def _sens_at_spec_binary(y_true: np.ndarray, y_score: np.ndarray, spec_target: float) -> float:
    fpr, tpr, thr = roc_curve(y_true, y_score)
    spec = 1.0 - fpr
    # choose highest threshold with spec >= target
    mask = spec >= spec_target
    if not np.any(mask):
        return float(tpr[np.argmax(spec)])
    idx = np.argmax(tpr[mask])
    return float(tpr[mask][idx])

def sens_at_spec(y_true: np.ndarray, y_prob: np.ndarray, spec_target: float) -> float:
    # multiclass: compute macro average of one-vs-rest
    n_classes = y_prob.shape[1]
    vals = []
    for c in range(n_classes):
        yt = (y_true == c).astype(int)
        ys = y_prob[:, c]
        vals.append(_sens_at_spec_binary(yt, ys, spec_target))
    return float(np.mean(vals))

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, spec_target: float = 0.95) -> ClsMetrics:
    y_pred = np.argmax(y_prob, axis=1)
    bacc = balanced_accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro")
    # AUC OVR
    try:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr")
    except ValueError:
        # binary fallback
        auc = roc_auc_score(y_true, y_prob[:, 1])
    sens = sens_at_spec(y_true, y_prob, spec_target)
    return ClsMetrics(bacc=float(bacc), f1_macro=float(f1m), auc_ovr=float(auc), sens_at_spec=float(sens), spec_target=float(spec_target))
