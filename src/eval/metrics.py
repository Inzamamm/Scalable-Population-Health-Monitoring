from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")

def _safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")

def c_index_pairwise(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    # simple concordance for time-to-event, using risk score (higher risk -> earlier event)
    n = len(risk)
    num = 0.0
    den = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if event[i] == 1 and time[i] < time[j]:
                den += 1.0
                if risk[i] > risk[j]:
                    num += 1.0
                elif risk[i] == risk[j]:
                    num += 0.5
    return float(num / den) if den > 0 else float("nan")

def compute_population_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    # y_true,y_prob: [N, M]
    M = y_true.shape[1]
    aurocs = []
    auprcs = []
    for m in range(M):
        aurocs.append(_safe_auroc(y_true[:, m], y_prob[:, m]))
        auprcs.append(_safe_auprc(y_true[:, m], y_prob[:, m]))
    auroc_macro = float(np.nanmean(aurocs))
    auprc_macro = float(np.nanmean(auprcs))
    return {"auroc": aurocs, "auprc": auprcs, "auroc_macro": auroc_macro, "auprc_macro": auprc_macro}
