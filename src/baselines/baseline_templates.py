from __future__ import annotations
# This file provides templates for implementing baselines consistently.
# For real datasets, plug in feature extraction and match the same prospective split.

from typing import Dict, Any
import numpy as np

def last_observation_features(X_cont: np.ndarray, X_cat: np.ndarray) -> np.ndarray:
    # X_cont: [N,T,C], X_cat: [N,T,K]
    # example: concatenate last time step
    return np.concatenate([X_cont[:, -1, :], X_cat[:, -1, :].astype(np.float32)], axis=1)

# Implement concrete baselines in separate files if needed:
# - xgboost_baseline.py
# - cox_baseline.py
# - deepsurv_baseline.py
