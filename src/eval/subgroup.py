from __future__ import annotations
from typing import Dict, Any, List
import numpy as np

def subgroup_slices(age_last: np.ndarray, sex: np.ndarray, bins: List[int]) -> Dict[str, np.ndarray]:
    # age_last: [N] numeric, sex: [N] 0/1
    out = {}
    # age bins
    for a0, a1 in zip(bins[:-1], bins[1:]):
        mask = (age_last >= a0) & (age_last < a1)
        out[f"age_{a0}_{a1}"] = mask
    out["male"] = sex == 1
    out["female"] = sex == 0
    return out
