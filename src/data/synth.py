from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

@dataclass
class SynthSpec:
    n_people: int
    max_T: int
    n_cont: int
    n_cat: int
    cat_cardinality: List[int]
    n_codes: int
    avg_codes_per_t: int
    tasks: List[str]

def make_synth_long_table(spec: SynthSpec, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(spec.n_people):
        age0 = rng.integers(18, 80)
        sex = rng.integers(0, 2)
        base_risk = 0.02 + 0.002 * (age0 - 50) + 0.02 * sex + rng.normal(0, 0.02)
        base_risk = float(np.clip(base_risk, 0.001, 0.2))

        # latent trend
        drift = rng.normal(0.0, 0.03)

        # outcomes: generate event time (interval index) with increasing hazard
        event_times = {}
        for task in spec.tasks:
            hazard = np.clip(base_risk + (0.01 if task == "mortality" else 0.015), 0.001, 0.3)
            t_event = None
            for t in range(1, spec.max_T + 1):
                p = float(np.clip(hazard + 0.01 * t + rng.normal(0, 0.005), 0.001, 0.7))
                if rng.random() < p:
                    t_event = t
                    break
            event_times[task] = t_event  # None means censored

        for t in range(1, spec.max_T + 1):
            cont = rng.normal(0, 1, size=(spec.n_cont,)) + drift * t + 0.2 * sex + 0.01 * (age0 - 50)
            cats = [int(rng.integers(0, spec.cat_cardinality[j])) for j in range(spec.n_cat)]
            n_codes = max(1, int(rng.poisson(spec.avg_codes_per_t)))
            codes = rng.integers(0, spec.n_codes, size=(n_codes,)).tolist()

            row = {
                "person_id": pid,
                "t": t,
                "age": int(age0 + t),
                "sex": int(sex),
                "codes": codes,
            }
            for j in range(spec.n_cont):
                row[f"cont_{j}"] = float(cont[j])
            for j in range(spec.n_cat):
                row[f"cat_{j}"] = int(cats[j])

            # per-task event indicator at time t (occurs exactly at t)
            for task in spec.tasks:
                row[f"event_{task}"] = 1 if event_times[task] == t else 0
                row[f"censor_{task}"] = 0 if event_times[task] is None else 1
                row[f"event_time_{task}"] = -1 if event_times[task] is None else int(event_times[task])

            rows.append(row)
    return pd.DataFrame(rows)
