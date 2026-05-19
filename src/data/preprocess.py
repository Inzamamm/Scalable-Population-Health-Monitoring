from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import os
from .synth import SynthSpec, make_synth_long_table
from ..utils.io import ensure_dir, save_json

def build_vocab_from_codes(df: pd.DataFrame, col: str = "codes") -> Dict[str, Any]:
    # assumes each row has list of ints
    all_codes = set()
    for x in df[col].values:
        if isinstance(x, list):
            all_codes.update(x)
    codes_sorted = sorted(list(all_codes))
    code2id = {int(c): int(i) for i, c in enumerate(codes_sorted)}
    return {"code2id": code2id, "vocab_size": len(code2id)}

def compute_cont_stats(df: pd.DataFrame, cont_cols: List[str]) -> Dict[str, Dict[str, float]]:
    stats = {}
    for c in cont_cols:
        mu = float(df[c].mean())
        sd = float(df[c].std(ddof=0) + 1e-8)
        stats[c] = {"mean": mu, "std": sd}
    return stats

def apply_cont_stats(df: pd.DataFrame, stats: Dict[str, Dict[str, float]], cont_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cont_cols:
        mu = stats[c]["mean"]
        sd = stats[c]["std"]
        out[c] = (out[c] - mu) / sd
    return out

def make_horizon_labels(df: pd.DataFrame, tasks: List[str], horizons: List[int], max_T: int) -> Dict[str, np.ndarray]:
    # df is long: (person_id, t, event_task)
    persons = df["person_id"].unique()
    persons.sort()
    pid2idx = {int(p): int(i) for i, p in enumerate(persons)}
    N = len(persons)
    T = max_T
    M = len(tasks)
    Hs = horizons

    # event time per person per task
    event_time = np.full((N, M), fill_value=-1, dtype=np.int32)
    for m, task in enumerate(tasks):
        tmp = df.groupby("person_id")[f"event_time_{task}"].max()
        for pid, et in tmp.items():
            event_time[pid2idx[int(pid)], m] = int(et)

    labels = {}
    for H in Hs:
        Y = np.zeros((N, T, M), dtype=np.float32)
        for i in range(N):
            for t in range(1, T + 1):
                for m in range(M):
                    et = event_time[i, m]
                    if et < 0:
                        Y[i, t - 1, m] = 0.0
                    else:
                        Y[i, t - 1, m] = 1.0 if (t < et <= t + int(H)) else 0.0
        labels[f"H{H}"] = Y
    return labels

def preprocess_synth(cfg: Dict[str, Any]) -> None:
    ds = cfg["dataset"]
    processed_dir = ds["processed_dir"]
    ensure_dir(processed_dir)

    spec = SynthSpec(
        n_people=int(ds["n_people"]),
        max_T=int(ds["max_T"]),
        n_cont=int(ds["n_cont"]),
        n_cat=int(ds["n_cat"]),
        cat_cardinality=list(ds["cat_cardinality"]),
        n_codes=int(ds["n_codes"]),
        avg_codes_per_t=int(ds["avg_codes_per_t"]),
        tasks=[t["name"] for t in ds["tasks"]],
    )
    df = make_synth_long_table(spec, seed=int(cfg["seed"]))
    # determine columns
    cont_cols = [c for c in df.columns if c.startswith("cont_")]
    cat_cols = [c for c in df.columns if c.startswith("cat_")]

    # forward-chaining split by time index
    train_T = int(ds["splits"]["train_T"])
    val_T = int(ds["splits"]["val_T"])
    test_T = int(ds["splits"]["test_T"])

    df_train = df[df["t"] <= train_T].copy()

    cont_stats = compute_cont_stats(df_train, cont_cols)
    df = apply_cont_stats(df, cont_stats, cont_cols)

    vocab = build_vocab_from_codes(df, col="codes")

    # Build tensors
    persons = np.sort(df["person_id"].unique())
    pid2idx = {int(p): int(i) for i, p in enumerate(persons)}
    N = len(persons)
    T = int(ds["max_T"])
    n_cont = len(cont_cols)
    n_cat = len(cat_cols)
    vocab_size = int(vocab["vocab_size"])

    X_cont = np.zeros((N, T, n_cont), dtype=np.float32)
    X_cat = np.zeros((N, T, n_cat), dtype=np.int64)
    X_codes = [[[] for _ in range(T)] for _ in range(N)]
    age = np.zeros((N, T), dtype=np.int32)
    sex = np.zeros((N,), dtype=np.int32)

    for _, r in df.iterrows():
        i = pid2idx[int(r["person_id"])]
        t = int(r["t"]) - 1
        age[i, t] = int(r["age"])
        sex[i] = int(r["sex"])
        X_cont[i, t, :] = r[cont_cols].to_numpy(dtype=np.float32)
        X_cat[i, t, :] = r[cat_cols].to_numpy(dtype=np.int64)
        X_codes[i][t] = [int(vocab["code2id"][int(c)]) for c in r["codes"] if int(c) in vocab["code2id"]]

    tasks = [t["name"] for t in ds["tasks"]]
    horizons = [int(x // ds["delta_days"]) for x in ds["horizons_days"]]  # convert days to intervals (years)
    horizons = [max(1, h) for h in horizons]
    labels_by_h = make_horizon_labels(df, tasks, horizons, max_T=T)

    # masks: valid time steps per split (all time steps available, but eval uses windows)
    split = {"train_T": train_T, "val_T": val_T, "test_T": test_T, "max_T": T}

    np.save(os.path.join(processed_dir, "X_cont.npy"), X_cont)
    np.save(os.path.join(processed_dir, "X_cat.npy"), X_cat)
    np.save(os.path.join(processed_dir, "age.npy"), age)
    np.save(os.path.join(processed_dir, "sex.npy"), sex)
    # codes as json lines
    codes_path = os.path.join(processed_dir, "X_codes.jsonl")
    with open(codes_path, "w", encoding="utf-8") as f:
        for i in range(N):
            f.write(str(X_codes[i]).replace("'", '"') + "\n")

    for k, Y in labels_by_h.items():
        np.save(os.path.join(processed_dir, f"Y_{k}.npy"), Y)

    meta = {
        "N": N, "T": T,
        "cont_cols": cont_cols,
        "cat_cols": cat_cols,
        "cat_cardinality": spec.cat_cardinality,
        "vocab_size": vocab_size,
        "tasks": tasks,
        "horizons_intervals": horizons,
        "split": split,
        "cont_stats": cont_stats,
    }
    save_json(os.path.join(processed_dir, "meta.json"), meta)
