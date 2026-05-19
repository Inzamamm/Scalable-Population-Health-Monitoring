from __future__ import annotations
import argparse, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.utils.io import ensure_dir, save_csv, load_json
from src.data.dataset import LongitudinalDataset, collate_batch
from src.models.model import MultiTaskSeqModel

import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    processed_dir = ds_cfg["processed_dir"]
    meta = load_json(os.path.join(processed_dir, "meta.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    horizons_days = ds_cfg["horizons_days"]
    delta = int(ds_cfg["delta_days"])
    H = max(1, int(horizons_days[0] // delta))
    horizon_key = f"H{H}"

    data = LongitudinalDataset(processed_dir, horizon_key=horizon_key)
    loader = DataLoader(data, batch_size=int(cfg["train"]["batch_size"]), shuffle=False, num_workers=0, collate_fn=collate_batch)

    model = MultiTaskSeqModel(
        n_cont=len(meta["cont_cols"]),
        cat_cardinality=list(meta["cat_cardinality"]),
        vocab_size=int(meta["vocab_size"]),
        n_tasks=len(meta["tasks"]),
        d_model=int(cfg["model"]["d_model"]),
        n_heads=int(cfg["model"]["n_heads"]),
        n_layers=int(cfg["model"]["n_layers"]),
        dropout=float(cfg["model"]["dropout"]),
        max_T=int(meta["T"]) + 5,
    ).to(device)

    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    # inference latency per individual and throughput
    n_warm = 5
    n_steps = 20
    times = []
    with torch.no_grad():
        it = iter(loader)
        for _ in range(n_warm):
            batch = next(it)
            for k in ["x_cont", "x_cat", "age", "sex", "y", "attn_mask"]:
                batch[k] = batch[k].to(device)
            _ = model(batch["x_cont"], batch["x_cat"], batch["age"], batch["sex"], batch["codes"], batch["attn_mask"])
        it = iter(loader)
        for _ in range(n_steps):
            batch = next(it)
            for k in ["x_cont", "x_cat", "age", "sex", "y", "attn_mask"]:
                batch[k] = batch[k].to(device)
            t0 = time.perf_counter()
            _ = model(batch["x_cont"], batch["x_cat"], batch["age"], batch["sex"], batch["codes"], batch["attn_mask"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append(t1 - t0)

    batch_size = int(cfg["train"]["batch_size"])
    mean_step = float(np.mean(times))
    latency_per_ind = 1000.0 * mean_step / batch_size
    throughput = float(batch_size / mean_step)

    # memory
    peak_mem_gb = float("nan")
    if device.type == "cuda":
        peak_mem_gb = float(torch.cuda.max_memory_allocated() / (1024**3))

    out_dir = os.path.join("results", cfg["run_name"])
    ensure_dir(os.path.join(out_dir, "tables"))

    df = pd.DataFrame([{
        "batch_size": batch_size,
        "mean_step_s": mean_step,
        "latency_ms_per_individual": latency_per_ind,
        "throughput_samples_per_s": throughput,
        "peak_memory_gb": peak_mem_gb,
    }])
    save_csv(os.path.join(out_dir, "tables", "scalability_benchmark.csv"), df)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
