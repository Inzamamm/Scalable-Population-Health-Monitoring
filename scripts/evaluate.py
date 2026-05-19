from __future__ import annotations
import argparse, os
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.utils.io import ensure_dir, save_csv, load_json
from src.data.dataset import LongitudinalDataset, collate_batch
from src.models.model import MultiTaskSeqModel
from src.eval.evaluator import Evaluator
from src.eval.subgroup import subgroup_slices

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

    evaluator = Evaluator(meta=meta, device=device)
    test_metrics = evaluator.evaluate(model, loader, split_name="test")

    out_dir = os.path.join("results", cfg["run_name"])
    ensure_dir(out_dir)
    save_json_path = os.path.join(out_dir, "eval_test.json")
    from src.utils.io import save_json
    save_json(save_json_path, test_metrics)

    # subgroup metrics (simple): use last age, sex
    sub_cfg = cfg.get("eval", {}).get("subgroup", {"enabled": False})
    if sub_cfg.get("enabled", False):
        age = np.load(os.path.join(processed_dir, "age.npy"))
        sex = np.load(os.path.join(processed_dir, "sex.npy"))
        age_last = age[:, -1]
        bins = list(sub_cfg.get("age_bins", [0, 50, 65, 120]))
        masks = subgroup_slices(age_last=age_last, sex=sex, bins=bins)

        # Get predictions and truths per person on test window
        # reuse evaluator logic for window
        w = evaluator._split_window("test")
        all_probs = []
        all_true = []
        with torch.no_grad():
            for batch in loader:
                for k in ["x_cont", "x_cat", "age", "sex", "y", "attn_mask"]:
                    batch[k] = batch[k].to(device)
                logits = model(batch["x_cont"], batch["x_cat"], batch["age"], batch["sex"], batch["codes"], batch["attn_mask"])
                prob = torch.sigmoid(logits).cpu().numpy()
                y = batch["y"].cpu().numpy()
                prob_w = prob[:, w, :].mean(axis=1)
                y_w = y[:, w, :].max(axis=1)
                all_probs.append(prob_w)
                all_true.append(y_w)
        y_prob = np.concatenate(all_probs, axis=0)
        y_true = np.concatenate(all_true, axis=0)

        from src.eval.metrics import compute_population_metrics
        rows = []
        for name, mask in masks.items():
            if mask.sum() < 50:
                continue
            m = compute_population_metrics(y_true[mask], y_prob[mask])
            rows.append({"subgroup": name, "auroc_macro": m["auroc_macro"], "auprc_macro": m["auprc_macro"]})
        df = pd.DataFrame(rows)
        ensure_dir(os.path.join(out_dir, "tables"))
        save_csv(os.path.join(out_dir, "tables", "subgroup_metrics.csv"), df)

    print("Saved:", save_json_path)

if __name__ == "__main__":
    main()
