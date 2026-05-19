from __future__ import annotations
import argparse, os
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.io import ensure_dir, save_json, load_json
from src.data.dataset import LongitudinalDataset, collate_batch
from src.models.model import MultiTaskSeqModel
from src.train.trainer import Trainer
from src.eval.evaluator import Evaluator

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_name = cfg["run_name"]
    base_out = os.path.join("results", run_name)
    ensure_dir(base_out)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # choose horizon key for training (use first horizon)
    ds_cfg = cfg["dataset"]
    horizons_days = ds_cfg["horizons_days"]
    delta = int(ds_cfg["delta_days"])
    H = max(1, int(horizons_days[0] // delta))
    horizon_key = f"H{H}"

    processed_dir = ds_cfg["processed_dir"]
    meta = load_json(os.path.join(processed_dir, "meta.json"))

    # split by time using evaluator window; but dataset includes full sequences
    train_set = LongitudinalDataset(processed_dir, horizon_key=horizon_key)
    val_set = LongitudinalDataset(processed_dir, horizon_key=horizon_key)

    train_loader = DataLoader(train_set, batch_size=int(cfg["train"]["batch_size"]), shuffle=True,
                              num_workers=0, collate_fn=collate_batch)
    val_loader = DataLoader(val_set, batch_size=int(cfg["train"]["batch_size"]), shuffle=False,
                            num_workers=0, collate_fn=collate_batch)

    all_metrics = []
    ckpts = []

    for r in range(args.runs):
        seed = int(cfg["seed"]) + r
        set_seed(seed)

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

        out_dir = os.path.join(base_out, f"run_{r+1}")
        trainer = Trainer(cfg, device=device)
        best_ckpt = trainer.train_one_run(model, train_loader, val_loader, meta, out_dir=out_dir)
        ckpts.append(best_ckpt)

        # evaluate best on test window
        state = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(state["model"])
        evaluator = Evaluator(meta=meta, device=device)
        test_metrics = evaluator.evaluate(model, val_loader, split_name="test")
        test_metrics["seed"] = seed
        all_metrics.append(test_metrics)

    # aggregate mean±std for proposed method
    keys = ["auroc_macro", "auprc_macro", "c_index"]
    agg = {}
    for k in keys:
        vals = np.array([m.get(k, np.nan) for m in all_metrics], dtype=float)
        agg[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=0))}

    save_json(os.path.join(base_out, "summary.json"), {"runs": all_metrics, "aggregate": agg, "ckpts": ckpts})
    print("Saved results to", base_out)
    print("Aggregate:", agg)

if __name__ == "__main__":
    main()
