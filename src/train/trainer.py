from __future__ import annotations
from typing import Dict, Any, Tuple
import os, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import compute_task_pos_weight, multitask_bce_loss
from ..eval.evaluator import Evaluator
from ..utils.io import ensure_dir, save_json

class Trainer:
    def __init__(self, cfg: Dict[str, Any], device: torch.device):
        self.cfg = cfg
        self.device = device

    def train_one_run(self, model, train_loader: DataLoader, val_loader: DataLoader, meta: Dict[str, Any], out_dir: str) -> str:
        ensure_dir(out_dir)
        tr_cfg = self.cfg["train"]
        lr = float(tr_cfg["lr"])
        wd = float(tr_cfg["weight_decay"])
        epochs = int(tr_cfg["epochs"])
        grad_clip = float(tr_cfg["grad_clip"])
        patience = int(tr_cfg["early_stop_patience"])
        pos_clip = float(tr_cfg.get("pos_weight_clip", 20.0))

        optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        evaluator = Evaluator(meta=meta, device=self.device)

        best = -1e9
        bad = 0
        best_path = os.path.join(out_dir, "best.pt")

        history = {"train_loss": [], "val_auroc_macro": []}

        for ep in range(1, epochs + 1):
            model.train()
            losses = []
            pbar = tqdm(train_loader, desc=f"epoch {ep}/{epochs}", leave=False)
            for batch in pbar:
                for k in ["x_cont", "x_cat", "age", "sex", "y", "attn_mask"]:
                    batch[k] = batch[k].to(self.device)
                logits = model(batch["x_cont"], batch["x_cat"], batch["age"], batch["sex"], batch["codes"], batch["attn_mask"])

                with torch.no_grad():
                    pos_w = compute_task_pos_weight(batch["y"], batch["attn_mask"], clip=pos_clip).to(self.device)
                loss = multitask_bce_loss(logits, batch["y"], batch["attn_mask"], pos_weight=pos_w)

                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optim.step()

                losses.append(float(loss.item()))
                pbar.set_postfix(loss=np.mean(losses[-50:]))

            train_loss = float(np.mean(losses)) if losses else float("nan")
            history["train_loss"].append(train_loss)

            # validation
            model.eval()
            with torch.no_grad():
                metrics = evaluator.evaluate(model, val_loader, split_name="val")
            val_score = float(metrics["auroc_macro"])
            history["val_auroc_macro"].append(val_score)

            if val_score > best:
                best = val_score
                bad = 0
                torch.save({"model": model.state_dict(), "cfg": self.cfg, "meta": meta}, best_path)
            else:
                bad += 1
                if bad >= patience:
                    break

        save_json(os.path.join(out_dir, "history.json"), history)
        return best_path
