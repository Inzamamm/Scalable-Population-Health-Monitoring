from __future__ import annotations
from typing import Dict, Any
import numpy as np
import torch
from torch.utils.data import DataLoader
from .metrics import compute_population_metrics, c_index_pairwise

class Evaluator:
    def __init__(self, meta: Dict[str, Any], device: torch.device):
        self.meta = meta
        self.device = device

    def _split_window(self, split_name: str) -> slice:
        sp = self.meta["split"]
        if split_name == "train":
            return slice(0, int(sp["train_T"]))
        if split_name == "val":
            return slice(int(sp["train_T"]), int(sp["val_T"]))
        return slice(int(sp["val_T"]), int(sp["test_T"]))

    def evaluate(self, model, loader: DataLoader, split_name: str = "test") -> Dict[str, Any]:
        w = self._split_window(split_name)
        all_probs = []
        all_true = []
        all_time = []
        all_event = []
        # for c-index: approximate time-to-event using first positive within window
        for batch in loader:
            for k in ["x_cont", "x_cat", "age", "sex", "y", "attn_mask"]:
                batch[k] = batch[k].to(self.device)
            logits = model(batch["x_cont"], batch["x_cat"], batch["age"], batch["sex"], batch["codes"], batch["attn_mask"])
            prob = torch.sigmoid(logits).detach().cpu().numpy()  # [B,T,M]
            y = batch["y"].detach().cpu().numpy()                # [B,T,M]
            prob_w = prob[:, w, :].reshape(prob.shape[0], -1, prob.shape[2]).mean(axis=1)  # [B,M]
            y_w = y[:, w, :].reshape(y.shape[0], -1, y.shape[2]).max(axis=1)               # [B,M]
            all_probs.append(prob_w)
            all_true.append(y_w)

            # pseudo survival from mortality task if exists
            tasks = self.meta["tasks"]
            if "mortality" in tasks:
                m = tasks.index("mortality")
                # first positive index in window, else censored at end
                y_seq = y[:, :, m]
                times = np.full((y_seq.shape[0],), fill_value=(w.stop if w.stop is not None else y_seq.shape[1]), dtype=np.float32)
                events = np.zeros((y_seq.shape[0],), dtype=np.int32)
                for i in range(y_seq.shape[0]):
                    idxs = np.where(y_seq[i, w] > 0.5)[0]
                    if len(idxs) > 0:
                        times[i] = float((w.start or 0) + int(idxs[0]) + 1)
                        events[i] = 1
                all_time.append(times)
                all_event.append(events)

        y_prob = np.concatenate(all_probs, axis=0)
        y_true = np.concatenate(all_true, axis=0)

        pop = compute_population_metrics(y_true, y_prob)

        out = dict(pop)
        if len(all_time) > 0:
            time = np.concatenate(all_time, axis=0)
            event = np.concatenate(all_event, axis=0)
            # risk score = mortality probability
            risk = y_prob[:, self.meta["tasks"].index("mortality")]
            out["c_index"] = c_index_pairwise(risk=risk, time=time, event=event)
        else:
            out["c_index"] = float("nan")
        return out
