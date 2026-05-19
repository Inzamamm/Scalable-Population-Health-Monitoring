from __future__ import annotations
from typing import Dict, Any, List, Tuple
import json
import numpy as np
import torch
from torch.utils.data import Dataset

def _load_codes_jsonl(path: str) -> List[List[List[int]]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out

class LongitudinalDataset(Dataset):
    def __init__(self, processed_dir: str, horizon_key: str = "H1"):
        meta = json.load(open(f"{processed_dir}/meta.json", "r", encoding="utf-8"))
        self.meta = meta
        self.X_cont = np.load(f"{processed_dir}/X_cont.npy")
        self.X_cat = np.load(f"{processed_dir}/X_cat.npy")
        self.age = np.load(f"{processed_dir}/age.npy")
        self.sex = np.load(f"{processed_dir}/sex.npy")
        self.codes = _load_codes_jsonl(f"{processed_dir}/X_codes.jsonl")
        self.Y = np.load(f"{processed_dir}/Y_{horizon_key}.npy")
        self.N, self.T, _ = self.X_cont.shape

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "x_cont": torch.tensor(self.X_cont[idx], dtype=torch.float32),   # [T, C]
            "x_cat": torch.tensor(self.X_cat[idx], dtype=torch.long),        # [T, K]
            "x_codes": self.codes[idx],                                      # list length T; each is list[int]
            "age": torch.tensor(self.age[idx], dtype=torch.long),            # [T]
            "sex": torch.tensor(int(self.sex[idx]), dtype=torch.long),       # []
            "y": torch.tensor(self.Y[idx], dtype=torch.float32),             # [T, M]
            "valid_T": torch.tensor(int(self.T), dtype=torch.long),
        }

def collate_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    # all same T in this scaffold; for real data you would pad
    x_cont = torch.stack([b["x_cont"] for b in batch], dim=0)   # [B,T,C]
    x_cat = torch.stack([b["x_cat"] for b in batch], dim=0)     # [B,T,K]
    age = torch.stack([b["age"] for b in batch], dim=0)         # [B,T]
    sex = torch.stack([b["sex"] for b in batch], dim=0)         # [B]
    y = torch.stack([b["y"] for b in batch], dim=0)             # [B,T,M]
    codes = [b["x_codes"] for b in batch]                       # list of B; each list[T][codes]
    # attention mask: all valid
    attn_mask = torch.ones(x_cont.shape[0], x_cont.shape[1], dtype=torch.bool)
    return {"x_cont": x_cont, "x_cat": x_cat, "age": age, "sex": sex, "codes": codes, "y": y, "attn_mask": attn_mask}
