from __future__ import annotations
from typing import List, Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

class HeteroEmbed(nn.Module):
    def __init__(self, n_cont: int, cat_cardinality: List[int], vocab_size: int, d_model: int, dropout: float):
        super().__init__()
        self.n_cont = n_cont
        self.n_cat = len(cat_cardinality)
        self.d_model = d_model

        self.cont_proj = nn.Linear(n_cont, d_model)

        self.cat_embs = nn.ModuleList([nn.Embedding(int(card), d_model) for card in cat_cardinality])

        # codes: embedding bag over variable-length code lists
        self.code_emb = nn.Embedding(int(vocab_size) + 1, d_model, padding_idx=int(vocab_size))
        self.code_padding_id = int(vocab_size)

        self.age_emb = nn.Embedding(200, d_model)
        self.sex_emb = nn.Embedding(3, d_model)

        self.mix = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor, age: torch.Tensor, sex: torch.Tensor, codes: List[List[List[int]]]) -> torch.Tensor:
        # x_cont: [B,T,C], x_cat: [B,T,K], age: [B,T], sex: [B]
        B, T, _ = x_cont.shape
        z = self.cont_proj(x_cont)  # [B,T,d]

        # categorical sum
        for j, emb in enumerate(self.cat_embs):
            z = z + emb(x_cat[:, :, j])

        # age and sex
        z = z + self.age_emb(torch.clamp(age, 0, 199))
        z = z + self.sex_emb(torch.clamp(sex, 0, 2)).unsqueeze(1)

        # code embedding bag: mean pooling for each (B,T)
        code_vec = torch.zeros(B, T, self.d_model, device=x_cont.device, dtype=z.dtype)
        for b in range(B):
            for t in range(T):
                ids = codes[b][t]
                if len(ids) == 0:
                    ids = [self.code_padding_id]
                ids_t = torch.tensor(ids, device=x_cont.device, dtype=torch.long)
                v = self.code_emb(ids_t).mean(dim=0)
                code_vec[b, t] = v
        z = z + code_vec

        return self.mix(z)

class MultiTaskSeqModel(nn.Module):
    def __init__(self, n_cont: int, cat_cardinality: List[int], vocab_size: int, n_tasks: int,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.1, max_T: int = 2048):
        super().__init__()
        self.embed = HeteroEmbed(n_cont, cat_cardinality, vocab_size, d_model, dropout)

        self.pos_emb = nn.Embedding(max_T, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=4*d_model,
                                               dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        self.head = nn.Linear(d_model, n_tasks)

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor, age: torch.Tensor, sex: torch.Tensor,
                codes: List[List[List[int]]], attn_mask: torch.Tensor) -> torch.Tensor:
        # attn_mask: [B,T] bool where True is valid
        B, T, _ = x_cont.shape
        z = self.embed(x_cont, x_cat, age, sex, codes)
        pos = self.pos_emb(torch.arange(T, device=x_cont.device)).unsqueeze(0).expand(B, T, -1)
        z = z + pos

        # transformer uses src_key_padding_mask where True means pad, so invert
        pad_mask = ~attn_mask
        h = self.encoder(z, src_key_padding_mask=pad_mask)
        h = self.norm(h)
        logits = self.head(h)  # [B,T,M]
        return logits
