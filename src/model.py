"""A compact pre-LN transformer encoder for chart difficulty regression.

Note: torch 2.14's nn.TransformerEncoderLayer is pathologically slow on this
machine (585 ms for a single layer forward at 16x1024, vs 54 ms for the equivalent
nn.MultiheadAttention call), so the block is written by hand around
F.scaled_dot_product_attention.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, dropout: float):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.n1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, ffn)
        self.f2 = nn.Linear(ffn, d)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        y = self.n1(x)
        q = self.q(y).view(b, t, self.h, self.dh).transpose(1, 2)
        k = self.k(y).view(b, t, self.h, self.dh).transpose(1, 2)
        v = self.v(y).view(b, t, self.h, self.dh).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.attn_dropout if self.training else 0.0
        )
        a = a.transpose(1, 2).reshape(b, t, d)
        x = x + self.dropout(self.o(a))
        y = self.n2(x)
        return x + self.dropout(self.f2(F.gelu(self.f1(y))))


class ChartTransformer(nn.Module):
    def __init__(
        self,
        d: int = 128,
        layers: int = 4,
        heads: int = 4,
        ffn: int = 512,
        dropout: float = 0.15,
        n_cont: int = 6,
        n_global: int = 8,
        n_types: int = 8,
        n_lines: int = 32,
        max_len: int = 512,
    ):
        super().__init__()
        self.d = d
        self.type_emb = nn.Embedding(n_types, d, padding_idx=0)
        self.line_emb = nn.Embedding(n_lines, d, padding_idx=0)
        self.side_emb = nn.Embedding(2, d, padding_idx=0)
        self.cont_proj = nn.Sequential(nn.Linear(n_cont, 64), nn.GELU(), nn.Linear(64, d))
        self.glob_proj = nn.Sequential(nn.Linear(n_global, 64), nn.GELU(), nn.Linear(64, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 2, d))
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d, heads, ffn, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                with torch.no_grad():
                    m.weight[0].zero_()

    def forward(
        self,
        note_type: torch.Tensor,
        cont: torch.Tensor,
        line: torch.Tensor,
        side: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """mask: [B, T] bool, True = real note."""
        b, t = note_type.shape
        h = (
            self.type_emb(note_type)
            + self.line_emb(line)
            + self.side_emb(side)
            + self.cont_proj(cont)
        )
        g = self.glob_proj(glob).unsqueeze(1)
        cls = self.cls.expand(b, 1, self.d)
        seq = torch.cat([cls, h, g], dim=1)
        seq = self.emb_dropout(seq + self.pos[:, : t + 2])

        ones = torch.ones(b, 1, dtype=torch.bool, device=mask.device)
        full_mask = torch.cat([ones, mask, ones], dim=1)
        attn_mask = full_mask[:, None, None, :]

        for blk in self.blocks:
            seq = blk(seq, attn_mask)
        return self.head(self.norm(seq[:, 0])).squeeze(-1)


class DimSlice(torch.nn.Module):
    """Adapter that trims cont/global feature columns to what a model expects.

    Checkpoints trained before the feature upgrades expect fewer columns; the new
    columns are strict additions, so slicing recovers exactly the original inputs.
    """

    def __init__(self, net, n_cont: int, n_global: int):
        super().__init__()
        self.net = net
        self.n_cont = n_cont
        self.n_global = n_global

    def forward(self, typ, cont, line, side, glob, mask):
        return self.net(typ, cont[..., : self.n_cont], line, side, glob[..., : self.n_global], mask)


class ChartTransformerV2(nn.Module):
    """Note-stream transformer with a wide branch over chart-level statistics.

    Two additions over ChartTransformer, both aimed at closing the gap to the GBDT
    baseline, which wins because it sees the whole-chart summary directly:

    1. The 81-dim aggregate (global statistics + per-note feature quantiles) is
       embedded into a few extra "stat" tokens, so attention can blend them with
       the note stream instead of squeezing them through one token.
    2. The same aggregate also feeds a small MLP whose output is concatenated with
       the CLS state before the regression head: a GBDT-like wide path that does
       not have to be re-learned by attention.
    """

    def __init__(
        self,
        d: int = 160,
        layers: int = 4,
        heads: int = 4,
        ffn: int = 640,
        dropout: float = 0.2,
        n_cont: int = 10,
        n_global: int = 41,
        n_agg: int = 81,
        n_types: int = 8,
        n_lines: int = 32,
        max_len: int = 512,
        n_stat: int = 4,
        wide: int = 128,
    ):
        super().__init__()
        self.d = d
        self.n_stat = n_stat
        self.n_agg = n_agg
        self.type_emb = nn.Embedding(n_types, d, padding_idx=0)
        self.line_emb = nn.Embedding(n_lines, d, padding_idx=0)
        self.side_emb = nn.Embedding(2, d, padding_idx=0)
        self.cont_proj = nn.Sequential(nn.Linear(n_cont, 64), nn.GELU(), nn.Linear(64, d))
        self.glob_proj = nn.Sequential(nn.Linear(n_global, 64), nn.GELU(), nn.Linear(64, d))
        self.stat_proj = nn.Linear(n_agg, n_stat * d)
        self.wide = nn.Sequential(
            nn.LayerNorm(n_agg),
            nn.Linear(n_agg, wide),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(wide, wide),
            nn.GELU(),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 2 + n_stat, d))
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d, heads, ffn, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d + wide, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, 1),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                with torch.no_grad():
                    m.weight[0].zero_()

    def forward(
        self,
        note_type: torch.Tensor,
        cont: torch.Tensor,
        line: torch.Tensor,
        side: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
        agg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """mask: [B, T] bool, True = real note; agg: [B, n_agg] standardised statistics."""
        if agg is None:
            raise ValueError("ChartTransformerV2 needs the aggregate features")
        b, t = note_type.shape
        h = (
            self.type_emb(note_type)
            + self.line_emb(line)
            + self.side_emb(side)
            + self.cont_proj(cont)
        )
        g = self.glob_proj(glob).unsqueeze(1)
        stat = self.stat_proj(agg).view(b, self.n_stat, self.d)
        cls = self.cls.expand(b, 1, self.d)
        seq = torch.cat([cls, g, h, stat], dim=1)
        seq = self.emb_dropout(seq + self.pos[:, : t + 2 + self.n_stat])

        ones = torch.ones(b, 1, dtype=torch.bool, device=mask.device)
        full_mask = torch.cat([ones, ones, mask, ones.expand(b, self.n_stat)], dim=1)
        attn_mask = full_mask[:, None, None, :]

        for blk in self.blocks:
            seq = blk(seq, attn_mask)
        pooled = torch.cat([self.norm(seq[:, 0]), self.wide(agg)], dim=1)
        return self.head(pooled).squeeze(-1)
