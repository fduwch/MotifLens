from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.sparse import csr_matrix
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GraphSAGE, GCNConv

ACTIVE_MOTIF_POLARITY_PAIRS: tuple[tuple[str, str], ...] = (
    ("rapid_fanout_after_inflow", "support"),
    ("mule_collector", "support"),
    ("scatter_gather_laundering", "support"),
    ("pass_through_relay", "support"),
    ("peeling_chain_like", "support"),
    ("victim_drain_then_cashout", "support"),
    ("service_like_false_positive", "counter"),
)


def select_active_motif_columns(feature_names: Sequence[str]) -> list[int]:
    """Select the 42 polarity-valid LLM Motif channels (6 support + 1 counter x 2 directions x 3 stats)."""
    cols = [
        idx
        for idx, name in enumerate(feature_names)
        if any((motif in name and pol in name) for motif, pol in ACTIVE_MOTIF_POLARITY_PAIRS)
    ]
    if len(cols) != 42:
        raise ValueError(f"Expected 42 active motif channels, got {len(cols)}")
    return cols


class FastDirectedSampler:
    """Vectorized 2-hop directed CSR neighborhood sampler separating incoming (w->u) and outgoing (u->w) edges."""

    def __init__(self, edge_index: torch.Tensor, num_nodes: int, fanouts: Sequence[int] = (10, 5), seed: int = 42) -> None:
        src = edge_index[0].detach().cpu().numpy().astype(np.int32, copy=False)
        dst = edge_index[1].detach().cpu().numpy().astype(np.int32, copy=False)
        keep = src != dst
        src, dst = src[keep], dst[keep]

        in_mat = csr_matrix((np.ones(len(src), dtype=np.uint8), (dst, src)), shape=(num_nodes, num_nodes), dtype=np.uint8)
        in_mat.sum_duplicates()
        self.in_ptr = in_mat.indptr.astype(np.int64, copy=False)
        self.in_nbr = in_mat.indices.astype(np.int64, copy=False)
        self.in_deg = self.in_ptr[1:] - self.in_ptr[:-1]

        out_mat = csr_matrix((np.ones(len(src), dtype=np.uint8), (src, dst)), shape=(num_nodes, num_nodes), dtype=np.uint8)
        out_mat.sum_duplicates()
        self.out_ptr = out_mat.indptr.astype(np.int64, copy=False)
        self.out_nbr = out_mat.indices.astype(np.int64, copy=False)
        self.out_deg = self.out_ptr[1:] - self.out_ptr[:-1]

        self.fanouts = tuple(int(f) for f in fanouts)
        self.rng = np.random.default_rng(seed)

    def _expand_dir(self, frontier: np.ndarray, ptr: np.ndarray, nbr: np.ndarray, deg_arr: np.ndarray, fanout: int):
        degs = deg_arr[frontier]
        nz = degs > 0
        if not np.any(nz):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        f = frontier[nz]
        d = degs[nz]
        starts = ptr[f]
        small = d <= fanout
        n_parts, f_parts = [], []
        if np.any(small):
            fs, ds, ss = f[small], d[small], starts[small]
            total = int(ds.sum())
            offsets = np.repeat(ss, ds) + (np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(ds) - ds, ds))
            n_parts.append(nbr[offsets])
            f_parts.append(np.repeat(fs, ds))
        if np.any(~small):
            fl, dl, sl = f[~small], d[~small], starts[~small]
            r = (self.rng.random((len(fl), fanout)) * dl[:, None]).astype(np.int64)
            offsets = sl[:, None] + r
            n_parts.append(nbr[offsets.ravel()])
            f_parts.append(np.repeat(fl, fanout))
        return np.concatenate(n_parts), np.concatenate(f_parts)

    def sample(self, seeds: np.ndarray):
        seeds = np.asarray(seeds, dtype=np.int64)
        frontier = np.unique(seeds)
        all_parts = [frontier]
        expanded = np.empty(0, dtype=np.int64)
        in_s, in_d, out_s, out_d = [], [], [], []
        for fanout in self.fanouts:
            expanded = np.union1d(expanded, frontier)
            ni, fi = self._expand_dir(frontier, self.in_ptr, self.in_nbr, self.in_deg, fanout)
            no, fo = self._expand_dir(frontier, self.out_ptr, self.out_nbr, self.out_deg, fanout)
            nxt = []
            if len(ni):
                in_s.append(ni)
                in_d.append(fi)
                nxt.append(ni)
            if len(no):
                out_s.append(no)
                out_d.append(fo)
                nxt.append(no)
            if not nxt:
                break
            frontier = np.setdiff1d(np.unique(np.concatenate(nxt)), expanded, assume_unique=True)
            if len(frontier) == 0:
                break
            all_parts.append(frontier)

        nodes = np.unique(np.concatenate(all_parts))
        if in_s:
            ei_in = torch.tensor(
                np.vstack([np.searchsorted(nodes, np.concatenate(in_s)), np.searchsorted(nodes, np.concatenate(in_d))]),
                dtype=torch.long,
            )
        else:
            ei_in = torch.empty((2, 0), dtype=torch.long)
        if out_s:
            ei_out = torch.tensor(
                np.vstack([np.searchsorted(nodes, np.concatenate(out_s)), np.searchsorted(nodes, np.concatenate(out_d))]),
                dtype=torch.long,
            )
        else:
            ei_out = torch.empty((2, 0), dtype=torch.long)
        seed_local = np.searchsorted(nodes, seeds)
        return nodes, ei_in, ei_out, seed_local


class DirSAGELayer(nn.Module):
    """Directed mean-aggregator message-passing layer: ReLU(LayerNorm(W_self h + W_in mean(N_in) + W_out mean(N_out)))."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.30) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_in = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_out = nn.Linear(in_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = dropout

    @staticmethod
    def _mean_agg(x: torch.Tensor, ei: torch.Tensor, num_nodes: int) -> torch.Tensor:
        if ei.numel() == 0:
            return torch.zeros_like(x)
        src, dst = ei[0], ei[1]
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, x[src])
        deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones(src.size(0), device=x.device, dtype=x.dtype))
        return agg / deg.clamp_min(1.0).unsqueeze(-1)

    def forward(self, x: torch.Tensor, ei_in: torch.Tensor, ei_out: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        h_in = self._mean_agg(x, ei_in, n)
        h_out = self._mean_agg(x, ei_out, n)
        h = self.lin_self(x) + self.lin_in(h_in) + self.lin_out(h_out)
        h = F.relu(self.norm(h))
        return F.dropout(h, p=self.dropout, training=self.training)


class DirMotifLensNet(nn.Module):
    """MotifLens classifier: 2-layer directed GNN on [x_base; phi_rule(6)] + zero-initialized target-level motif residual on phi_LLM(42)."""

    def __init__(
        self,
        base_dim: int,
        rule_dim: int = 6,
        llm_dim: int = 42,
        hidden: int = 64,
        num_classes: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if llm_dim != 42:
            raise ValueError(f"DirMotifLensNet expects 42 active LLM motif channels, got {llm_dim}")
        self.base_dim = base_dim
        self.rule_dim = rule_dim
        self.llm_dim = llm_dim
        self.layer1 = DirSAGELayer(base_dim + rule_dim, hidden, dropout=dropout)
        self.layer2 = DirSAGELayer(hidden, hidden, dropout=dropout)

        # Target-level low-rank ReZero motif residual (42 active channels + 4 polarity/direction summaries = 46 dims)
        self.llm_in = nn.Linear(llm_dim + 4, 16, bias=False)
        self.llm_out = nn.Linear(16, hidden, bias=False)
        self.llm_alpha = nn.Parameter(torch.zeros(hidden))
        self.classifier = nn.Linear(hidden, num_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, ei_in: torch.Tensor, ei_out: torch.Tensor, seed_local: torch.Tensor) -> torch.Tensor:
        x_gr = x[:, : self.base_dim + self.rule_dim]
        h = self.layer1(x_gr, ei_in, ei_out)
        h = self.layer2(h, ei_in, ei_out)
        h_seeds = h[seed_local]

        x_llm = x[seed_local, self.base_dim + self.rule_dim : self.base_dim + self.rule_dim + self.llm_dim]
        has_llm = (x_llm.abs().sum(dim=-1, keepdim=True) > 0).float()
        # 42 active channels = 6 aggregation blocks (in_sum, out_sum, in_cnt, out_cnt, in_max, out_max) x 7 motifs (0..5 support, 6 counter)
        b = x_llm.view(-1, 6, 7)
        sup_in = torch.log1p(torch.clamp_min(b[:, 0, :6].sum(dim=-1, keepdim=True), 0.0))
        sup_out = torch.log1p(torch.clamp_min(b[:, 1, :6].sum(dim=-1, keepdim=True), 0.0))
        cnt_in = torch.log1p(torch.clamp_min(b[:, 0, 6:7], 0.0))
        cnt_out = torch.log1p(torch.clamp_min(b[:, 1, 6:7], 0.0))
        x_llm_aug = torch.cat([x_llm, sup_in, sup_out, cnt_in, cnt_out], dim=-1)
        x_llm_aug = F.dropout(x_llm_aug, p=0.25, training=self.training)

        hl = F.gelu(self.llm_in(x_llm_aug)) * has_llm
        hl = F.dropout(hl, p=0.50, training=self.training)
        h_llm = self.llm_out(hl) * has_llm
        h_final = h_seeds + torch.tanh(self.llm_alpha) * h_llm
        return self.classifier(h_final)


class RationaleGAT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_channels: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.30,
        edge_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(
            GATConv(
                in_channels,
                hidden_channels,
                heads=heads,
                dropout=dropout,
                edge_dim=edge_dim,
                add_self_loops=False,
                concat=True,
            )
        )
        for _ in range(layers - 1):
            self.convs.append(
                GATConv(
                    hidden_channels * heads,
                    hidden_channels,
                    heads=heads,
                    dropout=dropout,
                    edge_dim=edge_dim,
                    add_self_loops=False,
                    concat=True,
                )
            )
        self.classifier = nn.Linear(hidden_channels * heads, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None, return_attention: bool = False):
        last_alpha = None
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            if return_attention:
                x, (_, alpha) = conv(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
                last_alpha = alpha
            else:
                x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.classifier(x)
        if return_attention:
            return logits, last_alpha
        return logits


class BaselineGCN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, hidden_channels: int = 128, layers: int = 2, dropout: float = 0.30) -> None:
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None, return_attention: bool = False):
        del edge_attr
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(conv(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.classifier(x)
        if return_attention:
            return logits, None
        return logits


class BaselineSAGE(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, hidden_channels: int = 128, layers: int = 2, dropout: float = 0.30) -> None:
        super().__init__()
        self.dropout = dropout
        self.encoder = GraphSAGE(in_channels, hidden_channels, num_layers=layers, out_channels=hidden_channels, dropout=dropout)
        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None, return_attention: bool = False):
        del edge_attr
        x = self.encoder(x, edge_index)
        logits = self.classifier(x)
        if return_attention:
            return logits, None
        return logits


class EvidenceGatedSAGE(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        evidence_start: int,
        evidence_dim: int,
        hidden_channels: int = 128,
        layers: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if evidence_start <= 0:
            raise ValueError("evidence_start must split base and evidence features.")
        if evidence_dim <= 0:
            raise ValueError("evidence_dim must be positive for EvidenceGatedSAGE.")
        if evidence_start + evidence_dim > in_channels:
            raise ValueError("evidence feature slice exceeds input dimension.")

        self.dropout = dropout
        self.evidence_start = evidence_start
        self.evidence_dim = evidence_dim
        self.base_encoder = GraphSAGE(evidence_start, hidden_channels, num_layers=layers, out_channels=hidden_channels, dropout=dropout)
        self.evidence_encoder = nn.Sequential(
            nn.Linear(evidence_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.Sigmoid(),
        )
        self.classifier = nn.Linear(hidden_channels, num_classes)
        self.last_gate: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None, return_attention: bool = False):
        del edge_attr
        x_base = x[:, : self.evidence_start]
        x_evidence = x[:, self.evidence_start : self.evidence_start + self.evidence_dim]
        h_base = self.base_encoder(x_base, edge_index)
        h_evidence = self.evidence_encoder(x_evidence)
        gate = self.gate(torch.cat([h_base, h_evidence], dim=-1))
        self.last_gate = gate.detach()
        h = h_base + gate * h_evidence
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.classifier(h)
        if return_attention:
            return logits, gate.mean(dim=1)
        return logits


def scatter_sum(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    out = torch.zeros(size, dtype=values.dtype, device=values.device)
    out.scatter_add_(0, index, values)
    return out


def edge_rationale_kl_loss(alpha: Optional[torch.Tensor], edge_index: torch.Tensor, evidence_score: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if alpha is None:
        return torch.tensor(0.0, device=edge_index.device)
    if alpha.dim() == 2:
        attention = alpha.mean(dim=1)
    else:
        attention = alpha

    score = evidence_score.to(edge_index.device).float().clamp(0.0, 1.0)
    dst = edge_index[1]
    score_sum = scatter_sum(score, dst, num_nodes)
    valid_edge = score_sum[dst] > 0
    if valid_edge.sum() == 0:
        return torch.tensor(0.0, device=edge_index.device)

    target = score[valid_edge] / (score_sum[dst[valid_edge]] + 1e-12)
    pred = attention[valid_edge].clamp_min(1e-12)
    loss = -(target * torch.log(pred)).sum()
    valid_nodes = (score_sum > 0).sum().clamp_min(1)
    return loss / valid_nodes


def build_model(
    name: str,
    in_channels: int,
    num_classes: int,
    hidden_channels: int,
    layers: int,
    heads: int,
    dropout: float,
    edge_dim: Optional[int],
    evidence_start: Optional[int] = None,
    evidence_dim: Optional[int] = None,
):
    name = name.lower()
    if name in ("motiflens", "dir_motiflens"):
        base_dim = evidence_start if evidence_start is not None else in_channels - 48
        return DirMotifLensNet(base_dim=base_dim, rule_dim=6, llm_dim=42, hidden=hidden_channels, num_classes=num_classes, dropout=dropout)
    if name == "rationale_gat":
        return RationaleGAT(in_channels, num_classes, hidden_channels, layers, heads, dropout, edge_dim)
    if name == "gcn":
        return BaselineGCN(in_channels, num_classes, hidden_channels, layers, dropout)
    if name == "sage":
        return BaselineSAGE(in_channels, num_classes, hidden_channels, layers, dropout)
    if name == "evidence_gated_sage":
        if evidence_start is None or evidence_dim is None:
            raise ValueError("evidence_gated_sage requires evidence_start and evidence_dim.")
        return EvidenceGatedSAGE(in_channels, num_classes, evidence_start, evidence_dim, hidden_channels, layers, dropout)
    raise ValueError(f"Unknown model: {name}")
