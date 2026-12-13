"""Canonical MotifLens training and fixed-width 48-channel ablation.
Implements the exact architecture in Section 4.3 (Equations 5-8) and Section 7 (Equation 9):
  - 2-layer directed message-passing encoder (DirSAGELayer, LayerNorm, fanouts (10,5) per direction)
    consuming clean account features + 6 graph-wide rule channels [x_u; m_r * phi_rule(u)]
  - Zero-initialized target-level low-rank ReZero motif residual consuming the 42 active polarity-valid
    LLM Motif channels + 4 polarity-by-direction log-sums (46 dims -> 16 -> 64, GELU, dropout 0.25/0.50,
    presence mask, weight decay 1e-2)
  - Focal loss (gamma=2), 16x positive repeat, 4:1 negative ratio capped at 4x available negatives,
    validation-F1 checkpoint and threshold selection.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import train_sampled as ts
from llm_rationale_gnn.data import (
    load_graph,
    load_evidence,
    append_node_evidence_features,
    append_typed_node_evidence_features,
)
from llm_rationale_gnn.model import (
    DirMotifLensNet,
    FastDirectedSampler,
    select_active_motif_columns,
)

MOTIFS = [
    "rapid_fanout_after_inflow",
    "mule_collector",
    "scatter_gather_laundering",
    "pass_through_relay",
    "peeling_chain_like",
    "victim_drain_then_cashout",
    "service_like_false_positive",
]


def mask_active48_blocks(x_rule: torch.Tensor, x_llm: torch.Tensor, keep: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-width Equation (9) block masks (m_r, m_l) in {(0,0), (1,0), (0,1), (1,1)}."""
    keep = keep.lower()
    if keep not in ("none", "rule", "llm", "all"):
        raise ValueError(f"Unsupported keep mask: {keep}")
    xr = x_rule.clone() if keep in ("rule", "all") else torch.zeros_like(x_rule)
    xl = x_llm.clone() if keep in ("llm", "all") else torch.zeros_like(x_llm)
    return xr, xl


def build_48_channel_features(data, rule_csv: pathlib.Path | None, llm_csv: pathlib.Path | None):
    base_dim = int(data.x.size(1))
    num_nodes = int(data.num_nodes)
    if rule_csv is not None and rule_csv.exists():
        edge_scores, _ = load_evidence(rule_csv, int(data.num_edges))
        d1 = append_node_evidence_features(data.clone(), edge_scores)
        x_rule = d1.x[:, base_dim : base_dim + 6].float().clone()
    else:
        x_rule = torch.zeros((num_nodes, 6), dtype=torch.float32)

    if llm_csv is not None and llm_csv.exists():
        d2, names, _ = append_typed_node_evidence_features(data.clone(), llm_csv, MOTIFS, ("support", "counter"))
        keep_cols = select_active_motif_columns(names)
        x_llm = d2.x[:, base_dim:][:, keep_cols].float().clone()
    else:
        x_llm = torch.zeros((num_nodes, 42), dtype=torch.float32)

    return data.x.float().clone(), x_rule, x_llm


@torch.no_grad()
def predict_dir(model, sampler: FastDirectedSampler, x_cpu: torch.Tensor, node_idx: np.ndarray, batch_size: int, device, eval_seed: int):
    model.eval()
    orig_rng = sampler.rng
    sampler.rng = np.random.default_rng(eval_seed)
    outs = []
    try:
        for seeds in ts.iter_batches(node_idx, batch_size, shuffle=False, rng=sampler.rng):
            nodes, ei_in, ei_out, seed_local = sampler.sample(seeds)
            x_sub = x_cpu[torch.as_tensor(nodes, dtype=torch.long)].to(device)
            logits = model(
                x_sub,
                ei_in.to(device),
                ei_out.to(device),
                torch.as_tensor(seed_local, dtype=torch.long, device=device),
            )
            outs.append(logits.cpu().numpy())
    finally:
        sampler.rng = orig_rng
    return np.concatenate(outs, axis=0)


def train_motiflens(
    x_base: torch.Tensor,
    x_rule: torch.Tensor,
    x_llm: torch.Tensor,
    sampler: FastDirectedSampler,
    y_t: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int = 42,
    keep: str = "all",
    epochs: int = 120,
    patience: int = 40,
    hidden: int = 64,
    dropout: float = 0.30,
    lr: float = 1e-3,
    batch_size: int = 4096,
    eval_batch_size: int = 8192,
    device: torch.device = torch.device("cpu"),
):
    x_r, x_l = mask_active48_blocks(x_rule, x_llm, keep)
    x_cpu = torch.cat([x_base, x_r, x_l], dim=1)

    ts.set_seed(seed)
    sampler.rng = np.random.default_rng(seed)
    model = DirMotifLensNet(int(x_base.size(1)), 6, 42, hidden=hidden, dropout=dropout).to(device)
    llm_params = [p for n, p in model.named_parameters() if n.startswith("llm_")]
    base_params = [p for n, p in model.named_parameters() if not n.startswith("llm_")]
    opt = torch.optim.AdamW([
        {"params": base_params, "lr": lr, "weight_decay": 1e-4},
        {"params": llm_params, "lr": lr, "weight_decay": 1e-2},
    ])
    ones_w = torch.ones(2, device=device)
    rng = np.random.default_rng(seed)
    pos_idx = train_idx[y_t[train_idx].numpy() == 1]
    neg_idx = train_idx[y_t[train_idx].numpy() == 0]

    best_val_f1, best_thr, best_state, best_epoch = -1.0, 0.5, None, 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        rep_pos = np.repeat(pos_idx, 16)
        n_neg = min(len(neg_idx) * 4, int(len(rep_pos) * 4.0))
        s_neg = rng.choice(neg_idx, size=n_neg, replace=(n_neg > len(neg_idx)))
        epoch_nodes = np.concatenate([rep_pos, s_neg])
        rng.shuffle(epoch_nodes)

        for seeds_b in ts.iter_batches(epoch_nodes, batch_size, shuffle=True, rng=rng):
            nodes, ei_in, ei_out, seed_local = sampler.sample(seeds_b)
            x_sub = x_cpu[torch.as_tensor(nodes, dtype=torch.long)].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(
                x_sub,
                ei_in.to(device),
                ei_out.to(device),
                torch.as_tensor(seed_local, dtype=torch.long, device=device),
            )
            yb = y_t[torch.as_tensor(seeds_b, dtype=torch.long)].to(device)
            loss = ts.classification_loss(logits, yb, ones_w, "focal", 2.0, 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val_logits = predict_dir(model, sampler, x_cpu, val_idx, eval_batch_size, device, seed + 1000003)
        thr, info = ts.best_f1_threshold_np(y_t[val_idx].numpy(), val_logits)
        if float(info["f1"]) > best_val_f1:
            best_val_f1, best_thr, best_epoch = float(info["f1"]), float(thr), epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_logits = predict_dir(model, sampler, x_cpu, test_idx, eval_batch_size, device, seed + 1000003)
    met = ts.metrics_np(y_t[test_idx].numpy(), test_logits, best_thr)
    metrics = {
        "variant": keep,
        "seed": seed,
        "f1": float(met["f1"]),
        "ap": float(met["ap"]),
        "val_f1": float(best_val_f1),
        "best_thr": float(best_thr),
        "best_epoch": int(best_epoch),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return model, best_state, x_cpu, metrics


def main():
    ap = argparse.ArgumentParser(description="Train MotifLens (48-channel directed GNN + target motif residual).")
    ap.add_argument("--data", type=pathlib.Path, required=True, help="Processed dataset directory")
    ap.add_argument("--rule-evidence", type=pathlib.Path, default=None, help="Rule evidence CSV")
    ap.add_argument("--llm-evidence", type=pathlib.Path, default=None, help="Zero-repair LLM Motif evidence CSV")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output directory")
    ap.add_argument("--keep", choices=["none", "rule", "llm", "all"], default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.30)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-checkpoint", action="store_true")
    args = ap.parse_args()

    for branch in ("rule", "llm"):
        path = getattr(args, branch + "_evidence")
        if path is None and args.keep in (branch, "all"):
            ap.error(f"--{branch}-evidence is required with --keep {args.keep}")
        if path is not None and not path.is_file():
            ap.error(f"Cannot read --{branch}-evidence at {path}")

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    loaded = load_graph(str(args.data), build_edge_attr=False, seed=args.seed, use_split_column=False)
    data = loaded.data
    sampler = FastDirectedSampler(data.edge_index, int(data.num_nodes), (10, 5), args.seed)
    x_base, x_rule, x_llm = build_48_channel_features(data, args.rule_evidence, args.llm_evidence)
    y_t = data.y.long()
    tr = np.flatnonzero(data.train_mask.numpy())
    va = np.flatnonzero(data.val_mask.numpy())
    te = np.flatnonzero(data.test_mask.numpy())

    _, best_state, _, metrics = train_motiflens(
        x_base, x_rule, x_llm, sampler, y_t, tr, va, te,
        seed=args.seed, keep=args.keep, epochs=args.epochs, patience=args.patience,
        hidden=args.hidden, dropout=args.dropout, device=device,
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.save_checkpoint:
        torch.save({"state_dict": best_state, **metrics}, args.out / "checkpoint.pt")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
