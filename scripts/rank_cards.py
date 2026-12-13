"""Regenerate or verify Section 8.1 average-rank cards and strict motif exports."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_rationale_gnn.data import load_graph
from llm_rationale_gnn.evidence import EvidenceConfig, rule_score_candidates
from llm_rationale_gnn.strict_evidence import native_response, validate
from scripts.generate_llm_motif_evidence import motif_messages


def degree(value):
    return "high" if value >= 100 else "medium" if value >= 10 else "low"


def delay(value):
    if not math.isfinite(value) or value < 0:
        return "none"
    if value <= 600:
        return "under_10m"
    if value <= 3600:
        return "under_1h"
    return "under_24h" if value <= 86400 else "over_24h"


def make_cards(graph, rules, compact=False):
    targets = np.flatnonzero(graph.data.y.numpy().reshape(-1) >= 0)
    # The stable last tie uses the recorded source-grouped row positions.
    # ZipZap filtered to incident candidates before assigning those positions.
    df = rules.copy()
    for col in ["timestamp_num", "amount_num"]:
        df[col] = graph.edge_frame[col].to_numpy()[df.edge_pos]
    df = df.sort_values(
        ["src_idx", "evidence_score", "timestamp_num", "amount_num", "dst_idx"],
        ascending=[True, False, True, False, True], kind="mergesort",
    ).reset_index(drop=True)
    df = df.loc[df.src_idx.isin(targets) | df.dst_idx.isin(targets)]
    if compact:
        df = df.reset_index(drop=True)
    by_src, by_dst = defaultdict(list), defaultdict(list)
    for i, s, d in zip(df.index, df.src_idx, df.dst_idx):
        by_src[s].append(i)
        by_dst[d].append(i)
    for index in targets:
        positions = list(set(by_src[index]) | set(by_dst[index]))
        edges = []
        if positions:
            ranked = df.loc[positions].sort_values(
                ["evidence_score", "timestamp_num", "amount_num", "dst_idx", "src_idx"],
                ascending=[False, True, False, True, True], kind="mergesort"
            ).head(6)
            for j, r in enumerate(ranked.itertuples()):
                edges.append(dict(
                    edge_id=f"e{j}", edge_pos=int(r.edge_pos),
                    role="outgoing" if r.src_idx == index else "incoming",
                    observation_type=r.evidence_type, observation_score=round(float(r.evidence_score), 4),
                    amount_bin="high" if r.amount_percentile >= .9 else "medium" if r.amount_percentile >= .5 else "low",
                    delay_bin=delay(r.time_since_last_inflow), src_out_degree_bin=degree(r.src_out_degree),
                    dst_in_degree_bin=degree(r.dst_in_degree), receiver_low_degree=bool(r.receiver_new_like > .5),
                    reason_codes=[x for x in r.reason_codes.split("|") if x and x != "none"],
                ))
        counts = Counter(code for edge in edges for code in edge["reason_codes"])
        yield dict(target_id=f"n{index}", target_node_idx=int(index), address=str(graph.node_ids[index]),
                   task="Choose a behavioral motif evidence type from the taxonomy. Do not predict the fraud label.",
                   observations=[f"{k}:{v}" for k, v in counts.most_common(6)], candidate_edges=edges)


def records(path):
    result = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            tid = row["target_id"]
            if tid in result or not tid:
                raise ValueError(f"Invalid target in {path}")
            result[tid] = row
    return result


def export(cards, responses, destination):
    if cards.keys() != responses.keys():
        raise ValueError("Incomplete or incompatible response set")
    counts = Counter()
    accepted = 0
    rows = []
    for tid, card in cards.items():
        try:
            obj = native_response(responses[tid]["raw_content"], tid)
        except ValueError as exc:
            counts[str(exc)] += 1
            continue
        verdict = validate(card, obj, min_confidence=.35)
        counts[verdict["reason"]] += 1
        if not verdict["accepted"]:
            continue
        accepted += 1
        item = verdict["item"]
        edges = {e["edge_id"]: e["edge_pos"] for e in card["candidate_edges"]}
        for edge in item["supporting_edge_ids"]:
            rows.append([edges[edge], card["target_node_idx"], card["address"], edge,
                         item["confidence"], item["motif_type"], "|".join(item["reason_codes"]), item["polarity"]])
    pd.DataFrame(rows, columns=["edge_pos", "target_idx", "address", "local_edge_id", "evidence_score",
                                "evidence_type", "reason_codes", "polarity"]).to_csv(destination, index=False)
    return dict(targets=len(cards), accepted=accepted, retained_rows=len(rows), reasons=counts)


def generate(cards, model_dir, destination, batch_size):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto",
        max_memory={0: "19GiB", 1: "19GiB"},
    ).eval()
    with torch.inference_mode(), destination.open("x", encoding="utf-8") as stream:
        for start in range(0, len(cards), batch_size):
            batch = cards[start:start + batch_size]
            prompts = [tokenizer.apply_chat_template(
                motif_messages([card], prompt_no_think=True), tokenize=False,
                add_generation_prompt=True, enable_thinking=False) for card in batch]
            x = tokenizer(prompts, return_tensors="pt", padding=True).to(next(model.parameters()).device)
            y = model.generate(**x, max_new_tokens=384, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                               eos_token_id=tokenizer.eos_token_id)
            texts = tokenizer.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
            for card, text in zip(batch, texts):
                print(json.dumps(dict(target_id=card["target_id"], raw_content=text)), file=stream)
            stream.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--zipzap", action="store_true", help="Use incident-row indexing from the ZipZap rerun")
    ap.add_argument("--batch", type=int, default=6)
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--model", type=Path)
    inputs.add_argument("--responses", type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "cards.jsonl"
    if args.data:
        if path.exists():
            ap.error("Use a fresh output directory to build new cards")
        graph = load_graph(args.data, build_edge_attr=False)
        rules = rule_score_candidates(graph.edge_frame, EvidenceConfig(), num_nodes=graph.data.num_nodes)
        rules.to_csv(args.out / "rules.csv", index=False)
        with path.open("x", encoding="utf-8") as stream:
            for card in make_cards(graph, rules, compact=args.zipzap):
                print(json.dumps(card, ensure_ascii=False), file=stream)
        del graph, rules
    cards = records(path)
    if args.model:
        args.responses = args.out / "responses.jsonl"
        generate(list(cards.values()), args.model, args.responses, args.batch)
    if args.responses:
        result = export(cards, records(args.responses), args.out / "motifs.csv")
        (args.out / "counts.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(result)


if __name__ == "__main__":
    main()
