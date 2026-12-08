"""Zero-repair syntactic, local-grounding, and structural-consistency validation.

- ``validate`` implements the exact ``strict_v2`` zero-repair schema and local-grounding
  validator used to produce Tables 5--8 of the BCRA manuscript (0 confidence clips,
  0 fallback edge backfills, 0 out-of-vocabulary reason codes retained).
- ``validate_v31`` extends ``validate`` with five deterministic structural-consistency
  invariants computed strictly on the unlabeled 1-hop context card (Section 4.2 & 8.2).
"""
import json
import math

SUPPORT = {
    "rapid_fanout_after_inflow",
    "mule_collector",
    "scatter_gather_laundering",
    "pass_through_relay",
    "peeling_chain_like",
    "victim_drain_then_cashout",
}
COUNTER = {"service_like_false_positive"}
REASONS = {
    "outflow_shortly_after_inflow",
    "high_value_percentile",
    "receiver_has_low_degree",
    "sender_high_out_degree",
    "receiver_consolidation_like",
}


def _to_float(v):
    if v is None:
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def native_response(raw, target):
    if not isinstance(raw, str):
        raise ValueError("missing_raw_content")
    # Permit the recorded think/fence wrapper, but never repair malformed JSON.
    content = raw.split("</think>", 1)[-1].strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if not lines[-1].strip() == "```":
            raise ValueError("unclosed_json_fence")
        content = "\n".join(lines[1:-1])
    try:
        value = json.loads(content)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_native_json") from exc
    items = value.get("results") if isinstance(value, dict) else None
    if not isinstance(items, list):
        raise ValueError("missing_native_results_list")
    matched = [x for x in items if isinstance(x, dict) and x.get("target_id") == target]
    if len(matched) != 1:
        raise ValueError("missing_or_duplicate_native_target")
    return matched[0]


def validate(card, item, min_confidence=0.35):
    def reject(reason):
        return {"accepted": False, "reason": reason, "semantic_review": "not_performed"}

    if not isinstance(item, dict) or item.get("target_id") != card["target_id"]:
        return reject("target_mismatch")
    confidence = item.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        return reject("invalid_confidence")
    motif, polarity = item.get("motif_type"), item.get("polarity")
    if motif == "insufficient_evidence" and polarity == "neutral":
        return reject("native_abstention")
    if not ((motif in SUPPORT and polarity == "support") or (motif in COUNTER and polarity == "counter")):
        return reject("motif_polarity_mismatch")
    if confidence < min_confidence:
        return reject("below_confidence_threshold")
    ids = item.get("supporting_edge_ids")
    if not isinstance(ids, list) or not ids or any(not isinstance(x, str) for x in ids):
        return reject("missing_or_invalid_grounding")
    if len(set(ids)) != len(ids):
        return reject("duplicate_grounding_ids")
    by_id = {x["edge_id"]: x for x in card["candidate_edges"]}
    if len(by_id) != len(card["candidate_edges"]):
        raise ValueError("Ambiguous edge IDs in card")
    if not set(ids) <= set(by_id):
        return reject("unknown_grounding_id")
    selected = [by_id[x] for x in ids]
    if motif in {
        "rapid_fanout_after_inflow",
        "pass_through_relay",
        "peeling_chain_like",
        "victim_drain_then_cashout",
    } and any(x.get("role") != "outgoing" for x in selected):
        return reject("grounding_direction_mismatch")
    if motif == "mule_collector" and any(x.get("role") != "incoming" for x in selected):
        return reject("grounding_direction_mismatch")
    reasons = item.get("reason_codes")
    if not isinstance(reasons, list) or not reasons or any(not isinstance(x, str) or x not in REASONS for x in reasons):
        return reject("invalid_reason_codes")
    supported = set()
    for edge in selected:
        supported.update(set(edge.get("reason_codes", [])) & REASONS)
        if edge.get("amount_bin") in {"high", "very_high"}:
            supported.add("high_value_percentile")
        if edge.get("receiver_low_degree") is True:
            supported.add("receiver_has_low_degree")
        if edge.get("src_out_degree_bin") == "high":
            supported.add("sender_high_out_degree")
        if edge.get("delay_bin") in {"under_10m", "under_1h"}:
            supported.add("outflow_shortly_after_inflow")
    if not set(reasons) <= supported:
        return reject("ungrounded_reason_code")
    if motif in {"rapid_fanout_after_inflow", "pass_through_relay", "victim_drain_then_cashout"} and not any(
        x.get("delay_bin") in {"under_10m", "under_1h"} or "outflow_shortly_after_inflow" in x.get("reason_codes", [])
        for x in selected
    ):
        return reject("missing_local_rapid_signal")
    if motif == "peeling_chain_like" and len(selected) < 2:
        return reject("missing_local_multiple_outflows")
    if motif == "scatter_gather_laundering" and not (
        "receiver_consolidation_like" in supported
        or (len(selected) >= 3 and len({x.get("role") for x in selected}) >= 2)
    ):
        return reject("missing_local_gather_signal")
    return {
        "accepted": True,
        "reason": "accepted_local_grounding",
        "semantic_review": "not_performed",
        "item": item,
        "edges": selected,
    }


def validate_v31(card, item, min_confidence=0.35):
    """Zero-repair syntactic + structural-consistent validator (v3.1, unlabeled graph only)."""
    base = validate(card, item, min_confidence=min_confidence)
    if not base["accepted"]:
        return base

    def reject(reason):
        return {"accepted": False, "reason": reason, "semantic_review": "structural_v31"}

    motif = item["motif_type"]
    selected = base["edges"]
    prof = card.get("target_1hop_profile", {})
    in_deg = int(prof.get("in_deg", 0))
    out_deg = int(prof.get("out_deg", 0))
    u_in = int(prof.get("unique_in_peers", 0))
    u_out = int(prof.get("unique_out_peers", 0))
    span_h = float(prof.get("active_span_hours", 0.0) or 0.0)
    sel_peers = {e.get("counterparty") for e in selected if e.get("counterparty") not in (None, "C_unk")}

    if motif == "rapid_fanout_after_inflow":
        if in_deg < 1 or u_out < 2 or len(sel_peers) < 2:
            return reject("struct_fanout_needs_multi_receiver")
    elif motif == "pass_through_relay":
        if in_deg < 1 or out_deg < 1:
            return reject("struct_relay_needs_in_and_out")
    elif motif == "peeling_chain_like":
        amts = [a for a in (_to_float(e.get("amount")) for e in selected) if a is not None]
        rel_ts = [t for t in (_to_float(e.get("rel_time_sec")) for e in selected) if t is not None]
        non_identical = len(amts) >= 2 and max(amts) > min(amts) * 1.01
        multi_peer_staged = len(sel_peers) >= 2 and len(rel_ts) >= 2 and max(rel_ts) > min(rel_ts)
        if not (non_identical or multi_peer_staged):
            return reject("struct_peeling_needs_staged_split")
    elif motif == "service_like_false_positive":
        is_high_vol = (in_deg + out_deg) >= 100 and span_h >= 24.0
        is_broad_bidir = u_in >= 10 and u_out >= 10 and span_h >= 24.0
        if not (is_high_vol or is_broad_bidir):
            return reject("struct_service_needs_scale_or_bidir_breadth")
    elif motif == "mule_collector":
        if in_deg < 2:
            return reject("struct_mule_needs_multi_inflow")

    return {
        "accepted": True,
        "reason": "accepted_structural_v31",
        "semantic_review": "structural_v31",
        "item": item,
        "edges": selected,
    }


def deterministic_control(card):
    """Fixed same-card heuristic; no learned/LLM decisions or fraud labels."""
    edges = card["candidate_edges"]
    outgoing = [x for x in edges if x.get("role") == "outgoing" and x.get("delay_bin") in {"under_10m", "under_1h"}]
    incoming = [x for x in edges if x.get("role") == "incoming"]
    if outgoing:
        motif, polarity, chosen, confidence = "rapid_fanout_after_inflow", "support", outgoing, 0.72
    elif len(incoming) >= 2:
        motif, polarity, chosen, confidence = "mule_collector", "support", incoming, 0.58
    elif any(x.get("src_out_degree_bin") == "high" for x in edges):
        motif, polarity, chosen, confidence = "service_like_false_positive", "counter", edges, 0.45
    else:
        return {
            "target_id": card["target_id"],
            "motif_type": "insufficient_evidence",
            "polarity": "neutral",
            "confidence": 0.0,
            "supporting_edge_ids": [],
            "reason_codes": [],
        }
    reasons = sorted({r for x in chosen for r in x.get("reason_codes", []) if r in REASONS})
    return {
        "target_id": card["target_id"],
        "motif_type": motif,
        "polarity": polarity,
        "confidence": confidence,
        "supporting_edge_ids": [x["edge_id"] for x in chosen],
        "reason_codes": reasons,
    }
