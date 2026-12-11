"""Unit tests for tie-aware percentile_rank, zero-repair strict_v2/v3.1 validation,
fixed-width zero-masked evidence ablations, and the 48-channel directed MotifLens classifier.
"""
import unittest
import numpy as np
import torch

from llm_rationale_gnn.evidence import percentile_rank
from llm_rationale_gnn.strict_evidence import validate, validate_v31
from llm_rationale_gnn.model import (
    DirMotifLensNet,
    FastDirectedSampler,
    ACTIVE_MOTIF_POLARITY_PAIRS,
    select_active_motif_columns,
)


def _sample_card(profile=None, edges=None):
    return {
        "target_id": "T1",
        "target_1hop_profile": profile
        or {
            "in_deg": 5,
            "out_deg": 4,
            "unique_in_peers": 3,
            "unique_out_peers": 3,
            "active_span_hours": 12.0,
        },
        "candidate_edges": edges
        or [
            {
                "edge_id": "e1",
                "role": "outgoing",
                "counterparty": "C1",
                "amount": 1.25,
                "rel_time_sec": 120.0,
                "amount_bin": "high",
                "delay_bin": "under_10m",
                "src_out_degree_bin": "high",
                "receiver_low_degree": True,
                "reason_codes": ["outflow_shortly_after_inflow", "high_value_percentile"],
            },
            {
                "edge_id": "e2",
                "role": "outgoing",
                "counterparty": "C2",
                "amount": 0.40,
                "rel_time_sec": 300.0,
                "amount_bin": "medium",
                "delay_bin": "under_1h",
                "src_out_degree_bin": "high",
                "receiver_low_degree": False,
                "reason_codes": ["outflow_shortly_after_inflow"],
            },
            {
                "edge_id": "e3",
                "role": "incoming",
                "counterparty": "C3",
                "amount": 2.00,
                "rel_time_sec": 0.0,
                "amount_bin": "high",
                "delay_bin": "none",
                "src_out_degree_bin": "medium",
                "receiver_low_degree": False,
                "reason_codes": ["high_value_percentile"],
            },
        ],
    }


class TestTieAwarePercentileRank(unittest.TestCase):
    def test_empty_and_singleton(self):
        self.assertEqual(len(percentile_rank(np.array([]))), 0)
        np.testing.assert_allclose(percentile_rank(np.array([42.0])), [0.0])

    def test_ties_get_identical_average_rank(self):
        arr = np.array([0.0, 0.0, 0.0, 1.0, 5.0])
        ranks = percentile_rank(arr)
        self.assertEqual(ranks[0], ranks[1])
        self.assertEqual(ranks[1], ranks[2])
        np.testing.assert_allclose(ranks, [0.25, 0.25, 0.25, 0.75, 1.0])

    def test_permutation_invariance(self):
        rng = np.random.default_rng(42)
        arr = np.array([0.0, 0.0, 1.0, 1.0, 2.5, 0.0, 10.0, 2.5])
        base = percentile_rank(arr)
        for _ in range(10):
            perm = rng.permutation(len(arr))
            inv = np.argsort(perm)
            permuted_ranks = percentile_rank(arr[perm])[inv]
            np.testing.assert_allclose(permuted_ranks, base)


class TestStrictZeroRepairValidation(unittest.TestCase):
    def test_v2_accepts_valid_support_item(self):
        card = _sample_card()
        item = {
            "target_id": "T1",
            "motif_type": "rapid_fanout_after_inflow",
            "polarity": "support",
            "confidence": 0.80,
            "supporting_edge_ids": ["e1", "e2"],
            "reason_codes": ["outflow_shortly_after_inflow", "high_value_percentile"],
        }
        res = validate(card, item)
        self.assertTrue(res["accepted"])

    def test_v2_rejects_unrepaired_defects(self):
        card = _sample_card()
        base_item = {
            "target_id": "T1",
            "motif_type": "rapid_fanout_after_inflow",
            "polarity": "support",
            "confidence": 0.80,
            "supporting_edge_ids": ["e1", "e2"],
            "reason_codes": ["outflow_shortly_after_inflow"],
        }
        bad_conf = dict(base_item, confidence=1.5)
        self.assertEqual(validate(card, bad_conf)["reason"], "invalid_confidence")
        bad_dir = dict(base_item, supporting_edge_ids=["e1", "e3"])
        self.assertEqual(validate(card, bad_dir)["reason"], "grounding_direction_mismatch")
        bad_rc = dict(base_item, reason_codes=["invented_reason"])
        self.assertEqual(validate(card, bad_rc)["reason"], "invalid_reason_codes")
        abstain = dict(
            target_id="T1",
            motif_type="insufficient_evidence",
            polarity="neutral",
            confidence=0.0,
            supporting_edge_ids=[],
            reason_codes=[],
        )
        self.assertEqual(validate(card, abstain)["reason"], "native_abstention")

    def test_v31_structural_invariants(self):
        short_card = _sample_card(
            profile={"in_deg": 5, "out_deg": 4, "unique_in_peers": 3, "unique_out_peers": 3, "active_span_hours": 2.0}
        )
        svc_item = {
            "target_id": "T1",
            "motif_type": "service_like_false_positive",
            "polarity": "counter",
            "confidence": 0.70,
            "supporting_edge_ids": ["e1"],
            "reason_codes": ["sender_high_out_degree"],
        }
        self.assertTrue(validate(short_card, svc_item)["accepted"])
        self.assertEqual(validate_v31(short_card, svc_item)["reason"], "struct_service_needs_scale_or_bidir_breadth")

        high_vol_card = _sample_card(
            profile={"in_deg": 80, "out_deg": 60, "unique_in_peers": 25, "unique_out_peers": 20, "active_span_hours": 72.0}
        )
        self.assertTrue(validate_v31(high_vol_card, svc_item)["accepted"])

        fanout_single_peer = {
            "target_id": "T1",
            "motif_type": "rapid_fanout_after_inflow",
            "polarity": "support",
            "confidence": 0.85,
            "supporting_edge_ids": ["e1"],
            "reason_codes": ["outflow_shortly_after_inflow"],
        }
        self.assertEqual(validate_v31(short_card, fanout_single_peer)["reason"], "struct_fanout_needs_multi_receiver")


class TestDirMotifLens48ChannelArchitecture(unittest.TestCase):
    def test_active42_channel_selection(self):
        stats = ["in_sum", "out_sum", "in_count", "out_count", "in_max", "out_max"]
        motifs = [m for m, _ in ACTIVE_MOTIF_POLARITY_PAIRS]
        names_84 = [f"typed_evidence_{st}_{m}_{pol}" for st in stats for m in motifs for pol in ("support", "counter")]
        self.assertEqual(len(names_84), 84)
        cols = select_active_motif_columns(names_84)
        self.assertEqual(len(cols), 42)
        self.assertEqual(len(set(cols)), 42)

    def test_directed_sampler_and_zero_init_residual_invariants(self):
        # 6-node directed graph with a self-loop that must be excluded
        edge_index = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 0, 1, 3, 0]], dtype=torch.long)
        sampler = FastDirectedSampler(edge_index, num_nodes=6, fanouts=(10, 5), seed=42)
        nodes, ei_in, ei_out, seed_local = sampler.sample(np.array([0, 1]))
        # Self-edge 0->0 must not appear in either directed adjacency
        self.assertTrue(int(ei_in.size(1)) > 0 and int(ei_out.size(1)) > 0)
        for ei in (ei_in, ei_out):
            self.assertFalse(bool(torch.any(ei[0] == ei[1])))

        torch.manual_seed(42)
        base_dim = 17
        model = DirMotifLensNet(base_dim=base_dim, rule_dim=6, llm_dim=42, hidden=64, dropout=0.0)
        model.eval()
        x = torch.randn(len(nodes), base_dim + 48)
        x[:, base_dim:] = x[:, base_dim:].abs()
        x_no_llm = x.clone()
        x_no_llm[:, base_dim + 6 :] = 0.0
        sl = torch.as_tensor(seed_local, dtype=torch.long)

        # At initialization beta = 0, target-level motif residual contributes exact zero
        with torch.no_grad():
            out_full = model(x, ei_in, ei_out, sl)
            out_zero = model(x_no_llm, ei_in, ei_out, sl)
        torch.testing.assert_close(out_full, out_zero, atol=1e-6, rtol=0.0)

        # With non-zero residual scale, unannotated target (row 0) still receives exact zero residual
        with torch.no_grad():
            model.llm_alpha.fill_(0.5)
            x_mixed = x.clone()
            x_mixed[seed_local[0], base_dim + 6 :] = 0.0
            out_m1 = model(x_mixed, ei_in, ei_out, sl)
            x_mixed_other = x_mixed.clone()
            x_mixed_other[seed_local[1], base_dim + 6 :] = 0.0
            out_m2 = model(x_mixed_other, ei_in, ei_out, sl)
            # Modifying node 1's LLM channels leaves node 0 strictly unchanged
            torch.testing.assert_close(out_m1[0], out_m2[0], atol=1e-6, rtol=0.0)

    def test_fixed_width_48_channel_ablation_masks(self):
        import importlib.util
        import pathlib

        spec = importlib.util.spec_from_file_location(
            "train_motiflens",
            pathlib.Path(__file__).resolve().parents[1] / "scripts" / "train_motiflens.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        xr = torch.ones((4, 6), dtype=torch.float32)
        xl = torch.ones((4, 42), dtype=torch.float32)
        for keep, r_zero, l_zero in [
            ("none", True, True),
            ("rule", False, True),
            ("llm", True, False),
            ("all", False, False),
        ]:
            mr, ml = mod.mask_active48_blocks(xr, xl, keep)
            self.assertEqual(mr.shape, (4, 6))
            self.assertEqual(ml.shape, (4, 42))
            self.assertEqual(bool(torch.all(mr == 0.0)), r_zero)
            self.assertEqual(bool(torch.all(ml == 0.0)), l_zero)


class TestPublicEntrypointAndTopKTies(unittest.TestCase):
    def _load_gen_mod(self):
        import importlib.util
        import pathlib
        import sys

        spec = importlib.util.spec_from_file_location(
            "generate_llm_motif_evidence",
            pathlib.Path(__file__).resolve().parents[1] / "scripts" / "generate_llm_motif_evidence.py",
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    def test_public_script_rejects_without_repair(self):
        mod = self._load_gen_mod()
        card = _sample_card()
        card["target_node_idx"] = 1
        card["address"] = "0xabc"
        for i, e in enumerate(card["candidate_edges"]):
            e["edge_pos"] = i
            e["observation_score"] = 0.5
            e["observation_type"] = "rapid_fanout"

        bad_conf = {
            "target_id": "T1",
            "motif_type": "rapid_fanout_after_inflow",
            "polarity": "support",
            "confidence": 1.5,
            "supporting_edge_ids": ["e1", "e2"],
            "reason_codes": ["outflow_shortly_after_inflow"],
        }
        res1 = mod.normalize_result(bad_conf, card, min_confidence=0.35)
        self.assertEqual(res1["validation_status"], "rejected")
        self.assertEqual(res1["validation_reason"], "invalid_confidence")
        self.assertEqual(len(mod.evidence_rows_from_results([card], [bad_conf], 0.35)), 0)

        bad_edge = dict(bad_conf, confidence=0.8, supporting_edge_ids=["e999"])
        res2 = mod.normalize_result(bad_edge, card, min_confidence=0.35)
        self.assertEqual(res2["validation_status"], "rejected")
        self.assertEqual(res2["validation_reason"], "unknown_grounding_id")
        self.assertEqual(len(mod.evidence_rows_from_results([card], [bad_edge], 0.35)), 0)

        bad_rc = dict(bad_conf, confidence=0.8, reason_codes=["fabricated_reason_code"])
        res3 = mod.normalize_result(bad_rc, card, min_confidence=0.35)
        self.assertEqual(res3["validation_status"], "rejected")
        self.assertEqual(res3["validation_reason"], "invalid_reason_codes")
        self.assertEqual(len(mod.evidence_rows_from_results([card], [bad_rc], 0.35)), 0)

    def test_tied_topk_permutation_invariance(self):
        import pandas as pd
        from llm_rationale_gnn.evidence import EvidenceConfig, rule_score_candidates

        mod = self._load_gen_mod()
        edge_df = pd.DataFrame(
            {
                "edge_pos": [0, 1, 2, 3],
                "src_idx": [0, 0, 0, 0],
                "dst_idx": [1, 2, 3, 4],
                "amount_num": [1.0, 1.0, 1.0, 1.0],
                "timestamp_num": [100.0, 100.0, 100.0, 100.0],
            }
        )
        edge_df_rev = edge_df.iloc[::-1].reset_index(drop=True)
        edge_df_rev["edge_pos"] = [0, 1, 2, 3]

        cfg = EvidenceConfig(min_rule_score=0.0, top_edges_per_source=2)
        out_fwd = rule_score_candidates(edge_df, cfg)
        out_rev = rule_score_candidates(edge_df_rev, cfg)
        self.assertEqual(sorted(out_fwd["dst_idx"].tolist()), sorted(out_rev["dst_idx"].tolist()))
        self.assertEqual(sorted(out_fwd["dst_idx"].tolist()), [1, 2])

        cfg_all = EvidenceConfig(min_rule_score=0.0, top_edges_per_source=10)
        obs_fwd = rule_score_candidates(edge_df, cfg_all)
        obs_rev = rule_score_candidates(edge_df_rev, cfg_all)
        node_ids = np.array([f"0x{i:04x}" for i in range(5)])
        c_fwd = mod.build_cards(obs_fwd, node_ids, np.array([0]), max_cards=1, max_edges_per_card=2)[0]
        c_rev = mod.build_cards(obs_rev, node_ids, np.array([0]), max_cards=1, max_edges_per_card=2)[0]
        dst_fwd = [int(obs_fwd.loc[obs_fwd["edge_pos"] == e["edge_pos"], "dst_idx"].iloc[0]) for e in c_fwd["candidate_edges"]]
        dst_rev = [int(obs_rev.loc[obs_rev["edge_pos"] == e["edge_pos"], "dst_idx"].iloc[0]) for e in c_rev["candidate_edges"]]
        self.assertEqual(dst_fwd, dst_rev)
        self.assertEqual(dst_fwd, [1, 2])


if __name__ == "__main__":
    unittest.main()
