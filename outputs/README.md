# Result Artifacts

This directory contains verified per-seed result artifacts corresponding to the revised BCRA manuscript (`BCRA-D-26-01120`).

## Verified BCRA R1 Artifacts (`outputs/bcra_r1_202612/`)

- `all_unified_per_seed.csv`: complete unified-protocol 5-seed (`42..46`) per-seed F1 and AP results across all four benchmarks (`Meta-Phish`, `ZipZap-DXL`, `Illicit-ETH`, `Eth-Ponzi`) covering all 11 baselines, fixed-width ablations, `MotifLens`, and `GraphConsis + MotifLens` backbone-agnostic runs.
- `paired_significance_final.csv`: complete two-sided paired $t$-test, 95% confidence intervals ($t_{4,0.975}=2.7764$), Holm--Bonferroni adjusted $p$-values, and win counts matching Tables 6--8 of the revised manuscript.
- `related_work_baselines/`: verified 5-seed per-seed CSVs for faithful `GraphConsis` (SIGIR 2020), `GraphConsis + Rule-Only`, `GraphConsis + MotifLens`, `LLM-Emb-SAGE`, `TLMG4Eth-adapt`, and `LMAE4Eth-adapt`.
- `r1_3_e2e_per_seed.csv`: 45-run end-to-end tie-aware + permutation-invariant top-$k$ re-annotation and 5-seed retraining verification across `Meta-Phish`, `Illicit-ETH`, and `Eth-Ponzi`.
- `perturbation_v2_all4_v3_channel_summary.csv` & `perturbation_v2_all4_v3_instance_summary.csv`: unified-protocol channel-level and single-account card-deletion faithfulness perturbation summaries across all four benchmarks.
- `true_leakfree_inductive_per_seed.csv` & `meta_chrono_full_llm_per_seed.csv`: zero-leakage unseen-node inductive and strictly causal chronological full-MotifLens evaluations.
- `fair_k_sweep_bf16_summary.csv` & `r3_5_downstream_per_seed.csv`: uniform single-card hyperparameter sweep ($k \in \{4,6,12\}$, $\tau_{\mathrm{rule}} \in \{0.15,0.20,0.30\}$) and 40-run cross-LLM, prompt, and confidence-threshold downstream sensitivity results.
- `strict_v2_manifest_sha256.json`: SHA-256 provenance prefixes and zero-repair (`repaired = 0`) card/edge audit counts across all four benchmarks.

## Historical Archive (`archive/june2026_exploratory/`)

Earlier June 2026 pre-revision exploratory aggregate folders (`paper_tables_clean_20260615/` and `motiflens_experiments_20260616/`) were moved to `archive/june2026_exploratory/` to avoid confusion with the replay-verified unified manuscript tables.
