# Result Artifacts

This directory contains five-seed results (seeds 42–46) for the revised *Blockchain: Research and Applications* manuscript (`BCRA-D-26-01120`).

## Verified BCRA R1 Artifacts (`outputs/bcra_r1_202612/`)

- `all_unified_per_seed.csv` & `pcgnn_zipzap_per_seed.csv`: unified five-seed F1 and AP results across all four benchmarks (`Meta-Phish`, `ZipZap-DXL`, `Illicit-ETH`, `Eth-Ponzi`) covering all twelve baselines in Table 6 (`GCN`, `GAT`, `GraphSAGE`, `CARE-GNN`, `GraphConsis`, `PC-GNN`, `BERT4ETH`, `ZipZap`, `BWGNN`, `TLMG4Eth`, `LMAE4Eth`, `LLM-Emb-SAGE`) and `MotifLens`.
- `motiflens_final_per_seed.csv`: complete five-seed fixed-width ($d_x+48$ active channels) Equation (9) ablation outputs (`none`, `rule`, `llm`, `all`) matching Table 7 Panels A & B.
- `dir_dense_emb_all4_per_seed.csv`: architecture-matched dense-embedding control (`Dir-DenseEmb-Only` and `Dir-Rule+DenseEmb`, 46-dim training-only PCA of `Qwen3-Embedding-0.6B` cards inside the identical directed encoder and target residual) across all four benchmarks (Section 7).
- `paired_significance_final.csv` & `paired_holm_12baselines.csv`: two-sided paired $t$-tests, 95% confidence intervals ($t_{0.975,4}=2.7764$), Holm--Bonferroni adjusted $p_{\mathrm{Holm}}$ ($m=12$ baselines in `paired_holm_12baselines.csv`; $m=3$ ablations in `paired_significance_final.csv`), and exact two-sided Wilcoxon signed-rank tests matching Sections 6--7 and Appendix B Table B.15.
- `perturbation_motiflens_final_per_seed.csv` & `perturbation_motiflens_final_summary.csv`: masking and permutation of aggregated feature blocks on saved five-seed `DirMotifLensNet` checkpoints matching Section 8.4 and Table 12.
- `tie_aware_all4_full_per_seed.csv` (and archived partial run `tie_aware_motiflens_all4_per_seed.csv`): full four-dataset average-rank rule scores and regenerated Qwen3-14B motif cards evaluated under five-seed `MotifLens` (Section 8.1).
- `unified_inductive_per_seed.csv` & `inductive_full5_per_seed.csv`: leak-free unseen-node splits (`Meta-Phish`, `Illicit-ETH`, `Eth-Ponzi`) and chronological snapshots (`Meta-Phish` 4-arm in `unified_inductive_per_seed.csv`; all five 3-arm settings in `inductive_full5_per_seed.csv`) matching Section 8.5 and Table 13. Test predictions use the final test-window snapshot.
- `sensitivity_motiflens_all4_per_seed.csv`, `cross_llm_full_per_seed.csv`, & `fair_k_sweep_bf16_summary.csv`: unified 48-channel `DirMotifLensNet` cross-LLM sweeps (Meta-Phish plus full-cohort 14,985-card ZipZap-DXL and 4,360-card Eth-Ponzi in `cross_llm_full_per_seed.csv`), confidence-threshold ($\tau_{\mathrm{conf}} \in \{0.50, 0.65\}$ across all four benchmarks), and fixed-decoding card-budget ($k \in \{4,6,12\}$) / rule-cutoff ($\tau_{\mathrm{rule}} \in \{0.15,0.20,0.30\}$) sweeps matching Section 8.6.
- `strict_v2_manifest_sha256.json`: SHA-256 provenance digests and zero-repair (`repaired = 0`) validation counts by raw response. Table 10 uses target counts for its denominator.

## Historical Archive (`archive/june2026_exploratory/`)

Earlier June 2026 exploratory logs and pre-revision aggregate files are preserved separately under `archive/june2026_exploratory/`.
