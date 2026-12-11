# Result Artifacts

This directory contains verified five-seed (`seeds 42..46`) result artifacts matching every table and section of the revised *Blockchain: Research and Applications* manuscript (`BCRA-D-26-01120`).

## Verified BCRA R1 Artifacts (`outputs/bcra_r1_202612/`)

- `all_unified_per_seed.csv`: unified five-seed F1 and AP results across all four benchmarks (`Meta-Phish`, `ZipZap-DXL`, `Illicit-ETH`, `Eth-Ponzi`) covering all ten baselines in Table 6 (`GCN`, `GAT`, `GraphSAGE`, `CARE-GNN`, `GraphConsis`, `BERT4ETH`, `BWGNN`, `TLMG4Eth`, `LMAE4Eth`, `LLM-Emb-SAGE`) and `MotifLens`.
- `motiflens_final_per_seed.csv`: complete five-seed fixed-width ($d_x+48$ active channels) Equation (9) ablation outputs (`none`, `rule`, `llm`, `all`) matching Table 7 Panels A & B.
- `dir_dense_emb_all4_per_seed.csv`: architecture-matched dense-embedding control (`Dir-DenseEmb-Only` and `Dir-Rule+DenseEmb`, 46-dim training-only PCA of `Qwen3-Embedding-0.6B` cards inside the identical directed encoder and target residual) across all four benchmarks (Section 7).
- `paired_significance_final.csv`: two-sided paired $t$-tests, 95% confidence intervals ($t_{0.975,4}=2.7764$), Holm--Bonferroni adjusted $p_{\mathrm{Holm}}$, and exact two-sided Wilcoxon signed-rank tests matching Sections 6--7 and Appendix B Table B.15.
- `perturbation_motiflens_final_per_seed.csv` & `perturbation_motiflens_final_summary.csv`: channel-level and single-account card-deletion perturbation sensitivity on saved five-seed `DirMotifLensNet` checkpoints matching Section 8.4 and Table 12.
- `tie_aware_motiflens_all4_per_seed.csv`: unified 48-channel `DirMotifLensNet` five-seed verification under Eq. (4) average-rank tie handling and permutation-invariant top-$k$ candidate selection across all four benchmarks (Section 8.1).
- `unified_inductive_per_seed.csv`: unified 48-channel `DirMotifLensNet` leak-free unseen-node inductive (`Meta-Phish`, `Illicit-ETH`, `Eth-Ponzi`) and causal chronological (`Meta-Phish` 4-arm full `MotifLens` and `Eth-Ponzi`) results matching Section 8.5 and Table 13.
- `sensitivity_motiflens_all4_per_seed.csv` & `fair_k_sweep_bf16_summary.csv`: unified 48-channel `DirMotifLensNet` cross-LLM (`Llama-3.1-8B`, `Qwen2.5-7B` standard/alternative prompts), confidence-threshold ($\tau_{\mathrm{conf}} \in \{0.50, 0.65\}$ across all four benchmarks), and fixed-decoding card-budget ($k \in \{4,6,12\}$) / rule-cutoff ($\tau_{\mathrm{rule}} \in \{0.15,0.20,0.30\}$) sweeps matching Section 8.6.
- `strict_v2_manifest_sha256.json`: SHA-256 provenance digests and zero-repair (`repaired = 0`) validation counts matching Table 10.

## Historical Archive (`archive/june2026_exploratory/`)

Earlier June 2026 exploratory logs and pre-revision aggregate files are preserved separately under `archive/june2026_exploratory/`.
