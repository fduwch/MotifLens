# Historical Exploratory Archive (June 2026)

This directory archives pre-revision exploratory aggregate outputs (`paper_tables_clean_20260615/` and `motiflens_experiments_20260616/`) that were superseded by the unified v3 protocol and zero-repair strict evidence audit (`outputs/bcra_r1_202612/`).

Specifically, the June 2026 archive contains:
- Earlier pre-replay sampled GNN aggregates (e.g., `0.9692` Meta-Phish numbers prior to the September/December unified v3 unique-edge sampler and differentiable focal-loss fix);
- Partial or memory-bounded exploratory baseline runs (`PC-GNN` hitting memory caps on ZipZap seed 43; `ZipZap-method` and `GraphConsis` completing only Meta in June) that did not satisfy the manuscript's uniform five-seed completeness criterion.

Verified five-seed per-seed CSVs, paired statistical tests, Related Work baseline reproductions (`FLAG`, `GraphConsis`, `TLMG4Eth`, `LMAE4Eth`, `LLM-Emb-SAGE`), and SHA-256 strict-validation manifests corresponding to the revised BCRA manuscript are stored in `outputs/bcra_r1_202612/`.
