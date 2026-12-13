# MotifLens

Code and compact verification artifacts for **MotifLens: Interpretable Graph Learning for Ethereum Fraud Detection via LLM Motif Evidence** (*Blockchain: Research and Applications*).

MotifLens encodes deterministic transaction rules (6 channels) and zero-repair validated, polarity-aware LLM behavioral motifs (42 active channels: 36 fraud-supporting and 6 service-like counter-evidence) into 48 fixed numerical evidence channels. Account features and graph-wide rule channels pass through a two-layer directed message-passing encoder (`DirSAGELayer`), while sparse target-account LLM motif channels are fused at the readout via a zero-initialized low-rank residual branch (`DirMotifLensNet`). LLM annotation runs offline; once cached, classification requires no online LLM calls.

## Repository Structure

```text
llm_rationale_gnn/          Core graph loading, tie-aware rule evidence (average-rank percentiles),
                            zero-repair validation (strict_evidence.py), metrics, and models
                            (DirMotifLensNet, FastDirectedSampler, GCN, GAT, GraphSAGE, CARE-GNN).
scripts/                    Dataset conversion, offline LLM motif annotation, unified 48-channel
                            MotifLens training (train_motiflens.py), legacy sampled GNN training
                            (train_sampled.py), baseline scripts, and explanation utilities.
tests/                      Unit tests verifying tie-aware ranking, permutation-invariant top-k
                            selection, zero-repair validation, directed self-edge exclusion,
                            zero-init residual invariance, and Equation (9) 48-channel masking.
experiments/                Result aggregation and analysis scripts.
outputs/bcra_r1_202612/     Per-seed (seeds 42--46) CSVs matching the revised manuscript tables,
                            paired statistical tests, perturbation/inductive/sensitivity outputs,
                            and SHA-256 provenance manifest.
archive/                    Superseded June 2026 exploratory aggregates and partial baseline logs.
data/                       Dataset placement and format documentation.
prompts/                    Exact Qwen3-14B prompt template and JSON response schema.
```

The Python package directory is named `llm_rationale_gnn` for compatibility with the experiment scripts.

## Environment

Experiments were run with Python 3.11+, PyTorch, PyTorch Geometric, scikit-learn, pandas, and NumPy. Install PyTorch and PyTorch Geometric matching your CUDA toolkit, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

A conda environment specification is provided in `environment.yml`. Optional packages:
- `openai`: required for OpenAI-compatible offline LLM evidence generation (`Qwen/Qwen3-14B`).
- `lightgbm`: required only for optional tabular baselines.

## Dataset Archives

Processed benchmark archives (with matching `.sha256` checksums) are distributed separately via OneDrive:

[MotifLens dataset archives](https://1drv.ms/f/c/cdc0f83bf736d892/IgC332kSp1SGT5WyPDthKAXRAZDQ_QBwg_DGh4Phphw7O2I?e=KccvfI)

Extract any archive (`motiflens_dataset_{Meta-Phish,ZipZap-DXL,Illicit-ETH,Eth-Ponzi}.tar.gz`) under `data/processed/`:

```bash
mkdir -p data/processed
tar -xzf motiflens_dataset_Meta-Phish.tar.gz -C data/processed
```

Each processed dataset directory contains `nodes.csv`, `edges.csv` (`src,dst,timestamp,amount`), `MANIFEST.json`, `conversion_summary.json`, and `evidence/{rule_evidence.csv,llm_motif_evidence.csv}`. The loader automatically strips label-, split-, target-, relation-, source-, and fraud-specific metadata columns before training.

## Unit Tests & Smoke Test

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

Run a quick synthetic smoke test:

```bash
python scripts/make_synthetic_dataset.py --out data/processed/synthetic
python scripts/train_motiflens.py \
  --data data/processed/synthetic \
  --out outputs/smoke/synthetic_seed42 \
  --keep none \
  --seed 42 \
  --epochs 5
```

## Offline LLM Motif Annotation

Generate validated motif evidence in the original card format using an OpenAI-compatible serving endpoint (`Qwen/Qwen3-14B`, `bfloat16`, deterministic greedy decoding, `/no_think` mode):

```bash
python scripts/generate_evidence.py --data-dir data/processed/<dataset_name> --out outputs/evidence/<dataset_name>/rules.csv
python scripts/generate_llm_motif_evidence.py \
  --data-dir data/processed/<dataset_name> \
  --max-edges-per-card 6 \
  --out outputs/evidence/<dataset_name>/llm_motifs.csv \
  --cards-out outputs/evidence/<dataset_name>/cards.jsonl \
  --responses-out outputs/evidence/<dataset_name>/responses.jsonl \
  --llm-base-url http://localhost:8000/v1 \
  --llm-api-key EMPTY \
  --llm-model Qwen/Qwen3-14B \
  --prompt-no-think
```

The verbatim system prompt and user JSON schema are documented in `prompts/llm_motif_prompt.md` and Appendix A of the manuscript.

## Average-rank re-annotation

Tables 6–10 retain the original evidence cache. Section 8.1 recomputes rule percentiles with average ranks. Its cards use reason counts, different amount and degree bins, and six incident edges. For this experiment use the command below with the local Qwen3-14B checkpoint, Transformers, Accelerate and two BF16 GPUs. Add `--zipzap` for ZipZap-DXL. The command writes cards, rule scores, original responses, validated motif rows and counts into a new directory.

```bash
python scripts/rank_cards.py --data data/processed/<dataset_name> --model /path/to/Qwen3-14B --out outputs/ranked/<dataset_name> --batch 6
```

Omit `--model` to build cards without inference. To replay stored model outputs, keep `cards.jsonl` in the output directory and pass `--responses PATH` without `--data` or `--model`. Each response line must contain a unique `target_id` and its original `raw_content`. The replay checks the target set before validation. For training with regenerated evidence, use the resulting `rules.csv` and `motifs.csv` for the two input paths below.

## Training MotifLens (48 Active Channels)

Train `DirMotifLensNet` under the unified five-seed protocol (`seeds 42..46`, focal loss $\gamma=2$, positive repeat $16\times$, negative ratio $4{:}1$):

```bash
python scripts/train_motiflens.py \
  --data data/processed/<dataset_name> \
  --llm-evidence outputs/evidence/<dataset_name>/llm_motifs.csv \
  --rule-evidence outputs/evidence/<dataset_name>/rules.csv \
  --keep all \
  --seed 42 \
  --out outputs/runs/<dataset_name>/seed_42/all
```

Pass `--keep none`, `--keep rule`, `--keep llm`, or `--keep all` to reproduce the fixed-width Equation (9) ablation masks $(m_r, m_l) \in \{0,1\}^2$.

The training script uses the supplied seed for stratified resplitting. Include both evidence paths for the full model. The rule and motif branches use six and 42 columns, respectively. The model masks excluded blocks internally.

## Included Result Artifacts

The per-seed CSVs for the original benchmark and ranking sensitivity analysis are in `outputs/bcra_r1_202612/` (see `outputs/README.md`). Historical June 2026 exploratory logs are preserved separately under `archive/june2026_exploratory/`.


Run `python scripts/check_results.py` to check all ten benchmark CSVs against the original SHA-256 manifest. Git can convert line endings during checkout. The checker tests the original bytes and the LF and CRLF representations without changing any files.
