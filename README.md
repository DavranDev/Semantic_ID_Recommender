# Semantic ID Recommender

This repository contains a CSCE 670 research project on Semantic ID (SID) integration strategies for LLM-based sequential recommendation. The core question is:

> How do different ways of integrating Semantic IDs into pretrained LLMs affect the trade-off between recommendation quality and retention of natural-language ability?

The project builds a shared SID pipeline from Amazon review sequences, trains a SASRec encoder, discretizes item embeddings with an RQ-VAE tokenizer, and compares three LLM adaptation families:

- Cross-attention alignment with a frozen LLM backbone.
- LoRA rank-64 adaptation.
- Vocabulary extension with dedicated SID tokens.

The completed fixed-budget experiments show a strong practical result: cross-attention is the safest measured strategy and gives the best completed recommendation rows, while LoRA and vocabulary extension show severe language-retention failure under WikiText-103 average negative log-likelihood.

## What Should Be Uploaded to GitHub

Commit the files that make the project reproducible and readable:

- `src/`: reusable data, RQ-VAE, strategy, training, evaluation, and utility code.
- `scripts/`: data preparation, model training, evaluation, aggregation, and Grace HPRC orchestration scripts.
- `configs/`: Hydra configs for datasets, RQ-VAE, strategies, and evaluation.
- `jobs/`: hand-written SLURM/helper job launchers.
- `tests/`: unit tests for evaluation, sampling, perplexity, SID constraints, and pipeline behavior.
- `report/`: final report, analysis notes, compact JSON summaries, and report figures.
- `results/*/structured/*.json`, `results/*/weight_analysis/*.json`, and `results/*/manifest.json`: compact structured result records.
- `Makefile` and `requirements.txt`.
- `.gitignore` and this `README.md`.

Do not commit the local runtime artifacts:

- `data/`: raw Amazon review dumps, processed tensors, mappings, SASRec artifacts, and SID tokenizers.
- `models/`: downloaded Flan-T5/Qwen model shards.
- `checkpoints/`: trained adapters, tokenizer snapshots, and checkpoint weights.
- `hf_staging/`: Hugging Face dataset/model cache.
- `logs/`, `*.out`, generated SLURM logs, generated SLURM scripts, Python caches, and local debug files.

The `.gitignore` in this repo encodes that policy.

## Repository Layout

```text
configs/              Hydra configuration files
jobs/                 Cluster helper scripts
report/               Final report, figures, and analysis summaries
results/              Small structured result JSONs kept for reproducibility
scripts/              Pipeline entry points and orchestration scripts
src/                  Project source code
tests/                Unit tests
Makefile              Convenience commands
requirements.txt      Python dependencies
```

## Pipeline

The experiment DAG is:

```text
01_prepare_data
  -> 02_train_sasrec
  -> 03_train_rqvae
  -> 04_run_strategy
  -> 05_eval_rec_metrics / 05_eval_language
  -> 07_aggregate_results
```

The shared preprocessing and SID construction path is fixed across strategies:

1. Prepare Amazon Beauty and Sports sequential recommendation splits.
2. Train SASRec to produce collaborative-filtering item embeddings.
3. Train an RQ-VAE tokenizer that maps each item to four SID tokens.
4. Train each LLM adaptation strategy on the same user histories and SID targets.
5. Evaluate recommendation quality with constrained SID beam search.
6. Evaluate language retention with WikiText-103 NLL/perplexity, MMLU, and SVD effective-rank analysis.

## Setup

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

On NVIDIA machines, install the appropriate CUDA PyTorch wheel first. For example:

```bash
pip install --upgrade torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

This project uses local model paths by default:

```text
models/flan-t5-xl
models/Qwen2.5-7B
```

Those model directories are intentionally ignored by Git. Download or stage them locally before running the full experiments.

## Data

The completed experiments use Amazon 5-core review datasets:

| Dataset | Users | Items | Train | Val | Test | Avg Seq Len | Sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Beauty | 22,363 | 12,101 | 153,776 | 22,363 | 22,363 | 6.9 | 0.999266 |
| Sports | 35,598 | 18,357 | 225,141 | 35,598 | 35,598 | 6.3 | 0.999547 |

Expected local raw-data paths:

```text
data/beauty/raw/Beauty_5.json.gz
data/sports/raw/Sports_and_Outdoors_5.json.gz
```

The `data/` directory is ignored because it contains raw datasets and generated tensors.

## Running Experiments

Prepare data:

```bash
python scripts/01_prepare_data.py data=beauty
python scripts/01_prepare_data.py data=sports
```

Train SASRec:

```bash
python scripts/02_train_sasrec.py data=beauty
python scripts/02_train_sasrec.py data=sports
```

Train RQ-VAE SID tokenizers:

```bash
python scripts/03_train_rqvae.py data=beauty
python scripts/03_train_rqvae.py data=sports
```

Train one strategy:

```bash
python scripts/04_run_strategy.py strategy=cross_attn_t5 data=beauty
python scripts/04_run_strategy.py strategy=lora_t5 data=sports
python scripts/04_run_strategy.py strategy=vocab_ext_llama data=beauty
```

Run a full SLURM pipeline on Grace HPRC:

```bash
python scripts/orchestrate.py --mode full
```

Other orchestration modes:

```bash
python scripts/orchestrate.py --mode status
python scripts/orchestrate.py --mode resume
python scripts/orchestrate.py --mode eval-only
```

Aggregate structured results:

```bash
python scripts/07_aggregate_results.py
```

## SID Construction Results

SASRec was used only as the collaborative-filtering embedding source for SID construction. Completed SASRec runs:

| Dataset | Epochs | Best Val Recall@50 | Output Item-Embedding Shape |
|---|---:|---:|---:|
| Beauty | 135 | 0.2236 | 12,101 x 768 |
| Sports | 93 | 0.1478 | 18,357 x 768 |

The RQ-VAE tokenizer uses four residual codebooks with 256 entries per codebook. Final SID quality:

| Dataset | SID Uniqueness | Collisions | Avg Util. | CB0 Util. | CB1 Util. | CB2 Util. | CB3 Util. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Beauty | 0.9943 | 69 / 12,101 | 84.4% | 71.5% | 84.4% | 89.1% | 92.6% |
| Sports | 0.9948 | 96 / 18,357 | 78.1% | 54.3% | 75.4% | 89.5% | 93.4% |

Both datasets exceed the project thresholds of SID uniqueness above 0.95 and average codebook utilization above 0.50.

## Recommendation Results

Recommendation quality is measured with HR@5, nDCG@5, HR@10, and nDCG@10 using constrained beam search over valid SID prefixes.

Important caveat: cross-attention rows were evaluated on the validation split with `sample_ratio=0.5`, while LoRA and vocabulary-extension rows were evaluated on the test split with `sample_ratio=0.1`. The table is useful for project-level comparison under a shared codebase, but it should not be read as a perfectly matched public leaderboard.

| Strategy | Backbone | Dataset | Split | HR@5 | nDCG@5 | HR@10 | nDCG@10 |
|---|---|---|---|---:|---:|---:|---:|
| cross_attn | Flan-T5-XL | Beauty | val | 0.0036 | 0.0018 | 0.0106 | 0.0041 |
| cross_attn | Qwen2.5-7B | Beauty | val | **0.0223** | **0.0137** | **0.0335** | **0.0173** |
| lora_r64 | Flan-T5-XL | Beauty | test | 0.0098 | 0.0062 | 0.0179 | 0.0088 |
| vocab_ext | Flan-T5-XL | Beauty | test | 0.0018 | 0.0010 | 0.0040 | 0.0017 |
| vocab_ext | Qwen2.5-7B | Beauty | test | 0.0036 | 0.0018 | 0.0094 | 0.0037 |
| cross_attn | Flan-T5-XL | Sports | val | **0.0235** | **0.0146** | **0.0422** | **0.0206** |
| lora_r64 | Flan-T5-XL | Sports | test | 0.0008 | 0.0004 | 0.0022 | 0.0008 |
| vocab_ext | Flan-T5-XL | Sports | test | 0.0003 | 0.0003 | 0.0014 | 0.0006 |
| vocab_ext | Qwen2.5-7B | Sports | test | 0.0008 | 0.0004 | 0.0017 | 0.0007 |

Best completed rows:

- Beauty: Qwen2.5-7B cross-attention, HR@5 = 0.0223 and HR@10 = 0.0335.
- Sports: Flan-T5-XL cross-attention, HR@5 = 0.0235 and HR@10 = 0.0422.

## Language Retention Results

Language retention was completed for the Flan-T5-XL checkpoints. Cross-attention preserves the frozen backbone under these probes, while LoRA and vocabulary extension show catastrophic WikiText-103 average NLL/perplexity degradation.

| Strategy | Backbone | Dataset | Avg NLL | Perplexity Change | Effective Rank | MMLU Change |
|---|---|---|---:|---|---:|---:|
| cross_attn | Flan-T5-XL | Beauty | 0.157 | 0.0% | 23,398 | 0.0% |
| cross_attn | Flan-T5-XL | Sports | 0.157 | 0.0% | 23,398 | 0.0% |
| lora_r64 | Flan-T5-XL | Beauty | 538.4 | overflow | 102 | 0.0% |
| lora_r64 | Flan-T5-XL | Sports | 3,429.8 | overflow | 41 | 0.0% |
| vocab_ext | Flan-T5-XL | Beauty | 3,273.8 | overflow | 23,398 | 0.0% |
| vocab_ext | Flan-T5-XL | Sports | 3,273.8 | overflow | 23,398 | 0.0% |

The MMLU subset did not detect the forgetting: every measured row has 0.0% MMLU change. WikiText-103 average NLL and perplexity were much more sensitive in this setup.

## Training Cost

| Strategy | Backbone / Dataset | Trainable Params | Total Params | Train Hrs | Peak VRAM |
|---|---|---:|---:|---:|---:|
| cross_attn | Qwen2.5-7B / Beauty | 19.6M | 19.6M | 4.81 | 6.97 GB |
| cross_attn | Flan-T5-XL / Sports | 18.8M | 18.8M | 5.00 | 6.74 GB |
| lora_r64 | Flan-T5-XL / Beauty | 277.2M | 3.06B | 14.51 | 10.98 GB |
| lora_r64 | Flan-T5-XL / Sports | 277.2M | 3.06B | 8.71 | 10.98 GB |
| vocab_ext | Flan-T5-XL / Beauty | 67.8M | 2.79B | 5.78 | 8.49 GB |
| vocab_ext | Flan-T5-XL / Sports | 67.8M | 2.79B | 5.83 | 8.49 GB |
| vocab_ext | Qwen2.5-7B / Beauty | 1.09B | 4.36B | 8.01 | 32.18 GB |
| vocab_ext | Qwen2.5-7B / Sports | 1.09B | 4.36B | 11.78 | 32.18 GB |

Cross-attention is the most parameter-efficient completed strategy, training roughly 19M parameters and using under 7 GB peak VRAM in the completed rows.

## Main Findings

1. Cross-attention gives the strongest completed recommendation rows on both datasets.
2. Cross-attention is the only measured strategy with 0.0% perplexity degradation.
3. LoRA rank-64 learns the SID task by disturbing the backbone and collapses effective rank in the measured T5 runs.
4. Vocabulary extension preserves analyzed T5 attention/FFN rank but still breaks the output distribution without PLUM-style text mixing.
5. MMLU was too coarse to capture the observed forgetting; WikiText-103 average NLL was the clearer retention signal.

## Tests

Run the unit tests with:

```bash
python -m pytest tests
```

The tests cover SID constraints, evaluation scheduling, recommendation sampling, language-metric handling, and perplexity behavior.

## Notes and Limitations

- Full fine-tuning was scoped out because of the course-project GPU budget.
- LoRA was evaluated at rank 64 only.
- Qwen2.5-7B substitutes for the originally proposed LLaMA-3-8B backbone because LLaMA-3 required gated cluster access.
- Qwen language-retention runs were not completed in the structured results.
- Vocabulary extension was run without PLUM-style text mixing because the Grace environment was offline and the C4 corpus was not staged locally.
- Cross-attention and the other strategies used different evaluation split/sample settings, so result ratios should be interpreted directionally.

## Citation

If you use this code or results, cite the project report:

```text
Davran Damkhan. Semantic ID Integration Strategies and Catastrophic Forgetting
in LLM-Based Sequential Recommendation. CSCE 670 Final Project, Texas A&M
University, 2026.
```

## License

No open-source license has been added yet. Add a `LICENSE` file before publishing if you want others to reuse, modify, or redistribute the code.
