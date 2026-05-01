# SASRec & RQ-VAE Results Analysis

**Generated:** 2026-04-30

These are the prerequisite pipeline stages that produce item embeddings (SASRec) and
Semantic IDs (RQ-VAE) used as input to all downstream strategy experiments.

---

## Dataset Statistics

Produced by `01_prepare_data.py` (jobs 18362665 / 18362666, Apr 16 2026).

| Dataset | Users | Items | Train | Val | Test | Avg Seq Len | Sparsity |
|---|---|---|---|---|---|---|---|
| Beauty | 22,363 | 12,101 | 153,776 | 22,363 | 22,363 | 6.9 | 0.999266 |
| Sports | 35,598 | 18,357 | 225,141 | 35,598 | 35,598 | 6.3 | 0.999547 |

Split: leave-one-out. Min interactions: 5. Max history len: 10.

---

## SASRec Training

SASRec is trained first to produce item sequence embeddings used as input to RQ-VAE.

### Job History

| Dataset | Job ID | Date | Outcome |
|---|---|---|---|
| Beauty | 18362667 | 2026-04-16 | **FAILED** — wandb init timeout (network unreachable) |
| Sports | 18362668 | 2026-04-16 | **FAILED** — wandb init timeout (network unreachable) |
| Beauty | 18386878 | 2026-04-19 | **Completed** |
| Sports | 18386879 | 2026-04-19 | **Completed** |

The initial April 16 jobs crashed before training started due to `wandb.init()` requiring network access (`o151352.ingest.sentry.io`). The retrain jobs on April 19 disabled wandb and succeeded.

### Model Configuration

```
hidden_dim: 64       export_dim: 64
num_layers: 2        num_heads: 1
dropout: 0.5         max_seq_len: 50
epochs: 300          min_epochs: 50
validate_every: 1    early_stop_patience: 20
batch_size: 256      lr: 0.001
weight_decay: 0.0001 warmup_epochs: 5
loss: softmax_ce
```

### Final Results

| Dataset | Epochs Run | Best Val Recall@50 | Total Params | Trainable Params | Trainable % | Output Shape |
|---|---|---|---|---|---|---|
| Beauty | 135 (early stop) | **0.2236** | 877,568 | 828,416 | 94.4% | 12,101 × 768 |
| Sports | 93 (early stop) | **0.1478** | 1,277,952 | 1,228,800 | 96.15% | 18,357 × 768 |

Beauty converged faster (135 vs 300 max epochs). Sports converged even faster (93 epochs) with a lower peak Recall@50, consistent with the larger, sparser dataset.

Saved to:
- `data/beauty/processed/sasrec_model.pt` — item embeddings: `torch.Size([12101, 768])`
- `data/sports/processed/sasrec_model.pt` — item embeddings: `torch.Size([18357, 768])`

---

## RQ-VAE Training

RQ-VAE takes the SASRec item embeddings (768-dim) projected to 64-dim and learns a
4-level codebook tokenization producing Semantic IDs of the form
`<SID_0_X><SID_1_X><SID_2_X><SID_3_X>`.

### Model Configuration

```
input_dim: 64         (SASRec export_dim)
encoder: 128 → 64 → 32
decoder: 64 → 128 → 64
num_codebooks: 4      codebook_size: 256
latent_dim: 32        iterations: 100,000
batch_size: 640       lr: 0.001
commitment_weight: 0.25   kmeans_init: true
val_every: 10,000
```

Total model params: **70,880** (100% trainable, tiny model).

### Job History

| Dataset | Job ID | Date | Outcome |
|---|---|---|---|
| Beauty | 18387045 | 2026-04-19 | **Completed** — 100,000 iterations |
| Sports | 18387046 | 2026-04-19 | **Completed** — 100,000 iterations |

### Final Metrics at Step 100,000

| Dataset | Total Loss | Recon Loss | VQ Loss | Commit Loss |
|---|---|---|---|---|
| Beauty | 0.003242 | 0.001116 | 0.002126 | 0.000425 |
| Sports | 0.001786 | 0.000800 | 0.000986 | 0.000197 |

Sports has lower absolute loss — consistent with Sports having more items (18,357) that may be more spread out in embedding space.

### Validation Metrics (periodic, every 10k steps)

#### Beauty

| Step | Val Recon | SID Uniqueness | Collisions | Avg Util |
|---|---|---|---|---|
| 10,000 | 0.001199 | 0.9947 | 64 | 82.4% |
| 20,000 | 0.001209 | 0.9948 | 63 | 83.1% |
| 30,000 | 0.001168 | 0.9945 | 67 | 83.9% |
| 40,000 | 0.001189 | 0.9951 | 59 | 83.8% |
| 50,000 | 0.001180 | 0.9955 | 54 | 82.9% |
| 60,000 | 0.001170 | 0.9948 | 63 | 83.8% |
| 70,000 | 0.001165 | 0.9946 | 65 | 83.4% |
| 80,000 | 0.001185 | 0.9952 | 58 | 83.3% |
| 90,000 | 0.001195 | 0.9950 | 61 | 83.6% |
| **100,000** | **0.001188** | **0.9943** | **69** | **84.4%** |

#### Sports

| Step | Val Recon | SID Uniqueness | Collisions | Avg Util |
|---|---|---|---|---|
| 10,000 | 0.000838 | 0.9952 | 89 | 79.3% |
| 20,000 | 0.000835 | 0.9950 | 92 | 77.4% |
| 30,000 | 0.000843 | 0.9950 | 91 | 76.7% |
| 40,000 | 0.000836 | 0.9952 | 89 | 77.7% |
| 50,000 | 0.000829 | 0.9950 | 91 | 76.9% |
| 60,000 | 0.000835 | 0.9953 | 87 | 76.9% |
| 70,000 | 0.000832 | 0.9953 | 87 | 76.1% |
| 80,000 | 0.000840 | 0.9945 | 101 | 76.3% |
| 90,000 | 0.000841 | 0.9951 | 90 | 76.2% |
| **100,000** | **0.000850** | **0.9948** | **96** | **78.1%** |

### Final SID Quality Metrics

| Dataset | SID Uniqueness | Collisions | Avg Util | CB0 Util | CB1 Util | CB2 Util | CB3 Util |
|---|---|---|---|---|---|---|---|
| Beauty | **0.9943** | 69 / 12,101 | 84.4% | 71.5% | 84.4% | 89.1% | 92.6% |
| Sports | **0.9948** | 96 / 18,357 | 78.1% | 54.3% | 75.4% | 89.5% | 93.4% |

Both datasets exceed the required thresholds: uniqueness > 0.95 ✓, avg utilization > 0.50 ✓.

**Codebook utilization pattern:** CB0 (first level) is consistently the least utilized — 71.5% beauty, 54.3% sports. CB3 (deepest) is best utilized at 92–93%. This is expected: later codebooks are residual refinements with denser usage.

Sports has notably lower CB0 utilization (54.3%) — this means roughly half the codebook slots in the first level are unused. Still above threshold.

### Example Semantic IDs

**Beauty (12,101 items):**
```
item 1:     <SID_0_120><SID_1_175><SID_2_207><SID_3_250>
item 2:     <SID_0_5><SID_1_220><SID_2_223><SID_3_53>
item 3:     <SID_0_171><SID_1_27><SID_2_154><SID_3_215>
item 6050:  <SID_0_101><SID_1_146><SID_2_53><SID_3_140>
item 12101: <SID_0_70><SID_1_254><SID_2_148><SID_3_100>
```

**Sports (18,357 items):**
```
item 1:     <SID_0_22><SID_1_85><SID_2_224><SID_3_41>
item 2:     <SID_0_51><SID_1_210><SID_2_162><SID_3_32>
item 3:     <SID_0_23><SID_1_99><SID_2_125><SID_3_191>
item 9178:  <SID_0_29><SID_1_226><SID_2_223><SID_3_51>
item 18357: <SID_0_193><SID_1_206><SID_2_167><SID_3_62>
```

Saved to:
- `data/beauty/processed/rqvae_model.pt` + `sid_tokenizer.pt`
- `data/sports/processed/rqvae_model.pt` + `sid_tokenizer.pt`

---

## Pipeline Summary

```
01_prepare_data.py   → cleaned sequences, item vocab
02_train_sasrec.py   → item embeddings (12101×768, 18357×768)
03_train_rqvae.py    → 4-token Semantic IDs for each item
04_run_strategy.py   → fine-tune LLM on SID recommendation task
05_eval_rec_metrics.py / 05_eval_language.py → evaluation
```

Both SASRec and RQ-VAE completed successfully and meet quality thresholds.
These artifacts are prerequisites for all cross_attn, lora, qlora, and vocab_ext experiments.
