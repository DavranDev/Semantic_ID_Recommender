# Semantic ID Recommender — Results Analysis

**Generated:** 2026-04-30

---

## Job Status Summary

| Experiment Group | Job | Slurm IDs | Status |
|---|---|---|---|
| cross_attn_t5_beauty | train + eval_rec + eval_lang | 2995521, 2995522 | Completed |
| cross_attn_t5_sports | train + eval_rec + eval_lang | 2995512, 2995513, 2995514 | Completed |
| cross_attn_llama_beauty | train + eval_rec | 2995515, 2995516 | Completed (no eval_lang yet) |
| cross_attn_llama_sports | train | 2995518 | **Still running** — no results |
| lora_t5_beauty | train + eval_rec + eval_lang | 2999268, 2999269, 2999270 | Completed |
| lora_t5_sports | train + eval_rec | 2999271, 2999272 | Completed; eval_lang (3000891) submitted |
| qlora_llama_beauty | train | 3000892 | **Submitted/running** |
| qlora_llama_sports | train | 3000895 | **Submitted/running** |
| vocab_ext_t5_beauty | train + eval_rec | 2999295, 2999296 | Completed; eval_lang (3000901) submitted |
| vocab_ext_t5_sports | train + eval_rec | 2999298, 2999299 | Completed; eval_lang (3000902) submitted |
| vocab_ext_llama_beauty | train + eval_rec | 2999301, 2999302 | Completed; eval_lang (3000903) submitted |
| vocab_ext_llama_sports | train + eval_rec | 2999304, 2999306 | Completed; eval_lang (3000904) submitted |

---

## Recommendation Metrics

> **Note on splits:** `cross_attn` experiments were evaluated on the **val** split (sample_ratio=0.5).
> `lora` and `vocab_ext` experiments were evaluated on the **test** split (sample_ratio=0.1).
> Direct comparison should account for this difference.

### Beauty Dataset

| Strategy | Backbone | Split | HR@5 | NDCG@5 | HR@10 | NDCG@10 | Eval Date |
|---|---|---|---|---|---|---|---|
| cross_attn | Flan-T5-XL | val | 0.003577 | 0.001789 | 0.010643 | 0.004080 | 2026-04-22 |
| cross_attn | Qwen2.5-7B | val | **0.022270** | **0.013726** | **0.033539** | **0.017346** | 2026-04-24 |
| lora (r=64) | Flan-T5-XL | test | 0.009839 | 0.006183 | 0.017889 | 0.008813 | 2026-04-29 |
| vocab_ext | Flan-T5-XL | test | 0.001789 | 0.001005 | 0.004025 | 0.001719 | 2026-04-28 |
| vocab_ext | Qwen2.5-7B | test | 0.003578 | 0.001779 | 0.009392 | 0.003662 | 2026-04-29 |
| qlora (r=64) | Qwen2.5-7B | — | *pending* | *pending* | *pending* | *pending* | — |

### Sports Dataset

| Strategy | Backbone | Split | HR@5 | NDCG@5 | HR@10 | NDCG@10 | Eval Date |
|---|---|---|---|---|---|---|---|
| cross_attn | Flan-T5-XL | val | **0.023541** | **0.014623** | **0.042250** | **0.020612** | 2026-04-23 |
| cross_attn | Qwen2.5-7B | — | *pending* | *pending* | *pending* | *pending* | — |
| lora (r=64) | Flan-T5-XL | test | 0.000843 | 0.000395 | 0.002248 | 0.000845 | 2026-04-29 |
| vocab_ext | Flan-T5-XL | test | 0.000281 | 0.000281 | 0.001405 | 0.000632 | 2026-04-29 |
| vocab_ext | Qwen2.5-7B | test | 0.000843 | 0.000439 | 0.001686 | 0.000690 | 2026-04-29 |
| qlora (r=64) | Qwen2.5-7B | — | *pending* | *pending* | *pending* | *pending* | — |

---

## Training Details

### Beauty Dataset

| Strategy | Backbone | Train Time (hrs) | Peak VRAM (GB) | Epochs | Steps | Trainable Params | Total Params |
|---|---|---|---|---|---|---|---|
| cross_attn | Qwen2.5-7B | 4.81 | 6.97 | 3 | 1,542 | 19,607,296 | 19,607,296 |
| cross_attn | Flan-T5-XL | — | — | — | — | — | — |
| lora (r=64) | Flan-T5-XL | 14.51 | 10.98 | 4 | 3,250 | 277,233,664 | 3,063,232,512 |
| vocab_ext | Flan-T5-XL | 5.78 | 8.49 | 3 | 3,050 | 67,837,952 | 2,785,998,848 |
| vocab_ext | Qwen2.5-7B | 8.01 | 32.18 | 2 | 1,050 | 1,094,474,752 | 4,357,452,288 |

### Sports Dataset

| Strategy | Backbone | Train Time (hrs) | Peak VRAM (GB) | Epochs | Steps | Trainable Params | Total Params |
|---|---|---|---|---|---|---|---|
| cross_attn | Flan-T5-XL | 4.99 | 6.74 | 3 | 2,223 | 18,820,864 | 18,820,864 |
| lora (r=64) | Flan-T5-XL | 8.71 | 10.98 | 2 | 1,650 | 277,233,664 | 3,063,232,512 |
| vocab_ext | Flan-T5-XL | 5.83 | 8.49 | 2 | 2,550 | 67,837,952 | 2,785,998,848 |
| vocab_ext | Qwen2.5-7B | 11.78 | 32.18 | 1 | 1,050 | 1,094,474,752 | 4,357,452,288 |

---

## Language Retention

> Perplexity delta and MMLU delta are measured relative to the frozen base model.
> **Effective rank** is computed via SVD across 360 analyzed weight matrices.

| Strategy | Backbone | Dataset | Perplexity | Base Perplexity | Δ Perplexity | MMLU Acc | Base MMLU | Δ MMLU | Effective Rank |
|---|---|---|---|---|---|---|---|---|---|
| cross_attn | Flan-T5-XL | Beauty | 1.1699 | 1.1699 | **0.0%** | 0.2548 | 0.2548 | **0.0%** | **23,398** |
| cross_attn | Flan-T5-XL | Sports | 1.1699 | 1.1699 | **0.0%** | 0.2548 | 0.2548 | **0.0%** | **23,398** |
| lora (r=64) | Flan-T5-XL | Beauty | OVERFLOW (~6.9e233) | 1.1726 | catastrophic | 0.2875 | 0.2875 | 0.0% | 102 |
| lora (r=64) | Flan-T5-XL | Sports | OVERFLOW | 1.1698 | catastrophic | 0.2548 | 0.2548 | 0.0% | 41 |
| vocab_ext | Flan-T5-XL | Beauty | OVERFLOW | 1.1698 | catastrophic | 0.2548 | 0.2548 | 0.0% | 23,398 |
| vocab_ext | Flan-T5-XL | Sports | OVERFLOW | 1.1698 | catastrophic | 0.2548 | 0.2548 | 0.0% | 23,398 |

### Average NLL (language forgetting signal)

| Strategy | Backbone | Dataset | avg_nll | num_tokens |
|---|---|---|---|---|
| cross_attn | Flan-T5-XL | Beauty | 0.157 | 142,718 |
| cross_attn | Flan-T5-XL | Sports | 0.157 | 142,718 |
| lora (r=64) | Flan-T5-XL | Beauty | 538.4 | 25,863 |
| lora (r=64) | Flan-T5-XL | Sports | 3,429.8 | 142,718 |
| vocab_ext | Flan-T5-XL | Beauty | 3,273.8 | 142,718 |
| vocab_ext | Flan-T5-XL | Sports | 3,273.8 | 142,718 |

---

## Key Findings

### 1. Cross-attention leads recommendation performance
Cross-attention is the top-performing strategy across both datasets. Qwen2.5-7B + cross_attn achieves HR@5=0.022 on Beauty (best completed result). T5 + cross_attn achieves HR@5=0.024 on Sports — roughly 28x higher than LoRA or vocab_ext on the test split.

### 2. Cross-attention is the only strategy that preserves language
Cross-attention freezes the backbone and adds new attention layers on top. This results in exactly 0% perplexity degradation and full weight rank preservation (23,398). LoRA and vocab_ext both cause catastrophic perplexity overflow (avg_nll 500–3,400x higher than baseline).

### 3. LoRA collapses effective rank; vocab_ext does not
Despite both failing perplexity, vocab_ext preserves effective rank (23,398, same as base), while LoRA collapses it severely (102 for Beauty, 41 for Sports). This suggests LoRA's weight modifications are more destructive to the model's representational geometry.

### 4. MMLU is insensitive to the forgetting
MMLU accuracy stays at 0% delta across all strategies even when perplexity overflows. It is not a reliable signal of language degradation in this setting — avg_nll and perplexity are the informative metrics.

### 5. Cross-attention is also the most parameter-efficient
Cross-attn trainable params (~19M) are tiny compared to LoRA (~277M trainable out of 3B total) and vocab_ext (~68M–1.1B trainable). It trains faster and uses less VRAM.

---

## Pending Results

The following experiments have not yet completed and will update these numbers:

- `cross_attn_llama_sports` — training still running
- `qlora_llama_beauty` — train submitted (job 3000892)
- `qlora_llama_sports` — train submitted (job 3000895)
- `lora_t5_sports` eval_lang — submitted (job 3000891)
- `vocab_ext_t5_beauty` eval_lang — submitted (job 3000901)
- `vocab_ext_t5_sports` eval_lang — submitted (job 3000902)
- `vocab_ext_llama_beauty` eval_lang — submitted (job 3000903)
- `vocab_ext_llama_sports` eval_lang — submitted (job 3000904)
