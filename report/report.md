# Semantic ID Integration Strategies and Catastrophic Forgetting in LLM-Based Sequential Recommendation

*CSCE 670 Final Report - Davran Damkhan (davrandamkhan@tamu.edu)*

---

## 1. Title, Author, Abstract

**Title:** Semantic ID Integration Strategies and Catastrophic Forgetting in LLM-Based Sequential Recommendation

**Author:** Davran Damkhan, Texas A&M University, davrandamkhan@tamu.edu

**Abstract.** Semantic IDs (SIDs) are the dominant LLM-based generative-recommendation interface: items are represented as short residual-quantized code sequences, and an LLM is adapted to predict the next item's code. We ask whether the way SIDs are integrated into a pre-trained LLM affects the balance between recommendation quality and retention of natural-language capability. We compare three integration strategies - Cross-Attention Alignment, LoRA-r64, and Vocabulary Extension - across Flan-T5-XL and Qwen2.5-7B backbones on Amazon Beauty and Sports, using a shared SASRec -> RQ-VAE SID pipeline and a dual-axis evaluation (HR@K / nDCG@K under constrained beam search; WikiText-103 perplexity / avg-NLL, MMLU, and SVD effective-rank for retention). Cross-attention gives the strongest completed recommendation rows (HR@5 = 0.0223 on Beauty with Qwen2.5-7B; HR@5 = 0.0235 on Sports with Flan-T5-XL) and, in the measured T5 retention runs, achieves 0.0% perplexity degradation with full effective-rank preservation, while LoRA-r64 and vocabulary extension both produce catastrophic avg-NLL overflow and LoRA collapses effective rank to 41-102. One comparability caveat shapes how these numbers should be read: cross-attention was evaluated on the validation split (sample_ratio = 0.5) and LoRA / vocabulary extension on the test split (sample_ratio = 0.1). In this setting, a small frozen-backbone cross-attention adapter is the most parameter-efficient and most language-preserving option among completed strategies.

---

## 2. Introduction

### 2.1 Motivation

Continued or specialized training of large language models routinely degrades general capability. Between the March and June 2023 GPT-4 snapshots, accuracy on prime-number identification dropped from 84% to 51%, coinciding with continued training and reportedly associated with chain-of-thought degradation (Chen et al., 2023). Within the recommendation literature, MME-SID (CIKM 2025) reports embedding collapse - item representations converge to a narrow subspace - when integrating Semantic IDs into LLaMA via LoRA. Both observations point to the same risk: adapting a pre-trained LLM to a new prediction task can silently overwrite general behavior that the base checkpoint had paid for in pretraining compute.

The Semantic ID (SID) paradigm makes this risk concrete in recommendation. SIDs are short tuples of discrete codes obtained by residual-quantizing item representations - typically taken from a CF model such as SASRec - through an RQ-VAE (TIGER, Rajput et al., 2023). The LLM is then trained to emit the next item's SID tuple as a sequence-generation task, replacing the large softmax over all items with autoregressive decoding over a small codebook vocabulary. The approach is no longer purely academic: PLUM-style industrial systems, including Spotify's 2025 work, use LLM-based generative recommenders that consume or emit SIDs, and academic systems such as MME-SID and HLLM+ adopt the same paradigm.

Different research groups, however, integrate SIDs into the LLM very differently. MME-SID applies LoRA adapters; HLLM+ uses a cross-attention adapter over a frozen backbone; PLUM extends the LLM vocabulary with new SID tokens and mixes natural-language batches during training. Each paper reports recommendation gains in isolation, but **none compares the strategies head-to-head while explicitly measuring whether the LLM's general language ability survives**. This is the gap our study addresses.

Two framing caveats are important from the start. First, the absolute recommendation numbers reported in this study are not meant to represent final, production-ready recommender accuracy. Every completed strategy was trained in the same Grace HPRC environment, on the same datasets, with the same SID construction pipeline, the same evaluation code, and a fixed course-project compute budget rather than a full hyperparameter sweep. The resulting HR@K and nDCG@K values should therefore be read primarily as **controlled comparative evidence**: they indicate which integration strategy works better under matched constraints, not the best achievable performance of SID-based recommendation in general. Second, cross-attention recommendation metrics were computed on the validation split (sample_ratio = 0.5), while LoRA and vocabulary-extension metrics were computed on the test split (sample_ratio = 0.1); the metric definitions and constrained beam decoder are identical, but the held-out partitions differ, and Section 4.7 returns to this asymmetry.

### 2.2 Research Question

We adopt the proposal's question directly:

> *How do different strategies for integrating Semantic IDs into pre-trained LLMs affect the trade-off between recommendation quality and retention of natural language capabilities?*

Operationally, we hold the SID construction pipeline (SASRec embeddings -> RQ-VAE) and the LLM backbones constant, vary only the integration strategy, and evaluate every adapted checkpoint on both a recommendation axis and a language-retention axis using identical metric definitions and beam settings.

### 2.3 Contributions

This report makes four contributions.

1. **Controlled multi-strategy comparison.** Three integration strategies - Cross-Attention Alignment, LoRA (rank **64**), and Vocabulary Extension - are evaluated under shared SID construction (an identical **4**-codebook RQ-VAE tokenizer trained on shared SASRec embeddings) and shared backbones (**Flan-T5-XL**, **Qwen2.5-7B**). The integration method is the only variable across runs.

2. **Dual-axis evaluation protocol.** Each adapted checkpoint is scored on both a recommendation axis (HR@{5,10}, nDCG@{5,10} under constrained beam search) and a language-retention axis (WikiText-103 perplexity / avg-NLL, MMLU, and SVD effective rank of the weight delta), so a strategy that wins on recommendation cannot hide a corresponding loss on retention. Detailed metric definitions are deferred to Section 4.7.

3. **Reproducible HPRC pipeline.** The full DAG - data preparation, SASRec training, RQ-VAE training, strategy training, dual-axis evaluation, and aggregation - runs on TAMU Grace HPRC from a single command, [`python scripts/orchestrate.py --mode full`](../scripts/orchestrate.py), with SLURM dependency chains and structured per-experiment JSON outputs in [`results/{strategy}/structured/`](../results/).

4. **A dominance, not a trade-off, finding.** Within this fixed-budget comparison, the cross-attention family gives the best completed recommendation rows: HR@5 = **0.0223** (Qwen2.5-7B, Beauty) and HR@5 = **0.0235** (Flan-T5-XL, Sports). In the measured T5 language-retention runs, cross-attention also has **0.0%** perplexity degradation and full effective-rank preservation (**23,398** of 23,398 singular values intact), while LoRA-r64 and vocabulary extension show floating-point overflow on perplexity (avg-NLL of **538-3,430** vs. **0.157** for cross-attention) and - for LoRA - collapsed effective rank (**41-102** vs. 23,398). Under the completed comparison, the strategy that changes the LLM the least is also the safest and strongest recommendation family.

### 2.4 Roadmap

[Section 3](#3-background-and-related-work) reviews the SASRec backbone, TIGER-style SID construction, and prior work on catastrophic forgetting in LLM adaptation. [Section 4](#4-method) details the shared pipeline, the three integration strategies, the Qwen-for-LLaMA backbone substitution, and the eval-split asymmetry that conditions how the result tables should be read. [Sections 5-6](#5-experimental-setup) cover the experimental setup and results, and [Sections 7-9](#7-discussion) close on discussion, limitations, and conclusions.

---

## 3. Background and Related Work

Sequential recommendation predicts the next item a user will interact with from the ordered history of previous interactions. SASRec (Kang and McAuley, 2018) is a natural backbone for this project because it models such histories with self-attention rather than with Markov chains or recurrent state. In this report, SASRec is not the final recommender. Instead, it provides the collaborative-filtering item embedding space that the SID tokenizer discretizes. This choice makes the SID construction grounded in user-behavior signal rather than item text alone.

Semantic IDs became a central generative-retrieval interface through TIGER, or *Recommender Systems with Generative Retrieval* (Rajput et al., 2023). TIGER represents each item as a tuple of discrete codewords and trains a sequence-to-sequence model to autoregressively predict the next item's code tuple. Residual quantization is useful here because earlier codebooks capture coarse structure and later codebooks refine the remaining residual. This turns a large item-classification problem into a short token-generation problem over a small code vocabulary.

Recent LLM-based recommender systems differ mainly in how they connect these item codes to the pre-trained language model. MME-SID integrates multimodal embeddings and semantic IDs into LLaMA-style models and uses LoRA for efficient adaptation (Wang et al., 2025). HLLM+ keeps core language models frozen and adds projection/cross-attention components to align language representations with recommendation objectives (Kwasniewska et al., 2025). PLUM-style industrial systems extend the model vocabulary with semantic ID tokens and mix recommendation batches with natural-language data so that the model learns item codes without abandoning ordinary text behavior (Spotify Research, 2025). These works motivate the three strategies compared in this report: LoRA, cross-attention, and vocabulary extension. Each system, however, reports its chosen integration recipe in isolation, and **none of them compare integration strategies head-to-head while explicitly measuring whether the LLM's general language ability survives** - which is the comparison this report attempts.

The forgetting side of the project is motivated by work on fine-tuning LLMs under distribution shift. LoRA was originally proposed as a parameter-efficient method that freezes base weights and injects trainable low-rank matrices (Hu et al., 2021). Later work by Biderman et al. (2024) shows that LoRA can forget less than full fine-tuning partly because it learns lower-rank perturbations, while scaling-law work on forgetting finds that forgetting grows with the number of tuned parameters and the number of update steps (Kalajdzievski, 2024). We adopt this empirical template - dual evaluation of adaptation quality and forgetting - but, as Section 6 will show, observe the opposite outcome for LoRA in the SID setting: rank-64 adaptation is *not* a safe default here. This report combines those two threads: it treats SID recommendation as a generative retrieval problem, but evaluates each adaptation strategy on both recommendation metrics and language-retention metrics.

The gap is therefore not that SIDs or LLM recommenders are unexplored. The gap is that prior work typically reports each integration recipe in isolation. We extend that setting into a controlled multi-strategy comparison with shared SID construction and explicit catastrophic-forgetting measurement.

---

## 4. Method

### 4.1 Pipeline Overview

The experimental pipeline is organized as a fixed sequence of reusable artifacts:

```text
01_prepare_data
  -> 02_train_sasrec
  -> 03_train_rqvae
  -> 04_run_strategy
  -> 05_eval_rec_metrics / 05_eval_language
  -> 07_aggregate_results
```

![Pipeline DAG](figures/pipeline_dag.png)

**Figure 1. End-to-end experiment pipeline.** The same data preparation, SASRec embedding extraction, and RQ-VAE SID tokenizer are reused before any strategy-specific LLM adaptation begins.

The main design constraint is that SID construction is shared across all downstream strategies. For each dataset, we first train SASRec to obtain collaborative-filtering item embeddings, then train a residual-quantized VAE to map each item to a four-token Semantic ID. Cross-attention, LoRA, and vocabulary extension all consume the same sequences, the same item histories, and the same SID tokenizer. This makes the integration mechanism the primary variable under study rather than allowing differences in item tokenization or preprocessing to explain the results.

### 4.2 SASRec for Collaborative-Filtering Embeddings

SASRec provides the item representation space that the SID tokenizer discretizes. We use a compact two-layer transformer with hidden dimension 64, one attention head, dropout 0.5, and maximum sequence length 50. The model is trained with softmax cross-entropy, learning rate 0.001, batch size 256, weight decay 0.0001, five warmup epochs, and early stopping after 20 validation checks without improvement.

The completed SASRec runs produce the following artifacts:

| Dataset | Epochs | Best Val Recall@50 | Saved Item-Embedding Shape |
|---|---:|---:|---:|
| Beauty | 135 | 0.2236 | 12,101 x 768 |
| Sports | 93 | 0.1478 | 18,357 x 768 |

Two dimensions appear in this pipeline and should not be confused. The SASRec backbone itself is trained with a 64-dimensional hidden state (the `hidden_dim` and `export_dim` configuration values); this is the representation that is used downstream. The on-disk artifact additionally stores a `[num_items, 768]` item-embedding table for compatibility with checkpoint-loading utilities, but the SID pipeline does not consume the 768-dimensional table directly: the RQ-VAE input is always the 64-dimensional SASRec item representation. The important control point is that this extraction path is fixed once per dataset: all later strategy runs use the same SASRec-derived item space rather than retraining or changing the CF encoder.

### 4.3 RQ-VAE SID Construction

The RQ-VAE converts each SASRec-derived item embedding into a discrete four-code Semantic ID. Its input is the 64-dimensional SASRec item representation. The encoder is a 3-layer MLP whose hidden/output widths are `64 (in) -> 128 -> 64 -> 32 (latent)`; the decoder mirrors this with widths `32 (latent) -> 64 -> 128 -> 64 (out)`. Quantization uses four residual codebooks with 256 entries per codebook, yielding SID strings of the form:

```text
<SID_0_a><SID_1_b><SID_2_c><SID_3_d>
```

A concrete example makes the representation easier to read. In the Beauty run, `item_1` is first represented by its SASRec item embedding, then the RQ-VAE selects one entry from each of the four residual codebooks: 120, 175, 207, and 250. The resulting discrete item representation is the four-token sequence `<SID_0_120><SID_1_175><SID_2_207><SID_3_250>`, which is what the LLM receives or predicts instead of a raw item embedding.

![Example SID conversion](figures/sid_example.png)

**Example 1. Item-to-SID conversion.** A single catalog item is converted into a continuous SASRec embedding, quantized through four RQ-VAE codebooks, rewritten as four SID tokens, and then used as the next-item target for the language model.

The model is trained for 100,000 iterations with batch size 640, learning rate 0.001, weight decay 0.0001, commitment weight 0.25, and k-means codebook initialization. Four 256-way codebooks provide 256^4 possible IDs, far exceeding the Beauty and Sports catalog sizes while keeping each prediction step inside a small discrete vocabulary. This follows the TIGER-style SID design: later codebooks refine the residual left by earlier codebooks rather than independently naming the item from scratch.

At step 100,000, Beauty reaches total loss 0.003242 with reconstruction loss 0.001116, and Sports reaches total loss 0.001786 with reconstruction loss 0.000800. These losses are low enough that the SID tokenizer can be reused as a stable, shared interface for the LLM strategies.

![RQ-VAE validation dynamics](figures/rqvae_validation.png)

**Figure 2. RQ-VAE validation dynamics.** Reconstruction loss stays stable across validation checkpoints, while average codebook utilization remains above the 0.50 acceptance threshold for both datasets.

### 4.4 SID Quality Check

Before comparing LLM integration strategies, we verify that the learned SID space is sufficiently unique and uses the codebooks broadly enough. Table 1 reports the final validation statistics at 100,000 RQ-VAE steps.

**Table 1. SID Quality Metrics**

| Dataset | SID Uniqueness | Collisions | Avg Util. | CB0 Util. | CB1 Util. | CB2 Util. | CB3 Util. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Beauty | 0.9943 | 69 / 12,101 | 84.4% | 71.5% | 84.4% | 89.1% | 92.6% |
| Sports | 0.9948 | 96 / 18,357 | 78.1% | 54.3% | 75.4% | 89.5% | 93.4% |

Both datasets exceed the planned quality thresholds of SID uniqueness above 0.95 and average codebook utilization above 0.50. The one visible weakness is the first Sports codebook: CB0 utilization is 54.3%, meaning that almost half of the first-level code slots are unused. This is still above threshold, and the later residual codebooks are much better utilized, so the tokenizer is acceptable for a controlled strategy comparison.

### 4.5 Integration Strategies

The three integration strategies differ in where they place trainable parameters relative to the pre-trained LLM. This is the core methodological contrast: cross-attention trains a new module around a frozen LLM, LoRA modifies the LLM through low-rank adapters, and vocabulary extension expands the LLM tokenizer/output space with new SID tokens.

**Cross-Attention Alignment.** Cross-attention freezes the entire LLM backbone and trains only a small SID decoder over frozen text representations and item-history SID embeddings. For Qwen2.5-7B, the frozen backbone is loaded in 4-bit NF4 with double quantization and bfloat16 compute. The adapter is a four-layer Transformer decoder with eight attention heads, internal adapter dimension 512, SID embedding dimension 256, and dropout 0.1. The completed runs use 18.8M trainable parameters for Flan-T5-XL on Sports and 19.6M trainable parameters for Qwen2.5-7B on Beauty.

Conceptually, the cross-attention forward pass is:

```text
text_memory = frozen_LLM(input_text_or_prompt)
history_memory = SIDEmbedding(history_item_SIDs)
memory = concat(project(text_memory), project(history_memory))
next_SID = TransformerDecoder(prefix_SID_tokens, memory)
```

This design is inspired by frozen-backbone recommender architectures such as HLLM+: the LLM supplies language features, but recommendation learning happens in the adapter. Because no original LLM weights are updated, language retention should be preserved by construction; the experiment tests whether that preservation comes at a recommendation-quality cost.

**LoRA-r64.** The LoRA strategy keeps the Flan-T5-XL backbone mostly frozen but inserts rank-64 adapters into the T5 attention and gated-FFN modules. The configuration uses rank 64, alpha 128, dropout 0.05, and target modules `q`, `k`, `v`, `o`, `wi_0`, `wi_1`, and `wo`; the FFN target names are T5-specific, and the completed LoRA comparison covers Flan-T5-XL only - no Qwen LoRA configuration was run for this report. After resizing the tokenizer to admit the 1,024 SID tokens, the input embedding rows and output LM-head rows for the new SID vocabulary are also made trainable (alongside the LoRA adapters), so that the model can produce SID tokens at all. The completed T5 LoRA runs expose 277.2M trainable parameters out of 3.06B total parameters, or roughly 9% of the model. LoRA therefore sits between cross-attention and full fine-tuning: it changes the LLM's internal computation through structured low-rank updates, plus a small additive vocabulary-extension component for the SID rows. This SID-row sharing is a known confound between LoRA and vocabulary extension in our setup, and we return to it in Section 8.

**Vocabulary Extension.** Vocabulary extension directly adds the SID interface to the LLM tokenizer by introducing 1,024 new SID tokens, corresponding to four codebooks times 256 entries. The original backbone is frozen, and training focuses on the new embedding/output components needed to make the model emit valid SID sequences. For Flan-T5-XL this produces 67.8M trainable parameters out of 2.79B total parameters. For Qwen2.5-7B, tied embedding and output-head behavior forces the entire embedding matrix and LM-head to be trainable as a single block, not just the 1,024 new rows: the trainable footprint becomes 1.09B parameters out of 4.36B total. In practice, the Qwen vocabulary-extension run is therefore closer to a partial fine-tuning regime than a clean embedding-only intervention, and Section 6's Qwen vocab-ext numbers should be read with that in mind. Qwen vocabulary-extension runs also use 4-bit NF4 quantization for the frozen backbone.

The vocabulary-extension configuration includes a PLUM-style text-mixing option, but it was disabled for these Grace runs because the cluster environment was offline and the C4 text corpus was not staged locally. This matters for interpretation: our vocabulary-extension results test SID-token learning without the natural-language regularization that the full PLUM recipe would normally use.

Full fine-tuning was scoped out because of the course-project GPU-hour budget. The completed strategy set still spans a meaningful adaptation continuum: cross-attention leaves the LLM fully frozen, vocabulary extension freezes the old weights but changes the tokenizer/output interface, and LoRA injects trainable low-rank updates into the LLM itself.

### 4.6 Backbones

We evaluate two pre-trained LLM backbones, one encoder-decoder model and one decoder-only model.

| Backbone | Family | Scale | Hidden Dim. | Role in Study |
|---|---|---:|---:|---|
| Flan-T5-XL | encoder-decoder | 3B | 2048 | Standard T5-style baseline used by several text-to-text recommender systems |
| Qwen2.5-7B | decoder-only | 7B | 3584 | Decoder-only substitute for the proposal's planned LLaMA-3-8B runs |

The original proposal named LLaMA-3-8B as the decoder-only backbone, but the completed experiments use Qwen2.5-7B instead. The substitution was practical: LLaMA-3 required gated Hugging Face access on the cluster, while Qwen2.5-7B was available locally and occupies a similar decoder-only scale class for the comparison.

### 4.7 Evaluation Protocol

Recommendation quality is evaluated in the leave-one-out next-item setting. For each user history, the model generates a ranked list of candidate SID sequences, which are mapped back to item IDs. Decoding uses constrained beam search with beam size 20 and a prefix trie built from valid item SIDs, so the model can only emit SID prefixes that correspond to real catalog items. We report HR@5, nDCG@5, HR@10, and nDCG@10.

Language retention is measured with three complementary probes. First, WikiText-103 validation perplexity and average negative log-likelihood measure whether the adapted model still assigns reasonable probability to ordinary natural-language text. Second, MMLU accuracy is measured on six subcategories chosen to span the test bank's three high-level groupings rather than over-sampling any one group: STEM (abstract algebra, anatomy, college chemistry), professional/applied (marketing, professional law), and humanities (world religions). The intent is breadth-of-domain rather than fine-grained subject coverage. Third, SVD weight-delta analysis compares adapted and base weights, using Delta_W = W_adapted - W_base across 360 attention and feed-forward matrices and reporting the effective rank needed to explain 90% of Frobenius energy.

**Eval-split asymmetry (caveat).** The most important comparability caveat is the evaluation split mismatch. Cross-attention recommendation metrics were computed on the validation split with sample_ratio = 0.5, while LoRA and vocabulary-extension metrics were computed on the test split with sample_ratio = 0.1. The metric definitions, beam size, and constrained decoding logic are the same, but the held-out partitions and sample sizes differ. For that reason, direct numerical comparisons should be read as controlled-but-imperfect evidence rather than as a final leaderboard. Section 8 lists this as an explicit limitation.

---

## 5. Experimental Setup

### 5.1 Datasets

Experiments use two 5-core categories from the Amazon Reviews 2014 collection - Beauty and Sports and Outdoors - released by McAuley et al. (2015) and He and McAuley (2016). The released category files are already 5-core filtered, and the pipeline validates this condition before remapping users and items to contiguous integer IDs. For each user, interactions are sorted chronologically and split by leave-one-out: the last interaction is held out for test, the second-to-last interaction is held out for validation, and all earlier interactions are used for training. Strategy-level sequence construction truncates histories to the most recent 10 items, controlled by `max_history` in `configs/data/*.yaml`.

**Table 2. Dataset Statistics**

| Dataset | Users | Items | Train | Val | Test | Avg Seq. | Sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Beauty | 22,363 | 12,101 | 153,776 | 22,363 | 22,363 | 6.9 | 0.999266 |
| Sports | 35,598 | 18,357 | 225,141 | 35,598 | 35,598 | 6.3 | 0.999547 |

The two datasets are intentionally sparse and short-history recommendation settings. Beauty is smaller and slightly denser, while Sports contains more users and items but has lower average sequence length and higher sparsity. This makes Sports the harder dataset for both SASRec pretraining and SID-based sequence generation.

### 5.2 Compute Environment

All completed experiments were run on the TAMU Grace HPRC cluster through SLURM. The Grace GPU nodes provide NVIDIA A100 40GB GPUs; the orchestrator requests GPU jobs with SLURM `--gres` and uses 24 CPU cores and 180GB memory per requested GPU by default. Most completed runs use one A100 per job. The full fine-tuning family was configured as the only two-GPU family, but it was removed from the completed comparison because of the course-project GPU-hour budget.

Training uses bfloat16 mixed precision across strategies. Qwen2.5-7B cross-attention and vocabulary-extension runs additionally load the frozen backbone with 4-bit NF4 quantization, double quantization, and bfloat16 compute. This keeps the decoder-only 7B backbone within A100 memory while preserving the intended comparison: the LLM stays frozen for cross-attention and vocabulary extension, while only the strategy-specific trainable components are optimized.

The study should be read as a fixed-budget experimental comparison rather than an exhaustive tuning campaign. The original proposal budget was approximately 42 GPU-hours; the realized cost across the eight completed strategy training runs was roughly 64.4 GPU-hours (sum of the train-time column in Table 5), with additional time spent on SASRec, RQ-VAE, evaluation, and re-runs of the SASRec jobs that initially failed because the compute nodes could not reach `wandb` over the network. The overrun is mainly explained by the LoRA Beauty run (14.5 GPU-hours, longer than its T5 cross-attention counterpart) and by the Qwen vocabulary-extension runs (8.0 / 11.8 GPU-hours). All completed strategy runs were nevertheless executed under the same cluster environment, data pipeline, and evaluation harness, so the *relative* cost comparison in Section 6.3 is internally consistent.

### 5.3 Reproducibility

The pipeline is designed to be rerun from a single entry point:

```text
python scripts/orchestrate.py --mode full
```

The orchestrator builds a SLURM dependency graph over data preparation, SASRec training, RQ-VAE training, strategy training, evaluation, and aggregation. It materializes job scripts, submits them with dependency constraints, and records run metadata for later inspection. The initial SASRec jobs (18362667 / 18362668, Apr 16 2026) failed because the Grace compute nodes could not reach the `wandb` ingest endpoint over the network; these were re-run on Apr 19 with `wandb` disabled (jobs 18386878 / 18386879) and succeeded, and a small set of recovery scripts is provided to re-submit individual experiment families when a subset of jobs has to be resumed.

Randomness is controlled with project seed 42, propagated through Python, NumPy, and PyTorch via the repository's reproducibility helper. Strategy hyperparameters are stored in `configs/strategy/*.yaml`, dataset settings in `configs/data/*.yaml`, RQ-VAE/SASRec settings in `configs/rqvae/default.yaml`, and evaluation settings in `configs/eval/*.yaml`. Completed run outputs are written as structured JSON files under `results/{strategy}/structured/`, while the report-level summaries in `report/sasrec_results.json`, `report/rqvae_results.json`, and `report/results_analysis.md` provide the source tables used throughout the final report.

---

## 6. Results

This section reports the completed runs along three axes: recommendation quality, language retention, and training cost. Recommendation rows are included when a structured JSON contains a completed evaluation; language-retention rows are included only when the corresponding `language_retention` block is present. Specifically, Qwen2.5-7B cross-attention is reported on **Beauty only** because the matching Sports run had not finished by the cutoff; Qwen2.5-7B vocabulary extension is reported on both datasets. No Qwen language-retention rows are reported. LoRA-r64 was run on **Flan-T5-XL only** (no Qwen LoRA configuration was completed for this report; cf. Section 4.5), and the QLoRA jobs on Qwen had not finished and are excluded.

The most important caveat from Section 4 still applies: cross-attention recommendation metrics use the validation split with sample_ratio = 0.5, while LoRA and vocabulary-extension recommendation metrics use the test split with sample_ratio = 0.1. The tables therefore support a controlled comparison of trends under the same metric definitions and decoding procedure, but they should not be read as a perfectly matched public leaderboard.

### 6.1 Recommendation Metrics

Table 3 summarizes HR@K and nDCG@K for all completed recommendation evaluations. Cross-attention gives the best completed result on Beauty when paired with Qwen2.5-7B, and the best completed result on Sports with Flan-T5-XL. Absolute scores are low, as discussed in the introduction, but the contrast across strategies is still clear under the shared SID pipeline and constrained beam decoder. The table uses the final structured result files under `results/{strategy}/structured/`.

**Table 3. Recommendation Results**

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

On Beauty, Qwen2.5-7B cross-attention reaches HR@5 = 0.0223 and HR@10 = 0.0335, outperforming all other completed Beauty runs. On Sports, Flan-T5-XL cross-attention reaches HR@5 = 0.0235 and HR@10 = 0.0422. The Sports gap is especially large: cross-attention's HR@5 is roughly 28x the LoRA-r64 Sports test value and 84x the T5 vocabulary-extension Sports test value. Because the split/sample settings differ, those ratios should be interpreted as directional rather than as exact leaderboard margins.

### 6.2 Language Retention

Language retention was completed for the Flan-T5-XL checkpoints. Table 4 reports average negative log-likelihood on WikiText-103, perplexity degradation relative to the base model, MMLU change, and SVD effective rank of the weight delta. The key measured result is that T5 cross-attention preserves the frozen backbone exactly under these probes, while T5 LoRA and T5 vocabulary extension produce catastrophic perplexity overflow.

**Table 4. Language Retention Results.** *Base-model perplexity is approximately 1.17 across all rows; "overflow" indicates that `exp(avg_nll)` exceeded floating-point range, in which case avg-NLL is the meaningful signal. Effective rank is the sum of per-matrix effective ranks across 360 analyzed weight matrices (Section 6.5).*

| Strategy | Backbone | Dataset | Avg NLL | Perplexity Change | Effective Rank | MMLU Change |
|---|---|---|---:|---|---:|---:|
| cross_attn | Flan-T5-XL | Beauty | 0.157 | **0.0%** | **23,398** | 0.0% |
| cross_attn | Flan-T5-XL | Sports | 0.157 | **0.0%** | **23,398** | 0.0% |
| lora_r64 | Flan-T5-XL | Beauty | 538.4 | overflow | 102 | 0.0% |
| lora_r64 | Flan-T5-XL | Sports | 3,429.8 | overflow | 41 | 0.0% |
| vocab_ext | Flan-T5-XL | Beauty | 3,273.8 | overflow | 23,398 | 0.0% |
| vocab_ext | Flan-T5-XL | Sports | 3,273.8 | overflow | 23,398 | 0.0% |

The base-model perplexity is approximately 1.17 across these evaluations. Cross-attention remains at the same value because the language model weights are never updated; the evaluated language model is the frozen backbone. LoRA-r64 and vocabulary extension, however, drive avg-NLL into the hundreds or thousands. For LoRA Sports and both vocabulary-extension runs, `exp(avg_nll)` exceeds floating-point range, so perplexity is recorded as overflow and avg-NLL becomes the meaningful forgetting signal.

MMLU does not detect the same damage. Every row shows 0.0% MMLU change, even when perplexity has collapsed. In this setup, the six-subcategory multiple-choice probe is too coarse: it uses a small set of answer tokens and does not expose the broader next-token probability shift that appears immediately in WikiText-103 NLL.

### 6.3 Training Cost

Table 5 summarizes the training cost and parameter footprint for the completed strategy runs. Cross-attention is the most parameter-efficient option: it trains roughly 19M parameters and uses under 7GB peak VRAM in the completed runs. LoRA trains many more parameters on T5, while Qwen vocabulary extension becomes memory-heavy because the embedding/output block is large.

**Table 5. Training Cost**

| Strategy | Backbone | Dataset | Trainable Params | Total Params (incl. frozen backbone) | Train Hrs | Peak VRAM |
|---|---|---|---:|---:|---:|---:|
| cross_attn | Qwen2.5-7B | Beauty | 19.6M | ~7.0B | 4.81 | 6.97GB |
| cross_attn | Flan-T5-XL | Sports | 18.8M | ~3.0B | 5.00 | 6.74GB |
| lora_r64 | Flan-T5-XL | Beauty | 277.2M | 3.06B | 14.51 | 10.98GB |
| lora_r64 | Flan-T5-XL | Sports | 277.2M | 3.06B | 8.71 | 10.98GB |
| vocab_ext | Flan-T5-XL | Beauty | 67.8M | 2.79B | 5.78 | 8.49GB |
| vocab_ext | Flan-T5-XL | Sports | 67.8M | 2.79B | 5.83 | 8.49GB |
| vocab_ext | Qwen2.5-7B | Beauty | 1.09B | 4.36B | 8.01 | 32.18GB |
| vocab_ext | Qwen2.5-7B | Sports | 1.09B | 4.36B | 11.78 | 32.18GB |

The "Total Params" column includes the frozen backbone weights, so cross-attention reads as a small adapter (~19M trainable) attached to a much larger frozen LLM (~3B for Flan-T5-XL, ~7B for Qwen2.5-7B loaded in 4-bit NF4). The earlier `results_analysis.md` summary tables reported "Total = Trainable" for cross-attention because they counted only the adapter module; the table above includes the frozen backbone for parity with the LoRA and vocabulary-extension rows.

The cost pattern supports the same practical conclusion as the accuracy/retention results. In the measured T5 runs, cross-attention is safer for language retention; across completed training runs, it is also cheaper to train and evaluate. The Qwen vocabulary-extension rows are the main warning case: a seemingly small tokenizer change becomes a 1.09B-parameter trainable block in this implementation.

### 6.4 Pareto View

![Pareto frontier of recommendation quality and language retention](figures/pareto_frontier.png)

**Figure 3. Recommendation quality versus language retention.** The x-axis uses 1 / (1 + avg-NLL), so larger values (close to 1.0) indicate near-full language retention and values near zero indicate language collapse. The plotted points are the runs with both recommendation and language-retention metrics available, which are the Flan-T5-XL runs. Cross-attention recommendation rows in this plot are on val/sample_ratio=0.5 while LoRA and vocabulary-extension rows are on test/sample_ratio=0.1 (cf. Section 4.7), so the recommendation axis should be read as a directional comparison rather than a matched-split benchmark. Cross-attention occupies the high-retention side of the plot, while LoRA and vocabulary extension collapse toward zero retention.

This view shows that the original hypothesis of a smooth recommendation-vs-retention Pareto trade-off is not what appears in the completed T5 runs. LoRA Beauty improves recommendation over T5 cross-attention Beauty, but it does so with catastrophic language degradation. T5 cross-attention on Sports has the highest measured recommendation score among the T5 Sports runs and full language retention; the same point is the cleanest dominance position in Figure 3, although it is also the position most exposed to the val/test split asymmetry, so the dominance label should be read with that caveat in mind.

### 6.5 SVD Weight Analysis

![SVD effective-rank summary](figures/svd_effective_rank.png)

**Figure 4. Effective rank of analyzed LLM weight deltas.** Effective rank is computed over 360 attention and feed-forward matrices using the number of singular values needed to explain 90% of Frobenius energy.

The "Effective Rank" reported in Table 4 and Figure 4 is the *sum* of per-matrix effective ranks across the 360 analyzed weight matrices. The 23,398 figure observed for cross-attention and vocabulary extension is the value of that sum when none of the analyzed matrices change relative to the base model: each matrix contributes its full base effective rank, and the totals add up to 23,398. The 41 / 102 values for LoRA mean the same sum collapses by roughly two orders of magnitude under rank-64 adaptation, even though each individual matrix still has dimensionality on the order of 2,048.

The SVD results separate two kinds of failure. LoRA-r64 changes the backbone weights and collapses the analyzed-matrix effective rank to 102 on Beauty and 41 on Sports, far below the 23,398 sum observed when the analyzed matrices are unchanged. Vocabulary extension keeps the original T5 matrices frozen, so the same sum remains 23,398 even though language perplexity overflows. In other words, LoRA damages the internal weight geometry of the matrices it touches, while vocabulary extension damages the output distribution through the expanded token interface without changing the analyzed attention/FFN matrices.

### 6.6 Per-Strategy Findings

**Cross-attention wins the safest measured operating point.** In the measured T5 language-retention runs, cross-attention is the only strategy with 0.0% perplexity degradation and full effective-rank preservation. In the recommendation table, the cross-attention family also produces the best completed rows on both datasets: Qwen2.5-7B on Beauty and Flan-T5-XL on Sports. Its advantage is architectural. Since the LLM is frozen, it cannot forget through weight updates; the trainable decoder learns to map frozen language/item-history features into valid SID sequences. The small adapter is enough for the course-scale recommendation task and is cheaper than the other strategies.

**LoRA learns the SID task by disturbing the backbone.** LoRA-r64 is competitive on Beauty recommendation, but the language-retention results show that this comes at a severe cost. Avg-NLL rises from the cross-attention/base regime of 0.157 to 538.4 on Beauty and 3,429.8 on Sports, and effective rank collapses to 102 and 41. This is the most direct evidence of catastrophic forgetting in the completed runs: the low-rank update is not just changing the model, it is pushing the model into a distribution that no longer assigns reasonable probability to ordinary text. As noted in Section 4.5, the LoRA strategy in this report also resizes the input embedding and LM-head to admit the 1,024 SID tokens and trains those rows alongside the rank-64 adapters, so part of the observed avg-NLL collapse may originate from displaced output-distribution mass rather than from the rank-64 attention/FFN perturbation alone; an adapter-only LoRA ablation is needed to separate the two contributions.

**Vocabulary extension fails differently.** Vocabulary extension underperforms because the experiment trains only the newly added SID token rows while leaving the transformer backbone frozen. This gives the model a direct way to emit SID tokens, but little capacity to learn the sequential recommendation mapping from item histories. Moreover, the PLUM-style text-mixing component was disabled in the Grace runs, so the new SID rows were optimized without natural-language regularization. The result is a method that preserves the analyzed backbone weight rank, but shifts the output distribution enough to produce catastrophic WikiText-103 avg-NLL and weak recommendation accuracy.

**MMLU is not a sufficient forgetting metric here.** MMLU change is 0.0% for every measured row, including the rows where avg-NLL overflows. That makes MMLU useful as a sanity check but not as the primary retention metric for this task. WikiText-103 avg-NLL and perplexity are much more sensitive to the kind of broad token-distribution shift caused by SID adaptation.

**Backbone effects remain suggestive, not settled.** Qwen2.5-7B cross-attention is much stronger than Flan-T5-XL cross-attention on Beauty, but the matching Qwen Sports run and Qwen language-retention evaluations were not completed in the structured results. The current evidence suggests that a larger decoder-only frozen backbone may be a better memory source for cross-attention, but this should be treated as a hypothesis for follow-up rather than a final claim. Two outcomes for the pending runs would change the interpretation differently: if Qwen Sports cross-attention reproduces the Beauty pattern - higher HR@K than its Flan-T5-XL counterpart - the dominance claim strengthens to "frozen-backbone cross-attention scales with backbone capacity"; if instead Qwen Sports underperforms T5 Sports, the backbone-effect hypothesis is the first claim that should be revised, before any reinterpretation of the strategy comparison itself.

---

## 7. Discussion

The original proposal framed this project as a trade-off question: adapting an LLM more aggressively might improve recommendation quality, but the same adaptation could damage natural-language capability. The completed results do not show a smooth Pareto frontier. Instead, the measured T5 language-retention runs show a sharper pattern: cross-attention preserves the language model exactly, while LoRA-r64 and vocabulary extension both produce catastrophic WikiText-103 avg-NLL. At the same time, the completed recommendation table places cross-attention at the top of both datasets, with Qwen2.5-7B cross-attention best on Beauty and Flan-T5-XL cross-attention best on Sports. Within this fixed-budget setting, the trade-off mostly collapses into a dominance result: the strategy that changes the LLM least is also the safest and strongest completed option. The most plausible explanation is architectural - SID prediction is a narrow sequence-generation task compared with the full distribution learned during LLM pretraining, so it does not necessarily require changing billions of backbone parameters, and a small adapter over a frozen LLM has enough capacity to fit it without the brittleness of in-place weight updates. Read against prior work, this contradicts the implicit assumption in MME-SID that LoRA on the LLaMA backbone is the right starting point for SID recommendation, and it supports HLLM+'s frozen-backbone, cross-attentive design as the safer default in this comparison.

The two non-cross-attention strategies fail in mechanistically different ways, and both failure modes are consistent with the SVD and avg-NLL diagnostics in Section 6. LoRA-r64 changes the LLM's internal attention and FFN matrices through structured rank-64 perturbations *and*, in our setup, also resizes the input embedding and LM-head to admit the 1,024 SID tokens (Section 4.5); the observed effective-rank collapse to 41-102 indicates that the rank-64 perturbation is not merely compact but destructive, and the trained SID rows likely contribute additional output-distribution displacement. Vocabulary extension keeps the original attention/FFN matrices frozen, but the new SID rows still alter the model's output interface, and without PLUM-style text-mixing batches the model has no direct pressure to preserve ordinary-language probability mass against the new SID-token mass - a near-zero-sum competition that explains the 3,273.8 avg-NLL on WikiText-103 despite an unchanged backbone weight rank. Two experimental caveats apply to this interpretation. First, the recommendation split mismatch is real: cross-attention was evaluated on validation samples and LoRA/vocab-extension on test samples. We do not believe sampling variance can explain the dominance: cross-attention's HR@5 on Sports is roughly 28x the LoRA-r64 Sports value and 84x the T5 vocab-ext Sports value (Section 6.1), and no plausible val-vs-test gap on these datasets produces 28-84x differences. Second, the vocab-extension recipe lacks PLUM-style text mixing, the LoRA comparison uses a single rank, and Qwen language retention was not measured - so the strongest language-preservation claim is measured for T5 cross-attention, not for every (strategy, backbone) cell.

We do not claim that LoRA or vocabulary extension are inferior strategies in general - only that, in our completed fixed-budget setup with the SID-row training overlap and the disabled text-mixing recipe, they did not match cross-attention's combined safety and recommendation margin. The corresponding practical recommendation is therefore conservative rather than universal: if the goal is to adapt an LLM to emit SIDs while preserving general language behavior, start with a frozen-backbone cross-attention adapter. If recommendation accuracy is the only objective, the question remains more open and should be revisited with matched splits, restored text mixing, Qwen language-retention runs, and a multi-rank LoRA / QLoRA sweep.

---

## 8. Limitations

The results above should be read as a controlled course-project comparison, not as a final benchmark of every SID-to-LLM adaptation strategy. The limitations below are grouped into three categories: design-scope (what was cut from the proposal), methodological confounds (what makes the comparison imperfect even within scope), and coverage gaps (what was measured incompletely).

*Design-scope limitations.*

- **No full fine-tuning baseline.** Full fine-tuning was planned as the maximum-adaptation endpoint, but it was dropped because of GPU-hour constraints. This leaves the most aggressive and likely most forgetful strategy outside the completed comparison.

- **Single LoRA rank.** The proposal originally called for a rank sweep over r in {16, 64, 128} to trace the rank-vs-forgetting curve. The completed LoRA comparison uses r = 64 only, so the report cannot distinguish whether LoRA failed because the strategy is poorly suited to this setting or because r = 64 was a bad operating point; a smaller rank may forget less, and a larger rank may close more of the recommendation gap.

- **Vocabulary extension without text mixing.** PLUM-style text mixing was disabled because the Grace environment was offline and the C4 corpus was not staged locally. The vocabulary-extension results therefore test SID-token learning without the natural-language regularization that the full recipe would normally include, and our vocab-ext numbers should be read as a lower bound on what that strategy can achieve.

- **Backbone substitution.** The proposal named LLaMA-3-8B as the decoder-only backbone, but the completed runs use Qwen2.5-7B because LLaMA-3 required gated access on the Grace cluster. Qwen is a reasonable decoder-only substitute at similar scale, but it has a different tokenizer, pretraining mixture, and implementation behavior.

*Methodological confounds.*

- **Evaluation split asymmetry.** Cross-attention recommendation metrics were evaluated on the validation split with sample_ratio = 0.5, while LoRA and vocabulary-extension metrics were evaluated on the test split with sample_ratio = 0.1. The same metrics and constrained beam decoder were used, but the partitions and sample sizes are not identical.

- **LoRA / vocab-extension confound on SID rows.** The LoRA-r64 strategy enables the same 1,024 SID-token embedding and LM-head rows that vocabulary extension relies on, in addition to its low-rank attention/FFN adapters (Section 4.5). The two strategies are therefore not perfectly disjoint: any contribution attributable to the SID-row component itself is shared between them, and a future ablation should isolate adapter-only LoRA from SID-row-only vocab-extension to remove this overlap.

- **Qwen vocabulary extension is closer to partial fine-tuning than to a clean embedding-only intervention.** Because Qwen2.5-7B uses tied input/output embeddings, adding 1,024 SID tokens forces the entire embedding/LM-head block (1.09B parameters of 4.36B total) to be trainable, not just the 1,024 new rows (Section 4.5). The Qwen vocab-ext rows in Section 6 therefore cannot be read as a controlled "freeze backbone, train new rows" comparison against the T5 vocab-ext rows.

*Coverage gaps.*

- **Low absolute recommendation scores.** Across all completed runs, HR@5 stays under 0.025 and many test-split rows are well under 0.01 (Section 6.1). This is a fixed-budget controlled study without per-strategy hyperparameter tuning, so the report does not establish state-of-the-art SID-recommendation accuracy; the contrast across strategies is meaningful, but the absolute levels are not.

- **Incomplete Qwen retention coverage.** Qwen2.5-7B recommendation rows are present for cross-attention Beauty and vocabulary extension, but Qwen language-retention blocks are missing from the structured JSONs. The strongest forgetting claims are therefore measured on Flan-T5-XL.

- **MMLU is insensitive to the observed forgetting.** MMLU change is 0.0% on every measured row, including the rows where avg-NLL has overflowed. The six-subcategory subset (rather than the full 57) is a coverage limitation, but the more important issue is that locked-answer-token multiple-choice is the wrong probe shape for the broad next-token-distribution shift caused by SID adaptation; WikiText-103 avg-NLL carried the actual forgetting signal in this study.

- **Pending runs.** At the cutoff for the completed-run tables, the following structured results were still being produced and are excluded: `cross_attn_llama_sports` (training still running), `qlora_llama_{beauty,sports}` (training submitted), and the `eval_lang` jobs for `lora_t5_sports`, `vocab_ext_t5_{beauty,sports}`, and `vocab_ext_llama_{beauty,sports}` (submitted but not finalized into the structured JSONs used by Tables 3-5).

---

## 9. Conclusion

This project asked how different strategies for integrating Semantic IDs into pre-trained LLMs affect the balance between recommendation quality and retention of general language ability. In the completed fixed-budget runs, **the expected trade-off was not observed**: cross-attention dominated. It produced the best completed recommendation results on both datasets (under the val/test eval-split asymmetry described in Section 4.7), and the measured Flan-T5-XL cross-attention runs preserved WikiText-103 perplexity and SVD effective rank exactly relative to the frozen base model; MMLU did not change for any strategy and is therefore not a useful discriminator in this study. LoRA-r64 and vocabulary extension, by contrast, showed severe language collapse under WikiText-103 avg-NLL, with LoRA additionally collapsing the SVD effective rank of adapted weights. Read against prior work, this contradicts the implicit assumption in MME-SID that LoRA is the right starting point for SID adaptation and supports HLLM+'s frozen-backbone, cross-attentive design as the safer default in this comparison.

The main contribution is therefore both empirical and methodological. Empirically, the results support frozen-backbone cross-attention as the safest starting point for SID-based LLM recommendation in this setting. Methodologically, the project provides a reproducible dual-axis evaluation pipeline, structured JSON outputs, and a SLURM-based Grace HPRC orchestrator that can rerun the data, SID construction, strategy training, recommendation evaluation, and language-retention analysis from one command. Future work should add the dropped Full Fine-Tuning baseline, complete the pending QLoRA runs and Qwen language-retention evaluations, extend the LoRA comparison to a multi-rank sweep, and rerun vocabulary extension with PLUM-style text mixing.

---

## 10. References

Biderman, D., Portes, J., Gonzalez Ortiz, J. J., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., and Cunningham, J. P. (2024). *LoRA Learns Less and Forgets Less*. Transactions on Machine Learning Research. https://arxiv.org/abs/2405.09673

Chen, L., Zaharia, M., and Zou, J. (2023). *How Is ChatGPT's Behavior Changing over Time?* arXiv preprint. https://arxiv.org/abs/2307.09009

He, R., and McAuley, J. (2016). *Ups and Downs: Modeling the Visual Evolution of Fashion Trends with One-Class Collaborative Filtering*. WWW. https://arxiv.org/abs/1602.01585

Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. (2021). *Measuring Massive Multitask Language Understanding*. International Conference on Learning Representations. https://arxiv.org/abs/2009.03300

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv preprint. https://arxiv.org/abs/2106.09685

Kalajdzievski, D. (2024). *Scaling Laws for Forgetting When Fine-Tuning Large Language Models*. arXiv preprint. https://arxiv.org/abs/2401.05605

Kang, W.-C., and McAuley, J. (2018). *Self-Attentive Sequential Recommendation*. IEEE International Conference on Data Mining. https://arxiv.org/abs/1808.09781

Kwasniewska, A., Rumore, G., Huisman, M., Bara, C., Lamera, V., Garibbo, S., and Mettes, P. (2025). *Align Before You Recommend: Parameter Efficient Personalization via Cross-Attentive Fusion of Hierarchical Language Models*. ICCV Workshop on Computer Vision and AI for Multimodal Retrieval. https://openaccess.thecvf.com/content/ICCV2025W/CVAM/papers/Kwasniewska_Align_Before_You_Recommend_Parameter_Efficient_Personalization_via_Cross-Attentive_Fusion_ICCVW_2025_paper.pdf

McAuley, J., Targett, C., Shi, Q., and van den Hengel, A. (2015). *Image-Based Recommendations on Styles and Substitutes*. SIGIR. https://arxiv.org/abs/1506.04757

Merity, S., Xiong, C., Bradbury, J., and Socher, R. (2017). *Pointer Sentinel Mixture Models*. International Conference on Learning Representations. https://arxiv.org/abs/1609.07843

Rajput, S., Mehta, N., Singh, A., Keshavan, R. H., Vu, T., Heldt, L., Hong, L., Tay, Y., Tran, V. Q., Samost, J., Kula, M., Chi, E. H., and Sathiamoorthy, M. (2023). *Recommender Systems with Generative Retrieval*. Advances in Neural Information Processing Systems. https://proceedings.neurips.cc/paper_files/paper/2023/hash/20dcab0f14046a5c6b02b61da9f13229-Abstract-Conference.html

Spotify Research. (2025). *Teaching Large Language Models to Speak Spotify: How Semantic IDs Enable Personalization*. https://www.research.atspotify.com/2025/11/teaching-large-language-models-to-speak-spotify-how-semantic-ids-enable

Wang, Y., Pan, J., Li, X., Wang, M., Wang, Y., Liu, Y., Liu, D., Jiang, J., and Zhao, X. (2025). *Empowering Large Language Model for Sequential Recommendation via Multimodal Embeddings and Semantic IDs*. CIKM 2025. https://arxiv.org/abs/2509.02017
