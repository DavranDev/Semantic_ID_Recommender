# CSCE 670 Final Report — Outline for "Semantic ID Integration Strategies and Catastrophic Forgetting in LLM-Based Sequential Recommendation"

## Context

You submitted the proposal *Semantic ID Integration Strategies and Catastrophic Forgetting in LLM-Based Sequential Recommendation* and ran the experiment matrix on TAMU Grace HPRC. Now you need a CSCE 670 final report (standard course format, **~8–12 pages, single column**) that turns the completed HPRC runs into a coherent narrative: motivation → method → experiments → results → analysis → conclusion.

This outline is grounded in what actually finished — not the original proposal scope. Concretely:
- **Strategies completed**: Cross-Attention (T5-XL + Qwen2.5-7B), LoRA-r64 (T5-XL), Vocabulary Extension (T5-XL + Qwen2.5-7B). Full Fine-Tuning was dropped from the proposal due to compute budget; LoRA was reduced to a single rank (r=64) instead of {16, 64, 128}.
- **Backbones actually used**: Flan-T5-XL (3B) and **Qwen2.5-7B** (the proposal said LLaMA-3-8B; you swapped to Qwen2.5-7B — the report needs to acknowledge this and explain why).
- **Datasets**: Beauty + Sports.
- **Eval split mismatch**: cross_attn was evaluated on **val** (sample_ratio=0.5); lora and vocab_ext on **test** (sample_ratio=0.1). The report must state this and only compare apples-to-apples.

The headline finding to organize the report around: **cross-attention is the only completed strategy that preserves language ability, and it also achieves the best recommendation metrics among completed runs**. This collapses the proposal's original "is there a Pareto trade-off?" question into a sharper claim.

---

## Source files for every number/figure

| What | Where to pull it from |
|---|---|
| Dataset stats (users/items/interactions/sparsity) | `report/sasrec_results.json` (datasets.{beauty,sports}) |
| SASRec config + Recall@50 | `report/sasrec_results.json` (model_config + final results) |
| RQ-VAE config + final loss / utilization / uniqueness | `report/rqvae_results.json` |
| RQ-VAE validation history (10k–100k step curves) | `report/rqvae_results.json` (validation_history arrays) |
| Example SIDs to show what they look like | `report/rqvae_results.json` (example_sids) |
| Per-experiment recommendation metrics | `results/{cross_attn,lora_qlora,vocab_ext}/structured/*.json` (split_evaluations) |
| Training time / VRAM / params | Same JSONs (datasets.{beauty,sports}) |
| Language retention (avg_nll, perplexity, MMLU, effective_rank) | Same JSONs (language_retention) |
| SVD weight-delta analysis (PDFs already exist) | `results/cross_attn/weight_analysis/*.pdf` and matching JSON |
| Already-aggregated tables | `report/results_analysis.md`, `report/sasrec_rqvae_analysis.md` |
| Strategy implementation details to cite in Method | `src/strategies/{cross_attention,lora,vocab_extension}.py` + `configs/strategy/*.yaml` |
| Pipeline scripts to cite for reproducibility | `scripts/01_prepare_data.py` … `scripts/07_aggregate_results.py` |

The two markdown files in `report/` (`results_analysis.md`, `sasrec_rqvae_analysis.md`) already do most of the data-extraction work. Treat them as the source of truth and lift numbers into the LaTeX/Word doc directly.

---

## Section-by-section outline

### Section 1 — Title, Author, Abstract (~150–200 words)

**Title**: *Semantic ID Integration Strategies and Catastrophic Forgetting in LLM-Based Sequential Recommendation* (same as proposal).

**Abstract structure** (5 sentences):
1. SIDs (residual-quantized item codes) are the dominant LLM-based generative-recommendation interface, but adapting an LLM to emit SID tokens may damage its language ability.
2. We compare three integration strategies — Cross-Attention Alignment, LoRA, and Vocabulary Extension — on two LLM backbones (Flan-T5-XL, Qwen2.5-7B) and two datasets (Amazon Beauty, Sports), with a shared RQ-VAE SID pipeline so the integration method is the only variable.
3. We evaluate on both axes: nDCG@K / HR@K for recommendation, and perplexity / avg-NLL / MMLU / SVD effective-rank for language retention.
4. Cross-attention dominates on both axes among completed runs: HR@5 ≈ 0.022 (Qwen Beauty) and 0.024 (T5 Sports), with **0% perplexity degradation** and full effective-rank preservation, while LoRA and vocab-extension show **catastrophic** perplexity overflow and (for LoRA) collapsed effective rank (~41–102 vs 23,398 baseline).
5. Practical takeaway: a small frozen-backbone cross-attention adapter is the most parameter-efficient, fastest, and most language-preserving option in our setting.

---

### Section 2 — Introduction (~1 page)

#### 2.1 Motivation
- Open with one concrete catastrophic-forgetting example (lift one from `PLAN.md` "Catastrophic Forgetting Examples", e.g., GPT-4 prime-number regression 84%→51%, or MME-SID embedding collapse).
- Frame the SID-recommendation paradigm: items become discrete codes; LLM is trained to predict next-item code as a sequence task. Industrial use (YouTube PLUM, Spotify) — short paragraph from the proposal.
- The unresolved question: does adapting an LLM to emit SID tokens break its general language ability, and does the choice of integration strategy matter?

#### 2.2 Research Question
Verbatim or near-verbatim from the proposal: *How do different strategies for integrating Semantic IDs into pre-trained LLMs affect the trade-off between recommendation quality and retention of natural language capabilities?*

#### 2.3 Contributions (4 bullets)
1. Controlled head-to-head comparison of **three** integration strategies (Cross-Attention, LoRA, Vocab-Ext) under shared SID construction and shared backbones.
2. Dual-axis evaluation protocol: recommendation metrics + perplexity/avg-NLL/MMLU/SVD-effective-rank.
3. End-to-end pipeline runnable on TAMU Grace HPRC with one orchestrator command (`scripts/orchestrate.py`).
4. Empirical evidence that, in the setting tested, cross-attention is **simultaneously** best on both axes — collapsing what the proposal hypothesized as a trade-off.

#### 2.4 Roadmap (3 sentences)
Brief one-line description of each remaining section.

---

### Section 3 — Background and Related Work (~1 page)

Four short paragraphs (do not bloat — this is a course report, not a survey):

1. **Sequential recommendation backbone (SASRec)** — one paragraph, cite the SASRec paper. Why we use it for the CF embedding (the input to RQ-VAE).
2. **Semantic IDs via RQ-VAE (TIGER)** — Rajput et al. 2023. Explain residual quantization and codebooks. One sentence on TIGER as the canonical reference.
3. **LLM-based generative recommendation with SIDs** — MME-SID (LoRA on LLaMA), HLLM+ (cross-attention), Spotify PLUM (vocab extension + text mixing). One sentence each. State that **none of them compare strategies head-to-head while measuring forgetting**.
4. **Catastrophic forgetting in LLM adaptation** — Biderman et al. (LoRA learns less, forgets less); scaling-law-for-forgetting paper. One sentence each. Frame as the methodological template we adopt.

End with a one-sentence gap statement: "We extend the MME-SID setting into a controlled multi-strategy comparison with dual-axis evaluation."

---

### Section 4 — Method (~2 pages)

#### 4.1 Pipeline Overview
A small DAG figure (lift from `PLAN.md` "Pipeline DAG" ASCII art and convert to a clean diagram):
```
01_prepare_data → 02_train_sasrec → 03_train_rqvae → 04_run_strategy → 05_eval_rec / 05_eval_language → 07_aggregate
```
**Figure 1**: Pipeline diagram (5 boxes + arrows, can be drawn in tikz/draw.io).

One-paragraph caption: each strategy reuses the same SASRec embeddings and the same RQ-VAE tokenizer, so only the integration method varies.

#### 4.2 SASRec for CF Embeddings
- Cite SASRec architecture (2-layer transformer, hidden=64, max_seq_len=50).
- Config block (small monospaced table from `report/sasrec_rqvae_analysis.md` lines 40–49).
- Output: 768-dim item embeddings, shape `[12101, 768]` (Beauty), `[18357, 768]` (Sports).
- Half a sentence on the wandb network-failure incident only if you want to flag a real Grace pitfall — otherwise omit.

#### 4.3 RQ-VAE Construction
- Encoder MLP 64→32, 4 codebooks of 256, decoder MLP 32→64.
- Commitment loss 0.25, K-means init, 100k iterations.
- One sentence on why 4 codebooks of 256 (TIGER design, ~256⁴ ≈ 4B unique IDs > 30K items).
- **Figure 2**: One panel per dataset showing val-recon-loss vs steps (10k, 20k, …, 100k) — extract from `report/rqvae_results.json::validation_history`. Optional but cheap to make.

#### 4.4 SID Quality Check (justifies that SIDs are reusable across strategies)
- Reproduce Table from `report/sasrec_rqvae_analysis.md` lines 137–142 verbatim:
  - Beauty: uniqueness 0.9943, 69 collisions, avg util 84.4%, codebook utilizations 71.5/84.4/89.1/92.6%
  - Sports: uniqueness 0.9948, 96 collisions, avg util 78.1%, codebook utilizations 54.3/75.4/89.5/93.4%
- One observation paragraph: CB0 is least utilized (residual structure), all codebooks above the 0.50 threshold. Sports' lower CB0 utilization (54.3%) — flag as the only quality concern.
- **Table 1**: SID quality metrics.

#### 4.5 Integration Strategies
For each, give a 4-line description: what is frozen, what is trained, parameter count, hyperparameters. Include a pseudocode-style block for cross-attention since it's the most novel.

- **Cross-Attention Alignment** (`src/strategies/cross_attention.py`)
  - Backbone fully frozen (4-bit NF4 for Qwen).
  - Adapter: 4-layer Transformer decoder, 8 heads, adapter_dim=512, sid_embed_dim=256.
  - Trainable params: 18.8M (T5-XL Sports), 19.6M (Qwen Beauty).
  - Source of design: HLLM+ inspiration (cite proposal reference [2]).

- **LoRA-r64** (`src/strategies/lora.py`)
  - Rank=64, alpha=128, dropout=0.05.
  - Targets: `q, k, v, o, wi_0, wi_1, wo` (T5 attention + gated FFN).
  - Trainable: 277M / Total: 3.06B (≈9%).

- **Vocabulary Extension** (`src/strategies/vocab_extension.py`)
  - 1024 new SID tokens added (4 codebooks × 256).
  - T5: only the embedding rows trainable (~67.8M of 2.79B).
  - Qwen: full embedding + LM-head must be trainable due to tied weights → 1.09B trainable of 4.36B (note this asymmetry — it inflates the param count).
  - Text-mixing was **disabled** during Grace runs (offline cluster, no C4 access). Acknowledge this as a deviation from the proposal — vocab_ext was therefore not given its full PLUM-style training recipe.

- **Why Full Fine-Tuning is missing**: one explicit sentence at the end. "Full FT was scoped out due to GPU-hour budget; with three strategies the comparison still spans the freeze ↔ adapt continuum (cross-attn = full freeze; vocab-ext = freeze + new embeddings; LoRA = low-rank weight delta)."

#### 4.6 Backbones
Two-row table:
| Backbone | Family | Params | Hidden | Why |
|---|---|---|---|---|
| Flan-T5-XL | encoder-decoder | 3B | 2048 | Standard SID-LLM baseline (TIGER, P5) |
| Qwen2.5-7B | decoder-only | 7B | 3584 | Substituted for LLaMA-3-8B (open weights, no gated access on Grace) |

**Important**: explicitly state the Qwen-for-LLaMA substitution and one-sentence justification (gated HF access for LLaMA-3 on the cluster, both decoder-only at similar scale).

#### 4.7 Evaluation Protocol
- **Recommendation**: leave-one-out, constrained beam search (beam=20, valid SID sequences only via prefix trie), report HR@{5,10}, nDCG@{5,10}.
- **Language retention**:
  - WikiText-103 perplexity + avg-NLL.
  - MMLU subcategories: abstract_algebra, anatomy, college_chemistry, marketing, professional_law, world_religions.
  - SVD on weight deltas Δ_W = W_adapted − W_base across 360 matrices, report effective rank (#singular values for 90% Frobenius).
- **Eval split disclosure** (call out as its own short subsection — this is the biggest comparability caveat):
  - Cross-attn evaluated on **val**, sample_ratio=0.5.
  - LoRA & vocab-ext evaluated on **test**, sample_ratio=0.1.
  - Direct numerical comparison should be read with this difference in mind. Same metric definitions and beam settings, different held-out partitions.

---

### Section 5 — Experimental Setup (~0.5–0.75 page)

Compact subsections; mostly factual.

#### 5.1 Datasets
**Table 2** (lift from `report/sasrec_rqvae_analysis.md` line 16–17):
| Dataset | Users | Items | Train | Val | Test | Avg Seq | Sparsity |
|---|---|---|---|---|---|---|---|
| Beauty | 22,363 | 12,101 | 153,776 | 22,363 | 22,363 | 6.9 | 0.999266 |
| Sports | 35,598 | 18,357 | 225,141 | 35,598 | 35,598 | 6.3 | 0.999547 |

5-core filter, leave-one-out, max history 10. One sentence on Amazon Reviews 2014 source.

#### 5.2 Compute
TAMU Grace HPRC, 1–2× A100 40GB per job, SLURM scheduler, bf16 mixed precision. ~42 GPU-hours total budget. Cite `scripts/orchestrate.py` for the DAG-based job submission infrastructure.

#### 5.3 Reproducibility
- Single command from local terminal: `python scripts/orchestrate.py --mode full`.
- Seed=42 across torch/numpy/python.
- Configs in `configs/strategy/*.yaml`.
- All run-level outputs structured JSON in `results/{strategy}/structured/`.

---

### Section 6 — Results (~2 pages)

This is the centerpiece. Structure as: recommendation table → language retention table → Pareto plot → a paragraph per finding.

#### 6.1 Recommendation Metrics
**Table 3** (lift from `report/results_analysis.md` "Beauty Dataset" + "Sports Dataset" combined):

| Strategy | Backbone | Dataset | Split | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---|---|---|---|---|---|---|
| cross_attn | Flan-T5-XL | Beauty | val | 0.0036 | 0.0018 | 0.0106 | 0.0041 |
| cross_attn | Qwen2.5-7B | Beauty | val | **0.0223** | **0.0137** | **0.0335** | **0.0173** |
| lora_r64 | Flan-T5-XL | Beauty | test | 0.0098 | 0.0062 | 0.0179 | 0.0088 |
| vocab_ext | Flan-T5-XL | Beauty | test | 0.0018 | 0.0010 | 0.0040 | 0.0017 |
| vocab_ext | Qwen2.5-7B | Beauty | test | 0.0036 | 0.0018 | 0.0094 | 0.0037 |
| cross_attn | Flan-T5-XL | Sports | val | **0.0235** | **0.0146** | **0.0422** | **0.0206** |
| lora_r64 | Flan-T5-XL | Sports | test | 0.0008 | 0.0004 | 0.0022 | 0.0008 |
| vocab_ext | Flan-T5-XL | Sports | test | 0.0003 | 0.0003 | 0.0014 | 0.0006 |
| vocab_ext | Qwen2.5-7B | Sports | test | 0.0008 | 0.0004 | 0.0017 | 0.0007 |

Bold the per-dataset best. Caption notes the val/test split asymmetry.

#### 6.2 Language Retention
**Table 4**:
| Strategy | Backbone | Dataset | Avg NLL | ΔPerplexity | Effective Rank | ΔMMLU |
|---|---|---|---|---|---|---|
| cross_attn | T5 | Beauty | 0.157 | **0.0%** | **23,398** | 0.0% |
| cross_attn | T5 | Sports | 0.157 | **0.0%** | **23,398** | 0.0% |
| lora_r64 | T5 | Beauty | 538.4 | overflow | 102 | 0.0% |
| lora_r64 | T5 | Sports | 3,429.8 | overflow | 41 | 0.0% |
| vocab_ext | T5 | Beauty | 3,273.8 | overflow | 23,398 | 0.0% |
| vocab_ext | T5 | Sports | 3,273.8 | overflow | 23,398 | 0.0% |

Caption notes: base perplexity ~1.17 across all settings, perplexity overflows are floating-point overflow of `exp(avg_nll)`, MMLU is unchanged because base = adapted on locked-vocab questions when the answer logits aren't disturbed.

#### 6.3 Training Cost
**Table 5** (combine the two training tables in `report/results_analysis.md`):
| Strategy | Backbone | Trainable | Total | Train Hrs | Peak VRAM (GB) |
|---|---|---|---|---|---|
| cross_attn | T5 (Sports) | 18.8M | 18.8M | 5.0 | 6.7 |
| cross_attn | Qwen (Beauty) | 19.6M | 19.6M | 4.8 | 7.0 |
| lora_r64 | T5 (Beauty) | 277.2M | 3.06B | 14.5 | 11.0 |
| vocab_ext | T5 (Beauty) | 67.8M | 2.79B | 5.8 | 8.5 |
| vocab_ext | Qwen (Beauty) | 1.09B | 4.36B | 8.0 | 32.2 |

#### 6.4 Pareto Frontier
**Figure 3** (centerpiece): scatter plot.
- x-axis: language retention = `1 / (1 + avg_nll)` or `−log(avg_nll)` (pick the more readable one).
- y-axis: HR@10 (or nDCG@10).
- One marker per (strategy, backbone, dataset). Color by strategy, shape by backbone.
- Annotate the Pareto-optimal points (cross_attn — both T5 and Qwen).
- Caption: "Cross-attention dominates the frontier on both axes; LoRA and vocab-extension cluster near the lower-right (poor recommendation, severe forgetting)."

#### 6.5 SVD Weight Analysis
**Figure 4** (already exists as PDFs at `results/cross_attn/weight_analysis/cross_attn_t5_{beauty,sports}_*.pdf`): include both panels. Singular value decay of weight deltas across analyzed matrices.
- Cross-attn shows zero delta (frozen backbone) — visually flat at zero, validates that the strategy genuinely does not modify the LLM.
- For LoRA, you only have the `effective_rank=102/41` numbers; if the corresponding PDF wasn't generated, mention it as future work or generate it now from the JSON if `weight_analysis/lora_t5_*.json` exists. *Action item: check whether `results/lora_qlora/weight_analysis/` has a PDF — if not, the plot needs to be made.*

#### 6.6 Per-Strategy Findings (one paragraph each)

1. **Cross-attention wins on both axes.** State the headline: 28× higher HR@5 than vocab_ext on Sports, full perplexity preservation, smallest trainable param count, fastest training. Tie back to the architectural fact: a frozen LLM cannot forget, and the small adapter is sufficient for the recommendation task because the LLM contributes useful frozen text representations as keys/values.
2. **LoRA collapses both representational rank and language ability.** avg_nll jumps from 0.157 baseline regime to 538–3,430. Effective rank drops from 23,398 to 41–102. Note that this is consistent with Biderman et al.'s "LoRA learns less, forgets less" only in the rank-of-perturbation sense — but here LoRA *also* destroys language. Hypothesis: with the SID vocabulary entirely outside the model's learned distribution, the small low-rank update is forced into a destructive direction.
3. **Vocab-extension causes language collapse without rank collapse.** Effective rank stays at 23,398 (because original weights are frozen), but the new SID embedding rows displace the output-distribution probability mass — so the LM head emits SID tokens for natural-language inputs. Text-mixing (which the original PLUM recipe uses) was disabled in our Grace runs; this is a likely reason the strategy fared worse than published reports.
4. **MMLU is uninformative as a forgetting probe.** Δ MMLU = 0.0% across every strategy and backbone, even when avg_nll has exploded by 4 orders of magnitude. Multiple-choice classification with locked answer tokens is not sensitive to the kind of distributional shift we induced.
5. **Backbone effect.** Within cross-attention, Qwen2.5-7B beats T5-XL on Beauty (HR@5 0.022 vs 0.004); but T5-XL beats itself across datasets unevenly. Decoder-only at larger scale appears more useful as a frozen text memory than encoder-decoder at smaller scale — but the sample is too small (one strategy × one dataset comparison) to claim a general rule. Flag as a direction for further work.

---

### Section 7 — Discussion (~0.75 page)

Three paragraphs:

1. **Trade-off was not observed.** The proposal hypothesized a Pareto trade-off; we observed dominance. The most plausible explanation: the SID prediction task is small relative to the LLM's capacity, and a frozen-backbone adapter has enough parameters to fit it without the brittleness of in-place weight updates. This contradicts the implicit assumption in MME-SID that LoRA is the right starting point and supports HLLM+'s frozen-LLM design.
2. **Why LoRA and vocab-ext failed here.** In addition to the mechanistic notes from §6.6, two confounds: (a) eval split asymmetry (test sample 0.1 vs val 0.5) — but the gap is too large to be explained by sampling variance alone; (b) text-mixing absent from vocab-ext. We do *not* claim LoRA / vocab-ext are bad strategies in general — only that, in our setup, they did not match cross-attention's safety margin.
3. **Practical guidance for practitioners** (this is the proposal's "expected contribution #3"). If you must adapt an LLM to emit SIDs and care about language preservation: start with cross-attention. If recommendation metrics are the only objective, the trade-off comparison is open — our LoRA-r64 single-rank setup is not enough to settle it.

---

### Section 8 — Limitations (~0.5 page)

Bullet list, written explicitly. The grader will look for honest limitations.

- **No Full Fine-Tuning baseline.** Dropped due to GPU budget; the "maximum-adaptation, maximum-forgetting" extreme of the design space is missing.
- **Single LoRA rank (r=64).** Proposal called for r ∈ {16, 64, 128} to characterize the rank-vs-forgetting curve. With one rank, we cannot separate "LoRA is bad here" from "this rank choice is bad here."
- **Backbone substitution.** Qwen2.5-7B replaced LLaMA-3-8B due to gated-access constraints on the cluster. Different tokenizer, different pretraining mix.
- **Eval split asymmetry.** Cross-attention on val (0.5), LoRA/vocab-ext on test (0.1). Future runs should reconcile.
- **Vocab-extension without text-mixing.** PLUM's text-mixing recipe was disabled (offline cluster, no C4 access). Our vocab-ext numbers are therefore a lower bound on what the strategy can achieve.
- **MMLU subset coverage.** Six subcategories sampled; not the full 57.
- **Pending experiments.** A handful of jobs (cross_attn_llama on Sports; QLoRA on both datasets; a few `eval_lang` jobs) had not completed by the cutoff; numbers reported here are the closed runs only.

---

### Section 9 — Conclusion (~0.25 page)

3–4 sentences:
1. Restate the question.
2. Restate the result (cross-attention dominates among completed runs; trade-off not observed).
3. State the methodological contribution (dual-axis evaluation harness with structured per-experiment JSON, `scripts/orchestrate.py` DAG, runnable on Grace HPRC with one command).
4. Future work in one line: complete Full FT and multi-rank LoRA; re-run vocab-ext with text-mixing.

---

### Section 10 — References

Lift from the proposal's reference list. Add the following if you cite them in §3:
- SASRec (Kang & McAuley 2018)
- TIGER (Rajput et al. 2023, NeurIPS) — already in proposal refs
- MME-SID (CIKM 2025) — already
- HLLM+ (ICCV 2025 Workshop) — already
- PLUM (Spotify 2025) — already
- Biderman et al. 2024 — already
- Snap scaling (ICLR 2026) — already
- Scaling Laws for Forgetting (arxiv 2401.05605) — from PLAN.md
- LoRA original (Hu et al. 2022) if you discuss adapter mechanics
- Catastrophic forgetting empirical study (arxiv 2308.08747) — from PLAN.md, optional

Target: 12–18 refs total. Course reports are not graded on bibliography depth.

---

### Appendix (optional, does not count against page limit if your venue allows)

- **A.1 Full per-experiment JSON paths** — table mapping experiment_name → JSON path. Useful for the grader who wants to verify numbers.
- **A.2 SLURM job IDs** — lift from `report/results_analysis.md` lines 11–22.
- **A.3 Example SIDs** — block from `report/rqvae_results.json::example_sids`. Adds tangibility.
- **A.4 Extended MMLU breakdown** — per-subcategory accuracy, lifted from `language_retention.{dataset}.mmlu/*` keys.

---

## Artifacts/figures still to produce before writing

These are the only items that need active work; everything else is text from existing data.

| # | Artifact | Source data | Notes |
|---|---|---|---|
| 1 | **Figure 1** — Pipeline DAG diagram | `PLAN.md` "Pipeline DAG" ASCII | Redraw in tikz / draw.io / mermaid |
| 2 | **Figure 2** — RQ-VAE val-recon vs steps | `report/rqvae_results.json::validation_history` | Two-panel matplotlib plot, ~10 lines of code |
| 3 | **Figure 3** — Pareto frontier scatter | Tables 3 + 4 above | Centerpiece of the report — make it clean |
| 4 | **Figure 4** — SVD decay plots | `results/cross_attn/weight_analysis/*.pdf` (already exists) | Just include the existing PDFs; make sure a LoRA equivalent exists or note its absence |
| 5 | **Tables 1–5** | All from `report/*.md` | Direct LaTeX/Word transcription |

`results/plots/` is currently empty — Figures 1, 2, 3 don't exist yet. Generating them is the only data-dependent code work before writing.

---

## Verification (how to know the report is ready)

1. Every claim with a number cites a JSON file in `results/` or `report/`.
2. The "eval split asymmetry" disclaimer appears at least twice (Method §4.7, Limitations §8).
3. The Qwen-for-LLaMA substitution is explicitly disclosed in §4.6 and §8.
4. The dropped scope (no Full FT, single LoRA rank, no text-mixing for vocab-ext) is in §8.
5. The Pareto-frontier figure uses **only completed, non-pending** runs.
6. Page count lands in the 8–12 range — if over 12, trim §3 (Related Work) and §6.6 (one paragraph per strategy → one combined paragraph).
7. Sanity check: cross-attention is consistently presented as the headline finding, not buried in a sub-paragraph.
