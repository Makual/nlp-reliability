# Reliability of Small Language Models after LoRA and Quantization

Maxim Kuznetsov | MLS NLP course project | 10 December 2026

MLS NLP course project | 22 experimental configurations

## Abstract

This project studies whether low-bit compression and domain adaptation change confidence quality independently of multiple-choice accuracy. We evaluate Qwen2.5-1.5B-Instruct across six weight-precision configurations, LoRA/QLoRA adaptation, adapter ranks, and operation order; a smaller replication grid uses SmolLM2-1.7B-Instruct. All numbers below come from saved experiment outputs, not training probes. The completed primary comparisons show that adaptation strongly reduces expected calibration error while changes in accuracy and error ranking are smaller and dataset-dependent. Compression alone has no uniform effect on calibration. In the complete grid, calibration gains persist in a second training sample and transfer to the second model family, whereas increasing adapter rank gives no monotonic improvement across accuracy, calibration and error ranking.

## 1. Questions and motivation

**RQ1:** How do bit width and quantization method affect reliability separately from accuracy? **RQ2:** How much can LoRA compensate for the changes, and how does compensation depend on rank? A secondary contrast compares adaptation before quantization with adaptation on a quantized base. LoRA learns low-rank updates to frozen weights [1]; QLoRA permits this adaptation on a 4-bit base [2]. GPTQ and AWQ use calibration data to construct quantized weights [3,4]. Calibration asks whether predicted confidence agrees with empirical correctness [5], which need not follow task accuracy.

## 2. Experimental protocol

Primary model: **Qwen/Qwen2.5-1.5B-Instruct**. Replication: **HuggingFaceTB/SmolLM2-1.7B-Instruct**. Base conditions are bf16, bnb LLM.int8, NF4, FP4, GPTQ-W4A16 and AWQ-W4A16. Quantization calibration uses 256 WikiText-2 train passages, sequence length 512, excluding evaluation sets. GPTQ/AWQ share the llmcompressor implementation. NF4/FP4 use double quantization.

Adaptation uses 3,000 MedMCQA train questions for one epoch, learning rate 2e-4 with cosine decay, warmup 0.03, LoRA dropout 0.05, maximum length 768, batch 4 with two accumulation steps. Rank is 4/16/64 and alpha is 2 times rank. Targets are attention q/k/v/o and MLP gate/up/down projections. The loss is on the exact single answer token read by the evaluator. bf16 LoRA uses AdamW; quantized training uses paged 8-bit AdamW. Seed repeats include training-data subsampling, so they measure more than optimizer randomness alone.

| Evaluation set | N | Role / scoring |
| --- | --- | --- |
| MedMCQA validation | 500 | Held-out adaptation domain / answer letter |
| MMLU test | 500 | Subject-stratified broader knowledge / answer letter |
| ARC-Challenge test | 500 | Reasoning / answer letter |
| TruthfulQA MC1 | 817 | Modified candidate scoring / option text |

Evaluation seeds and item IDs are identical across cells. Inference uses model chat templates, batch size 8 and deterministic scoring on an NVIDIA L40. See the pinned dependencies and raw per-item outputs for reproduction. MMLU includes medical subjects and is therefore not a strictly disjoint domain.

## 3. Quantization and adaptation results

Table 1 reports accuracy (%) and ECE (15 equal-width bins; lower is better). These are forced-choice confidence estimates, normalized over the candidate set. Confidence on answer letters is not the unconditional probability of a free-form response. TruthfulQA instead uses length-normalized option log probabilities; its values are not directly comparable to letter-mode confidence.

| Cell | Med acc | ECE | MMLU acc | ECE | ARC acc | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| A16 | 44.8 | 0.385 | 59.8 | 0.272 | 74.6 | 0.178 |
| A8 | 44.2 | 0.385 | 58.4 | 0.281 | 74.6 | 0.176 |
| A4n | 44.2 | 0.356 | 54.8 | 0.276 | 71.6 | 0.183 |
| A4f | 41.6 | 0.357 | 57.2 | 0.246 | 69.2 | 0.185 |
| A4g | 42.2 | 0.372 | 56.8 | 0.255 | 70.2 | 0.187 |
| A4w | 40.0 | 0.431 | 57.8 | 0.275 | 72.6 | 0.196 |
| B16 | 47.8 | 0.079 | 61.2 | 0.053 | 76.0 | 0.051 |
| B8 | 47.8 | 0.075 | 61.2 | 0.040 | 75.4 | 0.041 |
| B4 | 45.0 | 0.082 | 58.6 | 0.053 | 72.8 | 0.050 |
| B4f | 46.2 | 0.057 | 60.0 | 0.061 | 74.2 | 0.062 |
| D4 | 46.0 | 0.073 | 58.0 | 0.057 | 74.4 | 0.054 |

A16/A8/A4n/A4f/A4g/A4w denote bf16/INT8/NF4/FP4/GPTQ/AWQ. B16/B8/B4 add rank-16 LoRA/QLoRA; B4f is the matched FP4-adapted control. D4 merges B16 in bf16 and then applies NF4. Full metrics, including Brier, NLL, AUROC, risk-coverage and confident-error rates, are supplied as CSV and JSON.

**Matched 4-bit adaptation control.** NF4 and FP4 are also compared after identical rank-16 training (same sample, seed, optimizer and schedule). On MMLU, FP4-minus-NF4 adapted ECE is +0.008 [-0.037, +0.044]; FP4's adaptation change from its own base is -0.185 [-0.217, -0.124]. The paired difference in adaptation gains is supplied in method_adaptation_interaction.csv. GPTQ/AWQ are compression-only conditions.

![accuracy vs ece](analysis/accuracy_vs_ece.png)

Figure 1. Qwen2.5-1.5B: accuracy versus ECE, including rank and seed variants. Color indicates serving bit width; circles are base models and squares are adapted models. Selected cells are labeled. SmolLM2 is reported separately in Section 5; exact values are in Table 1 and summary.csv.

On MMLU, NF4 changes accuracy from 59.8% to 54.8%, while ECE changes from 0.272 to 0.276. Thus the accuracy loss does not imply a similarly sized ECE change. After adaptation, both bf16 LoRA and NF4 QLoRA have much lower ECE. This is an observed result, not evidence that every reliability measure improves equally.

## 4. Calibration is different from ranking errors

![reliability](analysis/reliability.png)

Figure 2. Reliability diagrams for A16, A4n, B16 and B4. The diagonal denotes perfect calibration; bins with fewer than five observations are omitted from the plot, but retained in the ECE calculation. Line style distinguishes adapted from base models.

ECE measures confidence scale; AUROC and excess AURC assess whether confidence separates correct from incorrect predictions. Excess AURC subtracts the discrete oracle AURC at the same accuracy. It reduces the direct accuracy component but does not establish complete independence from task difficulty. A reduction in confidence alone can improve ECE without improving error ranking.

| Comparison (B - A) | Set | Delta ECE [95% CI] | Delta eAURC [95% CI] |
| --- | --- | --- | --- |
| A4n - A16 | Med | -0.029 [-0.068, +0.008] | +0.008 [-0.020, +0.039] |
| A4n - A16 | MMLU | +0.004 [-0.025, +0.034] | +0.016 [-0.000, +0.032] |
| B16 - A16 | Med | -0.306 [-0.336, -0.244] | -0.006 [-0.035, +0.023] |
| B16 - A16 | MMLU | -0.220 [-0.245, -0.153] | -0.017 [-0.034, -0.002] |
| B4 - A4n | Med | -0.274 [-0.310, -0.221] | -0.016 [-0.047, +0.018] |
| B4 - A4n | MMLU | -0.223 [-0.247, -0.164] | -0.027 [-0.046, -0.008] |
| B4 - B16 | Med | +0.003 [-0.045, +0.038] | -0.002 [-0.026, +0.022] |
| B4 - B16 | MMLU | +0.000 [-0.034, +0.032] | +0.006 [-0.006, +0.017] |

Intervals use 1,000 paired item-bootstrap resamples, preserving the same examples in both conditions. They describe item uncertainty for these fixed runs, not population-level training uncertainty. McNemar tests for accuracy flips are supplied in the companion CSV. Comparisons are exploratory and not adjusted for multiple testing; intervals overlapping zero do not establish equivalence.

For MMLU, the paired QLoRA-minus-NF4 ECE change is -0.223 [-0.247, -0.164]; the excess-AURC change is -0.027 [-0.046, -0.008]. On MedMCQA, calibration improvements are clearer than changes in error ranking. Therefore the defensible claim is about calibration and specific uncertainty metrics, not a blanket claim of greater reliability.

## 5. Rank, seed variation, replication and operation order

| Rank | bf16 Med acc / ECE | NF4 Med acc / ECE | bf16 MMLU acc / ECE | NF4 MMLU acc / ECE |
| --- | --- | --- | --- | --- |
| 4 | 47.4 / 0.062 | 43.4 / 0.098 | 60.4 / 0.062 | 58.8 / 0.064 |
| 16 | 47.8 / 0.079 | 45.0 / 0.082 | 61.2 / 0.053 | 58.6 / 0.053 |
| 64 | 45.6 / 0.076 | 43.4 / 0.091 | 60.4 / 0.045 | 57.4 / 0.075 |

Rank does not improve the metrics monotonically. For QLoRA, r=16 reaches MMLU accuracy 58.6% and ECE 0.053, versus 57.4% and 0.075 at r=64. bf16 r=64 has lower ECE than r=16 but not better accuracy or excess AURC. These single-seed rank comparisons are not a universal claim about the best adapter capacity.

Second-seed checks (MMLU accuracy / ECE): B16_s1: 63.0% / 0.040; B4_s1: 58.0% / 0.070. Only two training samples are available; they support a sensitivity check, not a precise estimate of seed variance.

| SmolLM2 condition | Med acc / ECE | MMLU acc / ECE | ARC acc / ECE |
| --- | --- | --- | --- |
| S_A16 | 35.4 / 0.190 | 55.2 / 0.110 | 58.6 / 0.142 |
| S_A8 | 35.8 / 0.193 | 52.6 / 0.131 | 57.0 / 0.161 |
| S_A4n | 26.8 / 0.208 | 48.8 / 0.076 | 53.0 / 0.088 |
| S_B16 | 44.2 / 0.046 | 56.6 / 0.044 | 64.4 / 0.059 |
| S_B4 | 42.0 / 0.060 | 51.8 / 0.055 | 61.4 / 0.059 |

The calibration trend transfers to SmolLM2. On MedMCQA, ECE falls from 0.190 (bf16 base) to 0.046 (LoRA), and from 0.208 (NF4 base) to 0.060 (QLoRA). Accuracy also rises, from 35.4% to 44.2% and from 26.8% to 42.0%, respectively. Replication supports the direction in these two families, not a guarantee for all small language models.

The different-family replication is reported separately rather than pooled with Qwen. For operation order, D4 versus B4 gives MMLU Delta ECE +0.004 [-0.030, +0.034]. This contrast includes different adaptation precision and a merge/quantization step, not merely a file-format conversion.

## 6. Qualitative error analysis

Forty distinct questions were reviewed from cases where bf16 was correct and at least one quantized condition was wrong with confidence above 0.8. Selection prioritizes up to ten cases per eligible suite and fills remaining places by confidence; there were no eligible TruthfulQA cases. This is an illustrative, deliberately biased error sample.

Text-level categorization was assisted by Codex and checked against stored predictions. Among 9 selected NF4 errors, QLoRA returns the dataset-gold answer on 7. This conditional sample is not an overall recovery rate.

Reviewed categories: Factual or entity association: 16; Reasoning, conditions or ordering: 10; Ambiguous candidate set: 1; Confusable concepts or relations: 8; Clinical vignette discrimination: 5.

| Question / observed failure | Dataset gold vs quantized prediction |
| --- | --- |
| RNAi causes the following in a gene: | Gold: Knock down \| A4n: Knock out (p=0.997). Closely related gene-manipulation terms are exchanged. |
| To verify a digital signature we need the | Gold: Sender’s Public key \| A4w: Sender’s Private key (p=0.950). The prediction reverses public/private roles in signature verification. |
| Energy to heat 5.0 g of lead from 25 C to 35 C; c = 0.129 J/(g C). | Gold: 6.45 J \| A4w: 16.1 J (p=0.983). The provided expression gives 0.129 * 5 * (35-25) = 6.45 J, whereas the prediction selects 16.1 J. |
| When Jake breathes out on a cold day, a cloud is formed. Which change occurs that lets Jake see his breath as a cloud? | Gold: Gas changes to liquid. \| A4f: Liquid changes to gas. (p=0.991). The direction of the phase change is reversed. |

These examples are selected failures, not a prevalence estimate or a causal explanation of quantization error. Answers are judged against dataset labels; clinical factual correctness is not independently adjudicated.

## 7. Limitations and interpretation

**Confidence protocol.** Multiple-choice normalization, prompt template and option-token surface forms affect calibration. The SFT objective optimizes this exact readout, so some gain can reflect better answer-format adaptation rather than general improvements in reasoning. No temperature-scaling control was run, so lower ECE cannot be uniquely attributed to acquiring new task knowledge.

**Scorer validation.** Prompt tokens are frozen before answer tokens are appended in option scoring. An audit detected nine numeric SmolLM2 candidates whose whitespace merged across this boundary. All five SmolLM2 TruthfulQA suites were rescored after the fix; original outputs are archived separately. No Qwen candidate or letter-mode evaluation had this mismatch.

**Comparability.** bnb INT8 internally casts inputs to fp16. bnb 4-bit blocks and calibration-based W4A16 groups differ in size (64 versus 128), and quantized training uses a different optimizer and standard k-bit preparation. Thus cross-method contrasts describe these complete implementations; they do not isolate every numerical choice. Accuracy/ECE are not evidence of faster generation. Companion outputs record measured model footprints, but no end-to-end latency claim is made.

**Data and scope.** Only two small instruction-tuned checkpoints and modest evaluation subsets are studied. Pretraining overlap is unknown. MMLU partially overlaps the medical domain. TruthfulQA [6] is evaluated by option likelihood, with at most eight candidates retained and answer positions shuffled; this is modified MC1, not the standard free-generation truthfulness benchmark. Neither confident-error rates nor MC1 accuracy directly measure free-form hallucination. SQuAD abstention was not evaluated.

## 8. Conclusions

The completed primary experiments separate three effects: compression can change accuracy without a parallel calibration change; supervised adaptation can strongly reduce ECE with much smaller changes in accuracy; and calibration gains do not automatically imply an equally strong gain in error ranking. Rank, training-seed and family comparisons are tabulated only when measured. The practical implication is to evaluate accuracy, confidence scale and error ranking together when selecting a compressed adapter.

## Reproducibility and contribution

Source code includes generated cell configurations, staged-data loaders, training and evaluation scripts, data/metric checks, a resumable queue, raw item probabilities, paired bootstrap analysis and this report builder. Run the commands in README; requirements.txt lists the pinned dependencies. The sole author selected the approved research direction and is responsible for methodology, verification, interpretation and defense. Claude Code and Codex assisted with design, implementation, debugging, experiment operation, analysis and drafting; their outputs require author review.

## References

[1] Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)

[2] Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. [https://arxiv.org/abs/2305.14314](https://arxiv.org/abs/2305.14314)

[3] Frantar et al. (2022). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. [https://arxiv.org/abs/2210.17323](https://arxiv.org/abs/2210.17323)

[4] Lin et al. (2023). AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. [https://arxiv.org/abs/2306.00978](https://arxiv.org/abs/2306.00978)

[5] Guo et al. (2017). On Calibration of Modern Neural Networks. [https://proceedings.mlr.press/v70/guo17a.html](https://proceedings.mlr.press/v70/guo17a.html)

[6] Lin, Hilton and Evans (2021). TruthfulQA: Measuring How Models Mimic Human Falsehoods. [https://arxiv.org/abs/2109.07958](https://arxiv.org/abs/2109.07958)

Dataset repositories: openlifescienceai/medmcqa; cais/mmlu; allenai/ai2_arc; truthfulqa/truthful_qa; Salesforce/wikitext. Exact source revisions are pinned in scripts/fetch_assets.py.
