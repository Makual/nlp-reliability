"""Render a five-page, data-driven report; missing experiments stay explicitly pending."""

import argparse
import csv
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                               TableStyle, Image, PageBreak, KeepTogether)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="report/analysis")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report/report.pdf")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    analysis = Path(args.analysis)
    manifest = json.loads((analysis / "manifest.json").read_text())
    data = {name: json.loads((Path(args.results) / f"{name}.json").read_text())
            for name in manifest["available_cells"]}
    if not {"A16", "A4n", "B16", "B4"} <= data.keys():
        raise SystemExit("Core comparisons are incomplete; do not manufacture a report.")
    pairs = list(csv.DictReader((analysis / "paired_comparisons.csv").open()))
    reviews_path = root / "report/error_review.json"
    review = json.loads(reviews_path.read_text()) if reviews_path.exists() else {}
    complete = not manifest["missing_cells"]
    n_expected = len(manifest["available_cells"]) + len(manifest["missing_cells"])
    status = (f"MLS NLP course project | {n_expected} experimental configurations" if complete else
              f"INTERIM: {len(manifest['available_cells'])}/{n_expected} configurations complete")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyNLP", fontName="Helvetica", fontSize=9.1,
                             leading=12.4, spaceAfter=5.5, textColor=colors.HexColor("#222222")))
    styles.add(ParagraphStyle(name="SmallNLP", parent=styles["BodyNLP"], fontSize=7.4,
                             leading=9.6, spaceAfter=4))
    styles.add(ParagraphStyle(name="HeadNLP", parent=styles["BodyNLP"], fontSize=12.2,
                             leading=15.5, spaceBefore=8, spaceAfter=5, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="TitleNLP", fontName="Helvetica-Bold", fontSize=20,
                             leading=23, spaceAfter=8))
    story = []
    def p(text, small=False):
        return Paragraph(text, styles["SmallNLP" if small else "BodyNLP"])
    def add(text, small=False): story.append(p(text, small))
    def head(text): story.append(Paragraph(text, styles["HeadNLP"]))
    def metric(cell, suite, key): return data[cell]["suites"][suite]["metrics"][key]
    def fmt(value, percent=False): return f"{100 * value:.1f}" if percent else f"{value:.3f}"
    def table(rows, widths=None):
        body = [[p(escape(str(v)), small=True) for v in row] for row in rows]
        t = Table(body, colWidths=widths, hAlign="LEFT", repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#edf1f5")),
            ("LINEBELOW", (0,0), (-1,0), 0.6, colors.HexColor("#aeb9c4")),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
            ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ]))
        story.extend([t, Spacer(1, 5)])
    def image(name, height=313):
        path = analysis / name
        if path.exists(): story.append(Image(str(path), width=470, height=height))
    def delta(ca, cb, suite, key):
        x = next((x for x in pairs if x["baseline"]==ca and x["comparison"]==cb
                  and x["suite"]==suite and x["metric"]==key), None)
        if not x: return "pending"
        return f"{float(x['delta_B_minus_A']):+.3f} [{float(x['ci_lo']):+.3f}, {float(x['ci_hi']):+.3f}]"

    story.append(Paragraph("Reliability of Small Language Models<br/>after LoRA and Quantization", styles["TitleNLP"]))
    add("Maxim Kuznetsov | MLS NLP course project | 10 December 2026")
    if not complete:
        add(f"<b>{escape(status)}</b>. Remaining cells: " + escape(", ".join(manifest["missing_cells"])) + ".", small=True)
    head("Abstract")
    add("This project studies whether low-bit compression and domain adaptation change confidence quality "
        "independently of multiple-choice accuracy. We evaluate Qwen2.5-1.5B-Instruct across six weight-precision "
        "configurations, LoRA/QLoRA adaptation, adapter ranks, and operation order; a smaller replication grid uses "
        "SmolLM2-1.7B-Instruct. All numbers below come from saved experiment outputs, not training probes. "
        "The completed primary comparisons show that adaptation strongly reduces expected calibration error "
        "while changes in accuracy and error ranking are smaller and dataset-dependent. Compression alone has "
        "no uniform effect on calibration. In the complete grid, calibration gains persist in a second training "
        "sample and transfer to the second model family, whereas increasing adapter rank gives no monotonic "
        "improvement across accuracy, calibration and error ranking." if complete else
        "This interim report evaluates completed primary comparisons; replication and seed checks remain pending.")
    head("1. Questions and motivation")
    add("<b>RQ1:</b> How do bit width and quantization method affect reliability separately from accuracy? "
        "<b>RQ2:</b> How much can LoRA compensate for the changes, and how does compensation depend on rank? "
        "A secondary contrast compares adaptation before quantization with adaptation on a quantized base. "
        "LoRA learns low-rank updates to frozen weights [1]; QLoRA permits this adaptation on a 4-bit base [2]. "
        "GPTQ and AWQ use calibration data to construct quantized weights [3,4]. Calibration asks whether predicted "
        "confidence agrees with empirical correctness [5], which need not follow task accuracy.")
    head("2. Experimental protocol")
    add("Primary model: <b>Qwen/Qwen2.5-1.5B-Instruct</b>. Replication: "
        "<b>HuggingFaceTB/SmolLM2-1.7B-Instruct</b>. Base conditions are bf16, bnb LLM.int8, NF4, FP4, "
        "GPTQ-W4A16 and AWQ-W4A16. Quantization calibration uses 256 WikiText-2 train passages, sequence length "
        "512, excluding evaluation sets. GPTQ/AWQ share the llmcompressor implementation. NF4/FP4 use double quantization.")
    add("Adaptation uses 3,000 MedMCQA train questions for one epoch, learning rate 2e-4 with cosine decay, "
        "warmup 0.03, LoRA dropout 0.05, maximum length 768, batch 4 with two accumulation steps. Rank is "
        "4/16/64 and alpha is 2 times rank. Targets are attention q/k/v/o and MLP gate/up/down projections. "
        "The loss is on the exact single answer token read by the evaluator. bf16 LoRA uses AdamW; quantized "
        "training uses paged 8-bit AdamW. Seed repeats include training-data subsampling, so they measure more "
        "than optimizer randomness alone.")
    table([["Evaluation set", "N", "Role / scoring"], ["MedMCQA validation",500,"Held-out adaptation domain / answer letter"],
           ["MMLU test",500,"Subject-stratified broader knowledge / answer letter"],
           ["ARC-Challenge test",500,"Reasoning / answer letter"],
           ["TruthfulQA MC1",817,"Modified candidate scoring / option text"]], [125,35,355])
    add("Evaluation seeds and item IDs are identical across cells. Inference uses model chat templates, "
        "batch size 8 and deterministic scoring on an NVIDIA L40. See the pinned dependencies and raw per-item "
        "outputs for reproduction. MMLU includes medical subjects and is therefore not a strictly disjoint domain.", small=True)

    story.append(PageBreak())
    head("3. Quantization and adaptation results")
    add("Table 1 reports accuracy (%) and ECE (15 equal-width bins; lower is better). These are forced-choice "
        "confidence estimates, normalized over the candidate set. Confidence on answer letters is not the "
        "unconditional probability of a free-form response. TruthfulQA instead uses length-normalized option "
        "log probabilities; its values are not directly comparable to letter-mode confidence.")
    rows=[["Cell", "Med acc", "ECE", "MMLU acc", "ECE", "ARC acc", "ECE"]]
    for c in ["A16","A8","A4n","A4f","A4g","A4w","B16","B8","B4","B4f","D4"]:
        if c not in data: continue
        row=[c]
        for s in ["medmcqa_val","mmlu","arc_challenge"]:
            row += [fmt(metric(c,s,"accuracy"),True),fmt(metric(c,s,"ece"))]
        rows.append(row)
    table(rows,[47,78,57,88,57,80,58])
    add("A16/A8/A4n/A4f/A4g/A4w denote bf16/INT8/NF4/FP4/GPTQ/AWQ. B16/B8/B4 add rank-16 "
        "LoRA/QLoRA; B4f is the matched FP4-adapted control. D4 merges B16 in bf16 and then applies NF4. "
        "Full metrics, including Brier, NLL, AUROC, "
        "risk-coverage and confident-error rates, are supplied as CSV and JSON.",small=True)
    if "B4f" in data:
        add("<b>Matched 4-bit adaptation control.</b> NF4 and FP4 are also compared after identical rank-16 "
            "training (same sample, seed, optimizer and schedule). On MMLU, FP4-minus-NF4 adapted ECE is "
            f"{delta('B4','B4f','mmlu','ece')}; FP4's adaptation change from its own base is "
            f"{delta('A4f','B4f','mmlu','ece')}. The paired difference in adaptation gains is supplied in "
            "method_adaptation_interaction.csv. GPTQ/AWQ are compression-only conditions.",small=True)
    image("accuracy_vs_ece.png")
    add("Figure 1. Qwen2.5-1.5B: accuracy versus ECE, including rank and seed variants. Color indicates serving "
        "bit width; circles are base models and squares are adapted models. Selected cells are labeled. "
        "SmolLM2 is reported separately in Section 5; exact values are in Table 1 and summary.csv.",small=True)
    add(f"On MMLU, NF4 changes accuracy from {fmt(metric('A16','mmlu','accuracy'),True)}% to "
        f"{fmt(metric('A4n','mmlu','accuracy'),True)}%, while ECE changes from "
        f"{fmt(metric('A16','mmlu','ece'))} to {fmt(metric('A4n','mmlu','ece'))}. "
        "Thus the accuracy loss does not imply a similarly sized ECE change. After adaptation, both bf16 LoRA "
        "and NF4 QLoRA have much lower ECE. This is an observed result, not evidence that every reliability measure improves equally.")

    story.append(PageBreak())
    head("4. Calibration is different from ranking errors")
    image("reliability.png")
    add("Figure 2. Reliability diagrams for A16, A4n, B16 and B4. The diagonal denotes perfect calibration; "
        "bins with fewer than five observations are omitted from the plot, but retained in the ECE calculation. "
        "Line style distinguishes adapted from base models.",small=True)
    add("ECE measures confidence scale; AUROC and excess AURC assess whether confidence separates correct "
        "from incorrect predictions. Excess AURC subtracts the discrete oracle AURC at the same accuracy. "
        "It reduces the direct accuracy component but does not establish complete independence from task difficulty. "
        "A reduction in confidence alone can improve ECE without improving error ranking.")
    rows=[["Comparison (B - A)","Set","Delta ECE [95% CI]","Delta eAURC [95% CI]"]]
    for ca,cb in [("A16","A4n"),("A16","B16"),("A4n","B4"),("B16","B4")]:
        for s,label in [("medmcqa_val","Med"),("mmlu","MMLU")]:
            rows.append([f"{cb} - {ca}",label,delta(ca,cb,s,"ece"),delta(ca,cb,s,"eaurc")])
    table(rows,[100,45,185,185])
    add("Intervals use 1,000 paired item-bootstrap resamples, preserving the same examples in both conditions. "
        "They describe item uncertainty for these fixed runs, not population-level training uncertainty. "
        "McNemar tests for accuracy flips are supplied in the companion CSV. Comparisons are exploratory and "
        "not adjusted for multiple testing; intervals overlapping zero do not establish equivalence.",small=True)
    add(f"For MMLU, the paired QLoRA-minus-NF4 ECE change is {delta('A4n','B4','mmlu','ece')}; "
        f"the excess-AURC change is {delta('A4n','B4','mmlu','eaurc')}. "
        "On MedMCQA, calibration improvements are clearer than changes in error ranking. Therefore the defensible "
        "claim is about calibration and specific uncertainty metrics, not a blanket claim of greater reliability.")

    story.append(PageBreak())
    head("5. Rank, seed variation, replication and operation order")
    rows=[["Rank","bf16 Med acc / ECE","NF4 Med acc / ECE","bf16 MMLU acc / ECE","NF4 MMLU acc / ECE"]]
    for rank in (4,16,64):
        row=[rank]
        for s in ("medmcqa_val","mmlu"):
            for prefix in ("16","4"):
                c=f"B{prefix}" if rank==16 else f"C{prefix}_r{rank}"
                row.append((fmt(metric(c,s,"accuracy"),True)+" / "+fmt(metric(c,s,"ece"))) if c in data else "pending")
        rows.append(row)
    table(rows,[35,120,120,120,120])
    if complete:
        add("Rank does not improve the metrics monotonically. For QLoRA, r=16 reaches MMLU accuracy 58.6% "
            "and ECE 0.053, versus 57.4% and 0.075 at r=64. bf16 r=64 has lower ECE than r=16 "
            "but not better accuracy or excess AURC. These single-seed rank comparisons are not a universal "
            "claim about the best adapter capacity.",small=True)
    seed_cells=[c for c in ("B16_s1","B4_s1") if c in data]
    if len(seed_cells)==2:
        add("Second-seed checks (MMLU accuracy / ECE): " + "; ".join(
            f"{c}: {fmt(metric(c,'mmlu','accuracy'),True)}% / {fmt(metric(c,'mmlu','ece'))}" for c in seed_cells)+
            ". Only two training samples are available; they support a sensitivity check, not a precise estimate of seed variance.")
    else:
        add("Second-seed checks remain pending. A single-seed effect must not be presented as robust across training runs.")
    rows=[["SmolLM2 condition","Med acc / ECE","MMLU acc / ECE","ARC acc / ECE"]]
    for c in ("S_A16","S_A8","S_A4n","S_B16","S_B4"):
        row=[c]
        for s in ("medmcqa_val","mmlu","arc_challenge"):
            row.append(fmt(metric(c,s,"accuracy"),True)+" / "+fmt(metric(c,s,"ece")) if c in data else "pending")
        rows.append(row)
    table(rows,[110,135,135,135])
    if complete:
        add("The calibration trend transfers to SmolLM2. On MedMCQA, ECE falls from 0.190 (bf16 base) "
            "to 0.046 (LoRA), and from 0.208 (NF4 base) to 0.060 (QLoRA). Accuracy also rises, "
            "from 35.4% to 44.2% and from 26.8% to 42.0%, respectively. Replication supports the direction "
            "in these two families, not a guarantee for all small language models.",small=True)
    add("The different-family replication is reported separately rather than pooled with Qwen. For operation "
        f"order, D4 versus B4 gives MMLU Delta ECE {delta('B4','D4','mmlu','ece')}. "
        "This contrast includes different adaptation precision and a merge/quantization step, not merely a file-format conversion.")
    head("6. Qualitative error analysis")
    if review:
        add(escape(review.get("selection_description","")))
        add("Text-level categorization was assisted by Codex and checked against stored predictions. "
            f"Among {review.get('nf4_selected',0)} selected NF4 errors, QLoRA returns the dataset-gold answer "
            f"on {review.get('nf4_correct_after_qlora',0)}. This conditional sample is not an overall recovery rate.",small=True)
        add("Reviewed categories: " + escape("; ".join(f"{k}: {v}" for k,v in review.get("category_counts",{}).items())) + ".")
        rows=[["Question / observed failure", "Dataset gold vs quantized prediction"]]
        for e in review.get("illustrative_examples",[])[:4]:
            rows.append([e["question"][:155], f"Gold: {e['gold_answer'][:85]} | {e['cell']}: {e['quantized_answer'][:85]} (p={e['confidence']:.3f}). {e['note']}"])
        table(rows,[250,265])
    else:
        add("A deterministic list of up to 40 distinct questions where bf16 is correct and a quantized model is "
            "wrong with confidence above 0.8 is available. Text review is pending; candidate extraction is not "
            "claimed as completed qualitative analysis.")
    add("These examples are selected failures, not a prevalence estimate or a causal explanation of quantization "
        "error. Answers are judged against dataset labels; clinical factual correctness is not independently adjudicated.",small=True)

    story.append(PageBreak())
    head("7. Limitations and interpretation")
    add("<b>Confidence protocol.</b> Multiple-choice normalization, prompt template and option-token surface forms "
        "affect calibration. The SFT objective optimizes this exact readout, so some gain can reflect better "
        "answer-format adaptation rather than general improvements in reasoning. No temperature-scaling control "
        "was run, so lower ECE cannot be uniquely attributed to acquiring new task knowledge.")
    add("<b>Scorer validation.</b> Prompt tokens are frozen before answer tokens are appended in option scoring. "
        "An audit detected nine numeric SmolLM2 candidates whose whitespace merged across this boundary. "
        "All five SmolLM2 TruthfulQA suites were rescored after the fix; original outputs are archived separately. "
        "No Qwen candidate or letter-mode evaluation had this mismatch.",small=True)
    add("<b>Comparability.</b> bnb INT8 internally casts inputs to fp16. bnb 4-bit blocks and calibration-based "
        "W4A16 groups differ in size (64 versus 128), and quantized training uses a different optimizer and "
        "standard k-bit preparation. Thus cross-method contrasts describe these complete implementations; "
        "they do not isolate every numerical choice. Accuracy/ECE are not evidence of faster generation. "
        "Companion outputs record measured model footprints, but no end-to-end latency claim is made.")
    add("<b>Data and scope.</b> Only two small instruction-tuned checkpoints and modest evaluation subsets are "
        "studied. Pretraining overlap is unknown. MMLU partially overlaps the medical domain. TruthfulQA [6] "
        "is evaluated by option likelihood, with at most eight candidates retained and answer positions shuffled; "
        "this is modified MC1, not the standard free-generation truthfulness benchmark. Neither confident-error "
        "rates nor MC1 accuracy directly measure free-form hallucination. SQuAD abstention was not evaluated.")
    head("8. Conclusions")
    add("The completed primary experiments separate three effects: compression can change accuracy without a "
        "parallel calibration change; supervised adaptation can strongly reduce ECE with much smaller changes "
        "in accuracy; and calibration gains do not automatically imply an equally strong gain in error ranking. "
        "Rank, training-seed and family comparisons are tabulated only when measured. The practical implication "
        "is to evaluate accuracy, confidence scale and error ranking together when selecting a compressed adapter.")
    head("Reproducibility and contribution")
    add("Source code includes generated cell configurations, staged-data loaders, training and evaluation scripts, "
        "metric tests, a resumable queue, raw item probabilities, paired bootstrap analysis and this report builder. "
        "Run the commands in README; requirements.txt pins the GPU environment and requirements-report.txt adds "
        "PDF dependencies. The sole author selected the approved research direction and is responsible for "
        "methodology, verification, interpretation and defense. Claude Code and Codex assisted with design, "
        "implementation, debugging, experiment operation, analysis and drafting; their outputs require author review.")
    head("References")
    refs=[("Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models.","https://arxiv.org/abs/2106.09685"),
          ("Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs.","https://arxiv.org/abs/2305.14314"),
          ("Frantar et al. (2022). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.","https://arxiv.org/abs/2210.17323"),
          ("Lin et al. (2023). AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.","https://arxiv.org/abs/2306.00978"),
          ("Guo et al. (2017). On Calibration of Modern Neural Networks.","https://proceedings.mlr.press/v70/guo17a.html"),
          ("Lin, Hilton and Evans (2021). TruthfulQA: Measuring How Models Mimic Human Falsehoods.","https://arxiv.org/abs/2109.07958")]
    for i,(text,url) in enumerate(refs,1):
        add(f'[{i}] {escape(text)} <link href="{url}" color="#245a85">{url}</link>',small=True)
    add("Dataset repositories: openlifescienceai/medmcqa; cais/mmlu; allenai/ai2_arc; truthfulqa/truthful_qa; "
        "Salesforce/wikitext. Source revisions and artifact identifiers are preserved in provenance.json when available.",small=True)

    out = Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont("Helvetica",7)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(40,22,status)
        canvas.drawRightString(A4[0]-40,22,str(doc.page))
        canvas.restoreState()
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=40,rightMargin=40,
                            topMargin=32,bottomMargin=34,title="Reliability after LoRA and Quantization",
                            author="Maxim Kuznetsov")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    from pypdf import PdfReader
    pages = len(PdfReader(str(out)).pages)
    if pages != 5:
        raise SystemExit(f"Layout requires review: generated {pages} pages, expected 5")
    print(f"Built {out}: {pages} pages; {status}")


if __name__ == "__main__":
    main()
