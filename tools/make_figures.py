"""Draw the report and slide figures from results/. Run from the repository root:
python tools/make_figures.py [ECTSUM_FINAL_DIR]   (the length histogram needs the transcripts)"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

BLUE, MAIZE, GRAY, LIGHT = "#00274C", "#FFCB05", "#8A8D8F", "#E4E7EA"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#333333", "axes.labelcolor": "#111111", "xtick.color": "#111111", "ytick.color": "#111111",
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.08})
R = lambda n: json.load(open(os.path.join("results", n), encoding="utf-8"))
OUT = "figures"; os.makedirs(OUT, exist_ok=True)

# Figure 1: transcript length against the BART window
root = sys.argv[1] if len(sys.argv) > 1 else "data/ectsum/ECTSum/data/final"
if os.path.isdir(root):
    lens = []
    for s in ["train", "val", "test"]:
        d = os.path.join(root, s, "ects")
        for n in os.listdir(d): lens.append(len(open(os.path.join(d, n), encoding="utf-8", errors="replace").read().split()))
    lens = np.array(lens)
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.hist(np.clip(lens, 0, 8000), bins=40, color=BLUE)
    ax.axvline(760, color=MAIZE, lw=3)
    ax.text(5200, ax.get_ylim()[1] * 0.92, "Yellow line: BART input limit\n(1,024 tokens, about 760 words)", color="#111111", va="top", ha="center", fontsize=10)
    ax.set_xlabel("Transcript length (words)"); ax.set_ylabel("Earnings calls")
    ax.set_xlim(0, 8000)
    fig.savefig(os.path.join(OUT, "fig1_transcript_length.png")); plt.close(fig)
    print("share over 760 words:", round(float((lens > 760).mean()), 3), "n", len(lens))

# Figure 2: ROUGE-L and unsupported-number rate per summarizer
base = R("ectsum_baseline.json")["rouge_f1_test"]
runs = [("Lead-4", base["lead4"]["rougeL"], None),
        ("TF-IDF\ntop-4", base["tfidf_top4"]["rougeL"], None),
        ("BART\nhead", R("ectsum_bart.json")["test_rouge"]["rougeL"], R("factual_check_head.json")["summary"]["share_docs"]),
        ("BART\n3 epochs", R("ectsum_bart_head_3ep.json")["test_rouge"]["rougeL"], R("factual_check_head_3ep.json")["summary"]["share_docs"]),
        ("BART\nlong output", R("ectsum_bart_head_sweep.json")["test_rouge"]["rougeL"], R("factual_check_head_sweep.json")["summary"]["share_docs"]),
        ("BART\nsalient", R("ectsum_bart_salient.json")["test_rouge"]["rougeL"], R("factual_check_salient.json")["summary"]["share_docs"])]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [6, 4], "wspace": 0.28})
x = np.arange(len(runs)); cols = [GRAY, GRAY, BLUE, BLUE, BLUE, MAIZE]
b = a1.bar(x, [r[1] for r in runs], color=cols, width=0.62)
for rect, r in zip(b, runs): a1.text(rect.get_x() + rect.get_width() / 2, r[1] + 0.6, f"{r[1]:.1f}", ha="center", fontsize=10)
a1.set_xticks(x); a1.set_xticklabels([r[0] for r in runs], fontsize=9.5); a1.set_ylabel("ROUGE-L F1 (test)"); a1.set_ylim(0, 38)
a1.set_title("Summary quality", loc="left", fontsize=11, fontweight="bold")
fr = [r for r in runs if r[2] is not None]; x2 = np.arange(len(fr))
b2 = a2.bar(x2, [100 * r[2] for r in fr], color=[BLUE, BLUE, BLUE, MAIZE], width=0.62)
for rect, r in zip(b2, fr): a2.text(rect.get_x() + rect.get_width() / 2, 100 * r[2] + 1.5, f"{100*r[2]:.0f}%", ha="center", fontsize=10)
a2.set_xticks(x2); a2.set_xticklabels([r[0] for r in fr], fontsize=9.5); a2.set_ylabel("Summaries with an\nunsupported number (%)"); a2.set_ylim(0, 108)
a2.set_title("Invented numbers", loc="left", fontsize=11, fontweight="bold")
fig.savefig(os.path.join(OUT, "fig2_rouge_vs_support.png")); plt.close(fig)

# Figure 3: confusion matrices, TF-IDF baseline and fine-tuned FinBERT
tf = np.array(R("fpb_baseline.json")["tfidf_logreg"]["confusion_matrix_rows_true_cols_pred"]["matrix"]); fb = np.array(R("fpb_finbert.json")["finetune_test"]["confusion"])
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"wspace": 0.45})
cmap = LinearSegmentedColormap.from_list("um", ["#FFFFFF", BLUE])
for ax, M, t in zip(axes, [tf, fb], ["TF-IDF + logistic regression", "FinBERT fine-tuned"]):
    ax.imshow(M / M.sum(axis=1, keepdims=True), cmap=cmap, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(M[i, j]), ha="center", va="center", color="white" if M[i, j] / M[i].sum() > 0.5 else "#111111", fontsize=12)
    ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(["neg", "neu", "pos"]); ax.set_yticklabels(["neg", "neu", "pos"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Gold"); ax.set_title(t, fontsize=11, fontweight="bold")
    for s in ax.spines.values(): s.set_visible(True)
fig.savefig(os.path.join(OUT, "fig3_confusion.png")); plt.close(fig)

# Figure 4: sentiment macro-F1 in domain and on held-out FiQA headlines
fq = R("fiqa_heldout.json"); fin = R("fpb_finbert.json")
seeds = [R(f"fpb_finbert{t}.json")["finetune_test"]["macro_f1"] for t in ["", "_seed1", "_seed2"]]
names = ["TF-IDF +\nlogistic regression", "FinBERT\nreleased head", "FinBERT\nfine-tuned (ours)"]
ind = [R("fpb_baseline.json")["tfidf_logreg"]["macro_f1"], fin["zero_shot_test"]["macro_f1"], float(np.mean(seeds))]
ood = [fq["tfidf_logreg"]["macro_f1"], fq["finbert_released"]["macro_f1"], fq["finbert_finetuned"]["macro_f1"]]
fig, ax = plt.subplots(figsize=(6.4, 3.4)); x = np.arange(3); w = 0.36
b1 = ax.bar(x - w / 2, ind, w, color=BLUE, label="PhraseBank test (in domain)")
b2 = ax.bar(x + w / 2, ood, w, color=MAIZE, label="FiQA headlines (held out)")
for bars in (b1, b2):
    for r in bars: ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015, f"{r.get_height():.2f}", ha="center", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10); ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.25)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2, columnspacing=1.5, handlelength=1.2)
fig.savefig(os.path.join(OUT, "fig4_sentiment_domain.png")); plt.close(fig)

# Figure 5: event tagger precision from the manual review (53 tagged sentences)
cats = ["Financing or share issue", "Acquisition or merger", "Earnings result", "Contract or order", "Guidance", "Management change"]
prec = [6 / 7, 8 / 10, 7 / 10, 4 / 10, 4 / 10, 1 / 6]; n = ["6 of 7", "8 of 10", "7 of 10", "4 of 10", "4 of 10", "1 of 6"]
fig, ax = plt.subplots(figsize=(6.4, 3.0)); y = np.arange(len(cats))[::-1]
ax.barh(y, prec, color=[BLUE if p >= 0.6 else GRAY for p in prec], height=0.6)
for yi, p, t in zip(y, prec, n): ax.text(p + 0.02, yi, f"{p:.2f}  ({t})", va="center", fontsize=10)
ax.set_yticks(y); ax.set_yticklabels(cats); ax.set_xlim(0, 1.25); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xlabel("Precision on reviewed sample")
fig.savefig(os.path.join(OUT, "fig5_event_precision.png")); plt.close(fig)

# Figure 6: pipeline diagram
fig, ax = plt.subplots(figsize=(9.6, 3.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
def box(x, y, w, h, text, fc="#FFFFFF", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec=BLUE, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, color="#111111", fontweight="bold" if bold else "normal")
def arrow(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, shrinkA=0, shrinkB=0))
box(1, 25, 16, 9, "Earnings-call\ntranscript", LIGHT); box(23, 25, 20, 9, "Salient-sentence\nselection (760 words)"); box(49, 25, 15, 9, "BART-base\nfine-tuned", MAIZE, True)
box(70, 30.5, 29, 7, "Bullet summary\nROUGE, BERTScore"); box(70, 21.5, 29, 7, "Number-support check\nagainst the transcript")
arrow(17, 29.5, 23, 29.5); arrow(43, 29.5, 49, 29.5); arrow(64, 31, 70, 34); arrow(64, 28, 70, 25)
box(1, 5, 16, 9, "Financial\nsentence", LIGHT); box(23, 10.5, 20, 6, "FinBERT fine-tuned", MAIZE, True); box(23, 2.5, 20, 6, "Rule tagger + NER")
box(49, 10.5, 25, 6, "Sentiment: neg / neu / pos"); box(49, 2.5, 25, 6, "Event category, company")
arrow(17, 11, 23, 13.5); arrow(17, 8, 23, 5.5); arrow(43, 13.5, 49, 13.5); arrow(43, 5.5, 49, 5.5)
ax.text(1, 37.2, "Stage 1: summarization (ECTSum)", fontsize=10.5, fontweight="bold", color=BLUE)
ax.text(1, 18.2, "Stage 2: sentiment and events (Financial PhraseBank)", fontsize=10.5, fontweight="bold", color=BLUE)
fig.savefig(os.path.join(OUT, "fig6_pipeline.png")); plt.close(fig)
print("figures written:", sorted(os.listdir(OUT)))
