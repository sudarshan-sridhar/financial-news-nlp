"""Held-out sentiment check on FiQA 2018 headlines (outside Financial PhraseBank).
Scores TF-IDF+LogReg (trained on our PhraseBank train split), released FinBERT, and our fine-tuned FinBERT.
Usage: python -E -P fpb_heldout_fiqa.py FPB_DIR FIQA_DIR RUNS_DIR RESULTS_DIR

Why: Financial PhraseBank test sentences come from the same source as the training data, so a high
score there could just mean the model learned that source. FiQA headlines are a different dataset,
so the scores here show how well the models carry over to new text.
FiQA gives a sentiment score between -1 and 1, so it is turned into negative / neutral / positive
with a threshold (default 0.2, an optional 5th argument)."""
import sys, os, json
import numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---- arguments and label order ----
fpb_dir, fiqa_dir, runs_dir, res_dir = sys.argv[1:5]
LABELS = ["negative", "neutral", "positive"]; L2I = {l: i for i, l in enumerate(LABELS)}
dev = "cuda" if torch.cuda.is_available() else "cpu"
# ---- load FiQA and build gold labels ----
# FiQA: all splits, headlines only, thresholded score
fq = pd.concat([pd.read_csv(os.path.join(fiqa_dir, f)) for f in ["train.csv", "validation.csv", "test.csv"]])
# keep headlines (not social media posts, which are a different style) and drop repeated sentences
fq = fq[fq["format"] == "headline"].drop_duplicates("sentence").reset_index(drop=True)
# threshold on the absolute score; scores inside [-TH, TH] count as neutral. The default has no tag in the output file names
TH = float(sys.argv[5]) if len(sys.argv) > 5 else 0.2
TAG = "" if TH == 0.2 else f"_th{TH}"
fq["gold"] = np.where(fq.sentiment_score > TH, "positive", np.where(fq.sentiment_score < -TH, "negative", "neutral"))
# X = sentences, y = gold label numbers
X = fq["sentence"].tolist(); y = [L2I[g] for g in fq["gold"]]
R = {"source": "pauri32/fiqa-2018 (FiQA 2018 task 1), headlines only, all splits, deduplicated", "threshold": TH,
     "n": len(fq), "label_counts": fq["gold"].value_counts().to_dict()}
# accuracy, macro-F1 (the main number, since classes are unbalanced), per class F1 and confusion matrix against the FiQA gold labels
def metrics(p):
    return {"accuracy": round(accuracy_score(y, p), 4), "macro_f1": round(f1_score(y, p, average="macro"), 4),
            "per_class_f1": {l: round(float(v), 4) for l, v in zip(LABELS, f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0))},
            "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}

# ---- baseline: TF-IDF + logistic regression ----
# TF-IDF baseline trained on our PhraseBank train split
# the same train rows as in the FinBERT runs, read through the saved split file
df = pd.read_csv(os.path.join(fpb_dir, "sentences_75agree.csv")); sp = json.load(open(os.path.join(fpb_dir, "split_seed42.json")))
tr = df.loc[sp["train"]]
# balanced class weights so the rarer negative class is not ignored
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0))
# train on PhraseBank, then predict on FiQA without any retraining
clf.fit(tr["sentence"], [L2I[l] for l in tr["label"]]); R["tfidf_logreg"] = metrics(clf.predict(X))

# ---- FinBERT models ----
# FinBERT variants
name = "ProsusAI/finbert"; tok = AutoTokenizer.from_pretrained(name)
# predicted class ids (the model's own order) for all FiQA sentences, 64 at a time
@torch.no_grad()
def predict(m):
    m.eval(); out = []
    for i in range(0, len(X), 64):
        b = {k: v.to(dev) for k, v in tok(X[i:i+64], truncation=True, max_length=96, padding=True, return_tensors="pt").items()}
        out.extend(m(**b).logits.argmax(-1).tolist())
    return out
m = AutoModelForSequenceClassification.from_pretrained(name).to(dev)
# ProsusAI/finbert uses the order positive, negative, neutral, so map its ids to our order using the names in its config
hf2ours = {i: L2I[l.lower()] for i, l in m.config.id2label.items()}
# released FinBERT, no training on our data
R["finbert_released"] = metrics([hf2ours[i] for i in predict(m)])
# load our fine-tuned weights into the same model object and score again
m.load_state_dict(torch.load(os.path.join(runs_dir, "finbert_best.pt"), map_location=dev))
p_ft = [hf2ours[i] for i in predict(m)]; R["finbert_finetuned"] = metrics(p_ft)

# ---- save ----
# predictions of the fine-tuned model next to the gold labels for error analysis
fq["finetuned"] = [LABELS[i] for i in p_ft]
fq[["sentence", "sentiment_score", "gold", "finetuned"]].to_csv(os.path.join(res_dir, f"fiqa_heldout{TAG}_preds.csv"), index=False)
json.dump(R, open(os.path.join(res_dir, f"fiqa_heldout{TAG}.json"), "w"), indent=2)
print(json.dumps(R, indent=1))
