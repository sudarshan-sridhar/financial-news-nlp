"""Write the supporting text files for the final submission (README, Dependencies, DataAccess,
Configuration, ExperimentalResults and the combined code file). Run from the repository root:
python tools/build_submission_texts.py"""
import json, os, statistics as st

D = "12_07_2026"
P = "final/BARTStreet_FinancialNewsSummarization"
HEAD = ("Team BART Street: Raima Arif, Sudarshan Sridhar, Firas Abueida\n"
        "CIS 511 Final Project: Domain-Specific Financial News Summarization and Aspect-Based Event Extraction\n\n")
os.makedirs("final", exist_ok=True)


def W(name, body):
    with open(f"{P}_{name}_{D}.txt", "w", encoding="utf-8") as f:
        f.write(HEAD + body.strip() + "\n")


W("README", """
README: HOW TO SET UP AND RUN THE PROJECT

1. WHAT IS IN THIS SUBMISSION
  ..._Final_Report_12_07_2026.docx / .pdf      final written report (team contribution is Section 9)
  ..._Final_Code_12_07_2026.txt                all Python source in one file, one commented section per script
  ..._README_12_07_2026.txt                    this file
  ..._Dependencies_12_07_2026.txt              Python version, packages, hardware
  ..._DataAccess_12_07_2026.txt                where each dataset comes from and how to prepare it
  ..._Configuration_12_07_2026.txt             hyperparameters, seeds, decoding settings for every experiment
  ..._ExperimentalResults_12_07_2026.txt       every result table in plain text
  ..._Final_Slides_12_07_2026.pptx / .pdf      presentation slides
  ..._Final_Presentation_12_07_2026.mp4        recorded presentation
  code/        the same source as separate .py files (src/ and tools/), ready to run
  data/        Financial PhraseBank CSV files, the saved seed-42 split, and the FiQA headline files
  results/     one JSON file per experiment plus the saved model predictions
  figures/     the six figures used in the report and slides

2. SETUP
  Python 3.13 with the packages in the Dependencies file. A CUDA GPU with 8 GB is enough.
    pip install torch --index-url https://download.pytorch.org/whl/cu128
    pip install -r code/requirements.txt

3. DATA
  Financial PhraseBank and FiQA files are included under data/. ECTSum is cloned from its public repository
  (see the DataAccess file):
    git clone https://github.com/rajdeep345/ECTSum data/ectsum/ECTSum

4. RUN ORDER (run from the submission root so that data/ and results/ resolve; each command writes JSON into results/)
  Statistics and baselines
    python code/src/ectsum_stats_baseline.py data/ectsum/ECTSum/data/final results
    python code/src/fpb_stats_baseline.py data/fpb results
  Sentiment (about 1 minute each on the GPU)
    python code/src/fpb_finbert.py data/fpb results runs --epochs 3
    python code/src/fpb_finbert.py data/fpb results runs --epochs 3 --seed 1 --tag _seed1
    python code/src/fpb_finbert.py data/fpb results runs --epochs 3 --seed 2 --tag _seed2
    python code/src/fpb_heldout_fiqa.py data/fpb data/fiqa runs results
    python code/src/fpb_heldout_fiqa.py data/fpb data/fiqa runs results 0.1
  Summarization (about 6 minutes each)
    python code/src/ectsum_bart.py data/ectsum/ECTSum/data/final results runs --epochs 2 --bertscore
    python code/src/ectsum_bart_v2.py data/ectsum/ECTSum/data/final results runs --tag salient --select salient --epochs 2 --bertscore
    python code/src/ectsum_bart_v2.py data/ectsum/ECTSum/data/final results runs --tag head_3ep --select head --epochs 3
    python code/src/ectsum_bart_v2.py data/ectsum/ECTSum/data/final results runs --tag head_sweep --select head --ckpt runs/bart_base_ectsum_best.pt --sweep --bertscore
  Number-support check (one call per summarizer)
    python code/src/factual_check.py results/ectsum_bart_test_preds.json data/ectsum/ECTSum/data/final/test/ects results/factual_check_head.json
    python code/src/factual_check.py results/ectsum_bart_salient_test_preds.json data/ectsum/ECTSum/data/final/test/ects results/factual_check_salient.json
    python code/src/factual_check.py results/ectsum_bart_head_3ep_test_preds.json data/ectsum/ECTSum/data/final/test/ects results/factual_check_head_3ep.json
    python code/src/factual_check.py results/ectsum_bart_head_sweep_test_preds.json data/ectsum/ECTSum/data/final/test/ects results/factual_check_head_sweep.json
  Events and entities
    python code/src/event_rules.py data/fpb results
  Figures
    python code/tools/make_figures.py

5. WHAT TO EXPECT
  Final summarizer (salient-sentence input): ROUGE-1 36.26, ROUGE-2 23.58, ROUGE-L 32.34, BERTScore 0.877 on the 495 ECTSum test calls.
  Fine-tuned FinBERT, seed 42: accuracy 0.965, macro-F1 0.952 on the 345 PhraseBank test sentences.
  GPU runs can differ in the last decimal place between machines; the saved predictions in results/ are the ones reported.

6. NOTES
  Model weights are written to runs/ and are not included because of size (about 700 MB); every model retrains in under 15 minutes.
  All seeds are fixed at 42 unless a --seed argument is given.
""")

W("Dependencies", """
ENVIRONMENT AND DEPENDENCIES

Python            3.13 (tested on 3.13.9, Windows 11)
GPU               NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB, CUDA 12.8
torch             2.11.0+cu128
transformers      4.45 or newer
accelerate        current release
sentencepiece     current release
huggingface_hub   current release
scikit-learn      1.5 or newer
pandas, numpy     current releases
rouge-score       0.1.2
bert-score        0.3.13
matplotlib        3.10 (figures only)
python-pptx       1.0 (slides only)
pillow            current release

Pretrained checkpoints (downloaded automatically from the Hugging Face Hub on first run)
  facebook/bart-base        summarizer
  ProsusAI/finbert          sentiment
  dslim/bert-base-NER       company names
  roberta-large             BERTScore

Install
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  pip install transformers accelerate sentencepiece huggingface_hub scikit-learn pandas numpy rouge-score bert-score matplotlib python-pptx pillow

Runtime on the GPU above: FinBERT fine-tuning about 1 minute, BART fine-tuning about 4 minutes plus 2 minutes of
test generation, BERTScore about 1 minute. CPU only works but is much slower.
""")

W("DataAccess", """
DATA ACCESS AND PREPARATION

1. ECTSum (summarization)                         NOT included, public link
   Source   https://github.com/rajdeep345/ECTSum  (Mukherjee et al., EMNLP 2022), licence GPL-3.0
   Get it   git clone https://github.com/rajdeep345/ECTSum data/ectsum/ECTSum
   Used     data/ectsum/ECTSum/data/final/{train,val,test}/ects (transcripts) and gt_summaries (references)
   Split    released split, unchanged: 1,681 train / 249 validation / 495 test
   Why not included: 2,425 transcript and summary pairs under a separate licence; the clone is one command.

2. Financial PhraseBank (sentiment)               INCLUDED in data/fpb
   Source   Malo et al. (2014), mirrored at https://huggingface.co/datasets/takala/financial_phrasebank,
            licence CC BY-NC-SA 3.0 (non-commercial)
   Files    sentences_50agree.csv, sentences_66agree.csv, sentences_75agree.csv, sentences_allagree.csv
   Rebuild  python code/src/fpb_download.py data/fpb
   Used     sentences_75agree.csv (3,453 sentences; 5 exact duplicates removed, leaving 3,448)
   Split    data/fpb/split_seed42.json holds the row indices: 2,758 train / 345 dev / 345 test (stratified, seed 42)

3. FiQA 2018 task 1 headlines (held-out check)    INCLUDED in data/fiqa
   Source   Maia et al. (2018), mirrored at https://huggingface.co/datasets/pauri32/fiqa-2018
   Files    train.csv, validation.csv, test.csv (all three are used only for testing)
   Prepare  the script keeps rows with format = headline, removes duplicate sentences (436 remain), and maps the
            sentiment score to three classes with a threshold of plus or minus 0.2 (0.1 for the second run)

No private or personal data is used. All three datasets are public research releases and are cited in the report.
""")

W("Configuration", """
MODEL CONFIGURATION, HYPERPARAMETERS AND SEEDS

SUMMARIZATION (src/ectsum_bart.py, src/ectsum_bart_v2.py)
  model                 facebook/bart-base (139M parameters)
  input                 head truncation: first 1,024 tokens
                        salient sentences: TF-IDF (1-2 grams, min_df 2, English stop words, sublinear tf) cosine similarity
                        to the centroid of the training reference summaries; best sentences kept in original order up to 760 words
  target length         128 tokens (truncated)
  optimizer             AdamW, learning rate 3e-5, weight decay 0.01
  schedule              linear warm-up over 6 percent of steps, then linear decay
  batch                 2 with gradient accumulation 8 (effective 16)
  epochs                2 (3 in the head_3ep ablation); best epoch by ROUGE-L on the first 100 validation calls
  gradient clipping     1.0
  precision             bfloat16 autocast
  decoding              beam search, 4 beams, no_repeat_ngram_size 3, min_new_tokens 16, max_new_tokens 128, length_penalty 1.0
  decoding grid         min_new_tokens in {16, 32, 48, 64} x length_penalty in {1.0, 1.5, 2.0}, scored on 100 validation calls
  seed                  42
  evaluation            ROUGE-1/2/L F1 with stemming (rouge-score); BERTScore F1 (roberta-large, no baseline rescaling)

SENTIMENT (src/fpb_finbert.py)
  model                 ProsusAI/finbert
  max length            96 tokens
  optimizer             AdamW, learning rate 2e-5, weight decay 0.01
  schedule              linear warm-up over 10 percent of steps, then linear decay
  batch                 16
  epochs                3; best epoch by development macro-F1 (epoch 1 for every seed)
  gradient clipping     1.0
  seeds                 42, 1, 2
  label mapping         ProsusAI/finbert order (positive, negative, neutral) mapped to (negative, neutral, positive)

SENTIMENT BASELINE (src/fpb_stats_baseline.py)
  features              TF-IDF, word 1-2 grams
  classifier            logistic regression, class_weight balanced, seed 42

EVENTS AND ENTITIES (src/event_rules.py)
  event categories      earnings result, guidance, acquisition or merger, financing or share issue, contract or order, management change
  method                regular-expression trigger patterns per category; money and percent pattern
  entities              dslim/bert-base-NER with simple aggregation; ORG spans kept

NUMBER-SUPPORT CHECK (src/factual_check.py)
  normalisation         lower-case; remove thousands separators and quarter labels; "percent" and "%" to bare number;
                        dollar sign removed; "N cents" to dollars; single digits without a decimal point ignored
  rule                  a generated number is unsupported if its normalised form does not occur in the full transcript

DATA SPLITS
  ECTSum                released split, 1,681 / 249 / 495
  Financial PhraseBank  75 percent agreement, duplicates removed, stratified 80/10/10, seed 42 (indices in data/fpb/split_seed42.json)
  FiQA headlines        436 after de-duplication, test only, threshold 0.2 (and 0.1)

HARDWARE
  One NVIDIA RTX 5060 laptop GPU, 8 GB. Peak memory about 6 GB for BART training.
""")

# ---------------- experimental results, generated from the JSON files ----------------
R = lambda n: json.load(open(os.path.join("results", n), encoding="utf-8"))
L = ["EXPERIMENTAL RESULTS (generated from the JSON files in results/)", "",
     "TABLE 1. Summarization, ECTSum test split (495 calls). ROUGE F1 x 100.",
     "Unsupported = summaries with a number absent from the transcript / generated numbers absent.",
     f"{'System':<46}{'R-1':>7}{'R-2':>7}{'R-L':>7}{'BERTScore':>11}{'Words':>7}{'Unsupported':>16}"]
b = R("ectsum_baseline.json")["rouge_f1_test"]
for name, key in [("Lead-4", "lead4"), ("TF-IDF top-4 sentences", "tfidf_top4")]:
    L.append(f"{name:<46}{b[key]['rouge1']:>7.2f}{b[key]['rouge2']:>7.2f}{b[key]['rougeL']:>7.2f}{'n/a':>11}{'n/a':>7}{'n/a':>16}")
CONFIGS = [("BART-base, head truncation, 2 epochs", "ectsum_bart.json", "factual_check_head.json"),
           ("BART-base, head truncation, 3 epochs", "ectsum_bart_head_3ep.json", "factual_check_head_3ep.json"),
           ("BART-base, head truncation, long decoding", "ectsum_bart_head_sweep.json", "factual_check_head_sweep.json"),
           ("BART-base, salient-sentence input (final)", "ectsum_bart_salient.json", "factual_check_salient.json")]
for name, f, fc in CONFIGS:
    d = R(f); t = d["test_rouge"]; s = R(fc)["summary"]; bs = d.get("test_bertscore_f1"); bs = f"{bs:.3f}" if bs else "n/a"
    words = d.get("pred_words_mean", "n/a")
    uns = f"{round(100 * s['share_docs'])}% / {round(100 * s['share_numbers'])}%"
    L.append(f"{name:<46}{t['rouge1']:>7.2f}{t['rouge2']:>7.2f}{t['rougeL']:>7.2f}{bs:>11}{words:>7}{uns:>16}")
L += ["", "Number-support detail (test, 495 summaries)"]
for name, f, fc in CONFIGS:
    s = R(fc)["summary"]
    L.append(f"  {name:<44} summaries with unsupported number {s['docs_with_unsupported_number']:>4} of {s['n_docs']}   numbers unsupported {s['numbers_unsupported']:>5} of {s['numbers_total']}")
L += ["", "Decoding grid, head-truncation model, 100 validation calls", f"  {'min_new':>8}{'len_pen':>9}{'R-1':>8}{'R-2':>8}{'R-L':>8}{'words':>8}"]
for g in R("ectsum_bart_head_sweep.json")["sweep_val100"]:
    L.append(f"  {g['min_new']:>8}{g['len_pen']:>9}{g['rouge1']:>8.2f}{g['rouge2']:>8.2f}{g['rougeL']:>8.2f}{g['pred_words']:>8}")

fb = R("fpb_baseline.json"); fin = R("fpb_finbert.json")
row = lambda name, acc, f1, n, u, p: f"{name:<50}{acc:>10.3f}{f1:>10.3f}{n:>8.2f}{u:>8.2f}{p:>8.2f}"
L += ["", "TABLE 2. Sentiment, Financial PhraseBank test split (345 sentences)",
      f"{'Model':<50}{'Accuracy':>10}{'Macro-F1':>10}{'F1 neg':>8}{'F1 neu':>8}{'F1 pos':>8}"]
L.append(row("Majority class (neutral)", fb["majority_baseline"]["accuracy"], fb["majority_baseline"]["macro_f1"], 0.0, 0.77, 0.0))
t = fb["tfidf_logreg"]; p = t["per_class_f1"]
L.append(row("TF-IDF 1-2 gram + logistic regression", t["accuracy"], t["macro_f1"], p["negative"], p["neutral"], p["positive"]))
t = fin["zero_shot_test"]; p = t["per_class_f1"]
L.append(row("FinBERT released checkpoint (saw PhraseBank)", t["accuracy"], t["macro_f1"], p["negative"], p["neutral"], p["positive"]))
runs = [R(f"fpb_finbert{x}.json")["finetune_test"] for x in ["", "_seed1", "_seed2"]]
for sd, r in zip([42, 1, 2], runs):
    p = r["per_class_f1"]; L.append(row(f"FinBERT fine-tuned, seed {sd}", r["accuracy"], r["macro_f1"], p["negative"], p["neutral"], p["positive"]))
m = lambda k: st.mean(r["per_class_f1"][k] for r in runs)
L.append(row("FinBERT fine-tuned, mean of 3 seeds (final)", st.mean(r["accuracy"] for r in runs), st.mean(r["macro_f1"] for r in runs), m("negative"), m("neutral"), m("positive")))
L += ["", "Confusion matrices, test split (rows gold, columns predicted; order negative, neutral, positive)",
      "  TF-IDF + logistic regression   " + str(fb["tfidf_logreg"]["confusion_matrix_rows_true_cols_pred"]["matrix"]),
      "  FinBERT fine-tuned, seed 42    " + str(fin["finetune_test"]["confusion"])]

L += ["", "TABLE 3. Held-out sentiment check, FiQA 2018 headlines (436)"]
for th, f in [(0.2, "fiqa_heldout.json"), (0.1, "fiqa_heldout_th0.1.json")]:
    if not os.path.exists(os.path.join("results", f)): continue
    q = R(f); L.append(f"  threshold {th}: labels {q['label_counts']}")
    for k, n in [("tfidf_logreg", "TF-IDF + logistic regression"), ("finbert_released", "FinBERT released checkpoint"), ("finbert_finetuned", "FinBERT fine-tuned on our split")]:
        L.append(f"    {n:<38} accuracy {q[k]['accuracy']:.3f}   macro-F1 {q[k]['macro_f1']:.3f}   confusion {q[k]['confusion']}")

ev = R("event_rules.json")
L += ["", "TABLE 4. Events and entities, PhraseBank test split (345 sentences)",
      "  Sentences tagged per category: " + str(ev["event_counts"]),
      f"  Sentences with any event {ev['sentences_with_any_event']}, with two categories {ev['sentences_with_multiple_events']}, with money or percent {ev['sentences_with_money_or_percent']}, with an organisation {ev['sentences_with_org']}",
      "  Entity spans: " + str(ev["entity_counts"]),
      "  Manual review (53 tagged sentences): financing 6 of 7, acquisition 8 of 10, earnings 7 of 10, contract 4 of 10,",
      "    guidance 4 of 10, management change 1 of 6; overall 30 of 53 = 0.57 precision",
      "  Untagged sample: 9 of 40 contained a missed event; estimated recall 0.71",
      "  Entity check: 31 of 40 organisation spans were clean company names"]
W("ExperimentalResults", "\n".join(L))

# ---------------- combined code file ----------------
DESC = {
 "src/ectsum_stats_baseline.py": "ECTSum statistics and extractive baselines (Lead-4, TF-IDF top-4) with the ROUGE harness.",
 "src/fpb_download.py": "Financial PhraseBank download from the Hugging Face mirror; one CSV per agreement subset.",
 "src/fpb_stats_baseline.py": "PhraseBank statistics, duplicate removal, the saved seed-42 split, majority and TF-IDF logistic regression baselines.",
 "src/fpb_finbert.py": "FinBERT: released-checkpoint evaluation and fine-tuning on our split; --seed and --tag give the extra seed runs.",
 "src/ectsum_bart.py": "BART-base summarizer with head truncation; ROUGE and BERTScore on the test split.",
 "src/ectsum_bart_v2.py": "BART-base ablations: salient-sentence input (final model), decoding grid, 3-epoch schedule.",
 "src/factual_check.py": "Number-support check of generated summaries against the source transcripts.",
 "src/event_rules.py": "Six-category rule event tagger, money and percent detector, and NER for company names.",
 "src/fpb_heldout_fiqa.py": "Held-out sentiment check on FiQA 2018 headlines for all three sentiment systems.",
 "tools/make_figures.py": "Draws the six report and slide figures from results/.",
 "tools/build_slides.py": "Builds the presentation deck.",
 "tools/build_submission_texts.py": "Writes these supporting text files and this combined code file.",
}
bar = "# " + "=" * 98
out = [bar, "# Team BART Street: Raima Arif, Sudarshan Sridhar, Firas Abueida",
       "# CIS 511 Final Project: Domain-Specific Financial News Summarization and Aspect-Based Event Extraction",
       "# Combined Python source. Each section below is one script; its original path is in the section header.",
       "# Run order and commands are in the README file submitted with this code.", bar, ""]
for f, desc in DESC.items():
    out += ["", "# " + "#" * 98, f"# FILE: {f}", "# PURPOSE: " + desc, "# " + "#" * 98, ""]
    out.append(open(f, encoding="utf-8").read().rstrip()); out.append("")
with open(f"{P}_Final_Code_{D}.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("written:", sorted(x for x in os.listdir("final") if x.endswith(".txt")))
