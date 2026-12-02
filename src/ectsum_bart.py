"""Fine-tune BART-base on ECTSum (head truncation to 1024 tokens), evaluate ROUGE + BERTScore on test.
Usage: python -E -P ectsum_bart.py DATA_FINAL_DIR RESULTS_DIR RUNS_DIR [--epochs 2] [--max_test N]

Overview of what this script does, in order:
  1. read the ECTSum earnings call transcripts and their reference bullet summaries
  2. score the pretrained BART-base with no fine-tuning on 50 validation calls (zero-shot reference point)
  3. fine-tune BART-base for a few epochs, keeping the epoch with the best validation ROUGE-L
  4. decode the test set with beam search and report ROUGE (and optionally BERTScore)
  5. write the metrics and the test predictions to JSON files in RESULTS_DIR
The transcripts are longer than BART's 1024 token input limit, so the tokenizer simply
cuts each one off after the first 1024 tokens (head truncation). ectsum_bart_v2.py tries
a smarter selection of sentences instead."""
import sys, os, json, time, argparse, re
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup
from rouge_score import rouge_scorer

# ---- command line arguments ----
# three positional paths, then the training and decoding hyperparameters
ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("res_dir")
ap.add_argument("runs_dir")
# small batch of 2 with gradient accumulation of 8 gives an effective batch of 16 without running out of GPU memory
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--bs", type=int, default=2)
# max_in is BART's input limit and max_out is the longest summary we let it write
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--max_in", type=int, default=1024)
ap.add_argument("--max_out", type=int, default=128)
# max_test and max_train let me run a quick smoke test on a few documents (0 means use everything)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max_test", type=int, default=0)
ap.add_argument("--max_train", type=int, default=0)
# BERTScore is slow and downloads a model, so it is off unless asked for
ap.add_argument("--bertscore", action="store_true")
a = ap.parse_args()

# fix the random seeds so the shuffling of training data is repeatable
torch.manual_seed(a.seed)
np.random.seed(a.seed)
# use the GPU when there is one, otherwise fall back to CPU
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- data loading ----
# read one text file, replacing any bad bytes instead of crashing
def read(p):
    with open(p, encoding="utf-8", errors="replace") as f: return f.read()
# load one split as a list of (file name, transcript, summary); only files that have both a transcript and a summary are kept
def load(split):
    de, ds = os.path.join(a.root, split, "ects"), os.path.join(a.root, split, "gt_summaries")
    # sorted so the order is the same on every run
    names = sorted(n for n in os.listdir(de) if os.path.exists(os.path.join(ds, n)))
    # collapse all whitespace in the transcript into single spaces; strip the summary ends
    return [(n, " ".join(read(os.path.join(de, n)).split()), read(os.path.join(ds, n)).strip()) for n in names]
D = {s: load(s) for s in ["train", "val", "test"]}
# optionally shrink the training and test sets for quick checks
if a.max_train: D["train"] = D["train"][:a.max_train]
if a.max_test: D["test"] = D["test"][:a.max_test]

# ---- model and tokenizer ----
# BART-base is small enough to fine-tune on one GPU and is already trained for summarization style denoising
name = "facebook/bart-base"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name).to(dev)

# turn a list of (name, transcript, summary) items into model inputs and label ids
def batch(items):
    # encoder input: transcripts cut off at max_in tokens and padded to the longest one in the batch
    x = tok([t for _, t, _ in items], truncation=True, max_length=a.max_in, padding=True, return_tensors="pt")
    # decoder target: the bullet summary on one line, cut at max_out tokens
    y = tok(text_target=[s.replace("\n", " ") for _, _, s in items], truncation=True, max_length=a.max_out, padding=True, return_tensors="pt")
    # padding positions get -100 so the cross entropy loss ignores them
    lab = y["input_ids"].clone()
    lab[lab == tok.pad_token_id] = -100
    return {k: v.to(dev) for k, v in x.items()}, lab.to(dev)

# generate summaries for a list of items, 8 at a time, with no gradient tracking
@torch.no_grad()
def generate(items, bs=8):
    model.eval()
    outs = []
    for i in range(0, len(items), bs):
        x, _ = batch(items[i:i+bs])
        # bf16 autocast makes generation faster and lighter on memory on the GPU; it is turned off on CPU
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            # beam search with 4 beams; min_new_tokens stops very short outputs;
            # no_repeat_ngram_size=3 stops the model repeating the same phrase
            g = model.generate(**x, num_beams=4, max_new_tokens=a.max_out, min_new_tokens=16, no_repeat_ngram_size=3, length_penalty=1.0)
        outs.extend(tok.batch_decode(g, skip_special_tokens=True))
    return outs

# ---- metrics ----
# ROUGE-1, ROUGE-2 and ROUGE-L with stemming, the standard metrics for summarization
sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
# average ROUGE F1 over all documents, reported as a percentage with 2 decimals
def rouge(preds, refs):
    r = {k: [] for k in ["rouge1", "rouge2", "rougeL"]}
    for p, g in zip(preds, refs):
        # score(target, prediction): the reference goes first
        s = sc.score(g, p)
        for k in r: r[k].append(s[k].fmeasure)
    return {k: round(100 * float(np.mean(v)), 2) for k, v in r.items()}

# results dictionary that gets saved at the end, starting with the run setup
R = {"model": name, "device": dev, "seed": a.seed, "long_input": f"head truncation to {a.max_in} tokens", "n_train": len(D["train"]), "n_val": len(D["val"]), "n_test": len(D["test"])}

# ---- zero-shot reference point ----
# zero-shot (pretrained, no fine-tune) on a small val sample for reference
t0 = time.time()
zs = generate(D["val"][:50])
R["pretrained_zero_shot_val50"] = rouge(zs, [s for _, _, s in D["val"][:50]])
print("pretrained zero-shot val50", R["pretrained_zero_shot_val50"], flush=True)

# ---- optimizer and learning rate schedule ----
# AdamW with a little weight decay
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
# optimizer steps in total: batches are grouped into chunks of bs*accum, rounded up (ceiling division)
steps = a.epochs * ((len(D["train"]) + a.bs * a.accum - 1) // (a.bs * a.accum))
# linear decay to zero after a warmup over the first 6 percent of steps
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
# not used: bf16 does not need a loss scaler the way fp16 does
scaler = None
# hist keeps per epoch numbers; best and best_state track the best validation ROUGE-L so far
hist, best, best_state = [], -1, None
t0 = time.time()

# ---- training loop ----
for ep in range(a.epochs):
    model.train()
    # a fresh random order of the training documents every epoch
    perm = np.random.permutation(len(D["train"]))
    # running loss total and example count, for the average train loss
    tot = 0
    n = 0
    opt.zero_grad()
    for bi, i in enumerate(range(0, len(perm), a.bs)):
        items = [D["train"][j] for j in perm[i:i+a.bs]]
        x, lab = batch(items)
        # forward pass in bf16; divide the loss by accum so the summed gradients average over the accumulated batches
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = model(**x, labels=lab).loss / a.accum
        # backward adds to the gradients; tot undoes the division so the logged loss is per example
        loss.backward()
        tot += loss.item() * a.accum * len(items)
        n += len(items)
        # only update the weights after accum small batches
        if (bi + 1) % a.accum == 0:
            # clip the gradient norm to 1.0 to keep training stable, then step the optimizer and the schedule
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
        # progress line every 100 batches
        if bi % 100 == 0: print(f"ep{ep+1} step{bi} loss {tot/max(n,1):.4f} {time.time()-t0:.0f}s", flush=True)
    # validate on the first 100 validation calls (full validation would take too long every epoch)
    vs = D["val"][:100]
    pv = generate(vs)
    rv = rouge(pv, [s for _, _, s in vs])
    hist.append({"epoch": ep + 1, "train_loss": round(tot / n, 4), "val100_rouge": rv, "elapsed_s": round(time.time() - t0)})
    print(hist[-1], flush=True)
    # keep the weights from the epoch with the best validation ROUGE-L; saved on CPU so they do not use GPU memory
    if rv["rougeL"] > best:
        best = rv["rougeL"]
        R["best_epoch"] = ep + 1
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

# ---- final evaluation on the test set ----
# go back to the best epoch and save the checkpoint
model.load_state_dict(best_state)
os.makedirs(a.runs_dir, exist_ok=True)
torch.save(best_state, os.path.join(a.runs_dir, "bart_base_ectsum_best.pt"))
# decode the whole test set and time it; train_seconds is the time from t0 to here
t1 = time.time()
preds = generate(D["test"])
refs = [s for _, _, s in D["test"]]
R["test_rouge"] = rouge(preds, refs)
R["test_gen_seconds"] = round(time.time() - t1)
R["train_seconds"] = round(t1 - t0)
# average predicted length in words, to compare with the reference summary length
R["pred_words_mean"] = round(float(np.mean([len(p.split()) for p in preds])), 1)
print("TEST ROUGE", R["test_rouge"], flush=True)
# BERTScore compares meaning with contextual embeddings, which ROUGE word overlap cannot do
if a.bertscore:
    from bert_score import score as bs
    # no baseline rescaling, so the raw F1 is reported
    P, Rr, F = bs(preds, refs, lang="en", rescale_with_baseline=False, device=dev)
    R["test_bertscore_f1"] = round(float(F.mean()), 4)
    print("BERTScore F1", R["test_bertscore_f1"], flush=True)

# ---- save results ----
# record the training history and the hyperparameters actually used
R["history"] = hist
R["hparams"] = {"epochs": a.epochs, "lr": a.lr, "batch_size": a.bs, "grad_accum": a.accum, "effective_batch": a.bs * a.accum, "max_in": a.max_in, "max_out": a.max_out, "beams": 4, "no_repeat_ngram": 3, "precision": "bf16 autocast"}
# metrics file
json.dump(R, open(os.path.join(a.res_dir, "ectsum_bart.json"), "w"), indent=2)
# per document predictions next to the references, used later for the error analysis
json.dump([{"doc": n, "reference": s, "bart": p} for (n, _, s), p in zip(D["test"], preds)], open(os.path.join(a.res_dir, "ectsum_bart_test_preds.json"), "w"), indent=1)
print("done")
