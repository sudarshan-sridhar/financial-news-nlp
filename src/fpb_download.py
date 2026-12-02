"""Download FinancialPhraseBank-v1.0.zip from the HF repo (takala/financial_phrasebank) and
parse Sentences_*Agree.txt (sentence@label, latin-1) into CSVs. Usage: python -E -P fpb_download.py OUT_DIR

The four files differ in how many annotators had to agree on the label (50, 66, 75 or 100 percent).
Later scripts use the 75agree file."""
import sys, os, csv, zipfile, shutil
from huggingface_hub import hf_hub_download
# output folder, created if needed
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
# download the raw zip from the dataset repo (the dataset loading script is not used, only the file)
p = hf_hub_download("takala/financial_phrasebank", "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset")
# keep a copy of the zip next to the CSVs
zp = os.path.join(out, "FinancialPhraseBank-v1.0.zip"); shutil.copy(p, zp)
with zipfile.ZipFile(zp) as z:
    # only the four Sentences_*Agree.txt files are needed
    names = [n for n in z.namelist() if n.endswith(".txt") and "Sentences_" in n]
    for n in names:
        rows = []
        # the text files are latin-1 encoded; each line is "sentence@label"
        for line in z.read(n).decode("latin-1").splitlines():
            line = line.strip()
            if not line: continue
            # split on the last @ only, since a sentence can contain an @ itself
            s, lab = line.rsplit("@", 1)
            rows.append((s.strip(), lab.strip()))
        # output name like sentences_75agree, built from Sentences_75Agree.txt
        cfg = "sentences_" + os.path.basename(n).replace("Sentences_", "").replace("Agree.txt", "agree").lower()
        # write a UTF-8 CSV with a header row
        with open(os.path.join(out, f"{cfg}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["sentence", "label"]); w.writerows(rows)
        # print row count and the label names found as a check
        print(cfg, len(rows), sorted(set(r[1] for r in rows)))
