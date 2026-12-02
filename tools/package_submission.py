"""Assemble the final submission folder and ZIP. Run from the repository root after the report, slides,
figures and text files have been built: python tools/package_submission.py
The recorded presentation (.mp4) is added by hand before the ZIP is uploaded."""
import os, shutil, zipfile

D = "12_07_2026"
NAME = f"BARTStreet_FinancialNewsSummarization_Final_Submission_{D}"
OUT = os.path.join("final", NAME)
if os.path.isdir(OUT): shutil.rmtree(OUT)
os.makedirs(OUT)
# top-level deliverables, already named to the course convention
for f in sorted(os.listdir("final")):
    p = os.path.join("final", f)
    if os.path.isfile(p) and f.startswith("BARTStreet_") and not f.endswith(".zip"): shutil.copy2(p, OUT)
# runnable code
for sub in ["src", "tools"]:
    shutil.copytree(sub, os.path.join(OUT, "code", sub), ignore=shutil.ignore_patterns("__pycache__", "build_readme.py"))
shutil.copy2("requirements.txt", os.path.join(OUT, "code"))
# results and figures
shutil.copytree("results", os.path.join(OUT, "results"))
shutil.copytree("figures", os.path.join(OUT, "figures"), ignore=shutil.ignore_patterns("_*"))
# datasets small enough to include (ECTSum is linked in the DataAccess file)
os.makedirs(os.path.join(OUT, "data", "fpb")); os.makedirs(os.path.join(OUT, "data", "fiqa"))
for f in os.listdir("data/fpb"):
    if f.endswith(".csv") or f.endswith(".json"): shutil.copy2(os.path.join("data/fpb", f), os.path.join(OUT, "data", "fpb"))
for f in os.listdir("data/fiqa"):
    if f.endswith(".csv"): shutil.copy2(os.path.join("data/fiqa", f), os.path.join(OUT, "data", "fiqa"))
zpath = os.path.join("final", NAME + ".zip")
if os.path.exists(zpath): os.remove(zpath)
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT):
        for f in files:
            full = os.path.join(root, f); z.write(full, os.path.join(NAME, os.path.relpath(full, OUT)))
with zipfile.ZipFile(zpath) as z:
    bad = z.testzip(); n = len(z.namelist())
print("zip", zpath, round(os.path.getsize(zpath) / 1e6, 2), "MB,", n, "files, integrity", "OK" if bad is None else bad)
