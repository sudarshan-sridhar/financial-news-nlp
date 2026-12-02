"""Normalized number check of BART summaries against source transcripts (all 495 test docs).
Usage: python -E -P factual_check.py PRED_JSON ECTS_DIR OUT_JSON

Idea: a summary number is "supported" if the same number also appears in the source transcript.
Numbers are normalized first so that "5%" and "5 percent", or "$3" and "3", count as the same.
This is only a rough check for made up figures; it does not check that a number is attached to the right fact."""
import sys, json, re, os
# the predictions file written by ectsum_bart.py, and the folder with the source transcripts
preds=json.load(open(sys.argv[1])); root=sys.argv[2]

# return the set of normalized numbers found in a text
def norm_nums(t):
    # lowercase and drop thousands separators so "1,200" becomes "1200"
    t=t.lower().replace(",","")
    # remove quarter names like q1 to q4 so the digit is not read as a number
    t=re.sub(r"\bq([1-4])\b","",t)
    # "5 percent" and "5 %" become "5"
    t=re.sub(r"(\d)\s*(percent|%)",r"\1",t)
    # drop the dollar sign in front of a number
    t=re.sub(r"\$\s*(\d)",r"\1",t)
    # "50 cents" becomes 0.5 so it matches a dollar figure written as 0.50
    t=re.sub(r"(\d+)\s*cents?",lambda m:str(int(m.group(1))/100),t)
    out=set()
    # find integers and decimals
    for x in re.findall(r"\d+(?:\.\d+)?",t):
        # ignore single digits such as "2 segments" (too common); trailing zeros are removed from decimals so 0.50 equals 0.5
        if len(x)>=2 or "." in x: out.add(x.rstrip("0").rstrip(".") if "." in x else x)
    return out

# counters: docs checked, docs with a bad number, numbers checked, unsupported numbers, per document records
tot=0; docs_bad=0; nums=0; bad=0; per=[]
for p in preds:
    # read the source transcript that belongs to this prediction
    src=open(os.path.join(root,p["doc"]),encoding="utf-8",errors="replace").read()
    # S = numbers in the source, B = numbers in the BART summary, miss = summary numbers that the source does not contain
    S=norm_nums(src); B=norm_nums(p["bart"]); miss=B-S
    tot+=1; nums+=len(B); bad+=len(miss)
    if miss: docs_bad+=1
    per.append({"doc":p["doc"],"n_numbers":len(B),"unsupported":sorted(miss)})
# overall shares; max(nums,1) avoids dividing by zero if no summary has numbers
R={"n_docs":tot,"docs_with_unsupported_number":docs_bad,"share_docs":round(docs_bad/tot,3),"numbers_total":nums,"numbers_unsupported":bad,"share_numbers":round(bad/max(nums,1),3)}
# save the totals and the per document details, and print the totals
json.dump({"summary":R,"per_doc":per},open(sys.argv[3],"w"),indent=1); print(R)
