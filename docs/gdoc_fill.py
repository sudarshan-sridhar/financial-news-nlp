"""After tables are inserted: read the saved read_doc JSON, emit cell-fill + column width + style requests.
python -E -P gdoc_fill.py READ_DOC_JSON WIDTHS_JSON -> prints one JSON array (fills, widths, then styles)"""
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8")); W = json.loads(sys.argv[2])
body = d["content"]["tabs"][0]["documentTab"]["body"]["content"]
T = json.load(open("gdoc_tables.json")); tables = [e for e in body if "table" in e]
assert len(tables) == len(T), (len(tables), len(T))
cells = []
for ti, t in enumerate(tables):
    for r, row in enumerate(t["table"]["tableRows"]):
        for c, cell in enumerate(row["tableCells"]): cells.append((cell["content"][0]["startIndex"], T[ti]["rows"][r][c]))
cells.sort(key=lambda x: -x[0])
pre = []
for ti, t in enumerate(tables):
    for ci, w in enumerate(W[ti]):
        pre.append({"updateTableColumnProperties": {"tableStartLocation": {"index": t["startIndex"]}, "columnIndices": [ci], "tableColumnProperties": {"widthType": "FIXED_WIDTH", "width": {"magnitude": w, "unit": "PT"}}, "fields": "widthType,width"}})
fills = [{"insertText": {"location": {"index": i}, "text": s}} for i, s in cells]
sty = []; shift = 0
for ti, t in enumerate(tables):
    rows = T[ti]["rows"]; ins = sum(len(c) for r in rows for c in r); hdr = sum(len(c) for c in rows[0])
    s = t["startIndex"] + shift; e = t["endIndex"] + shift + ins; r0 = t["table"]["tableRows"][0]; hs = r0["startIndex"] + shift; he = r0["endIndex"] + shift + hdr
    sty.append({"updateTextStyle": {"range": {"startIndex": s, "endIndex": e}, "textStyle": {"bold": False, "fontSize": {"magnitude": 9, "unit": "PT"}, "weightedFontFamily": {"fontFamily": "Calibri", "weight": 400}, "foregroundColor": {"color": {"rgbColor": {"red": 0, "green": 0, "blue": 0}}}}, "fields": "bold,fontSize,weightedFontFamily,foregroundColor"}})
    sty.append({"updateTextStyle": {"range": {"startIndex": hs, "endIndex": he}, "textStyle": {"bold": True}, "fields": "bold"}})
    sty.append({"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": e}, "paragraphStyle": {"spaceBelow": {"magnitude": 0, "unit": "PT"}}, "fields": "spaceBelow"}})
    shift += ins
print(json.dumps(pre + fills + sty, separators=(",", ":")))
