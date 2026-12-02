"""Build the final presentation deck with python-pptx. Run from the repository root:
python tools/build_slides.py OUT.pptx
Colours follow the University of Michigan palette (blue 00274C, maize FFCB05). No logo is used."""
import sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

BLUE, MAIZE, INK, GRAY, TINT = RGBColor(0x00, 0x27, 0x4C), RGBColor(0xFF, 0xCB, 0x05), RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x5F, 0x64, 0x69), RGBColor(0xEE, 0xF1, 0xF4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
FOOT = "Team BART Street  |  CIS 511 Graduate NLP  |  Fall 2026"
state = {"n": 0}

def text(slide, x, y, w, h, runs, size=18, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=6, line=1.05):
    """runs: a string, or a list of paragraphs; each paragraph is a string or (string, dict of overrides)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = anchor
    paras = [runs] if isinstance(runs, str) else runs
    for i, p in enumerate(paras):
        t, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = o.get("align", align); para.space_after = Pt(o.get("space", space)); para.line_spacing = line
        r = para.add_run(); r.text = t; f = r.font
        f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold); f.name = o.get("font", font); f.color.rgb = o.get("color", color); f.italic = o.get("italic", False)
    return tb

def bullets(slide, x, y, w, h, items, size=18, gap=10):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, t in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(gap); para.line_spacing = 1.05
        pPr = para._p.get_or_add_pPr(); pPr.set("marL", str(Inches(0.28))); pPr.set("indent", str(-Inches(0.28)))
        from pptx.oxml.ns import qn
        from lxml import etree
        bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
        r = para.add_run(); r.text = t; r.font.size = Pt(size); r.font.name = BODY; r.font.color.rgb = INK
    return tb

def picture(slide, path, x, y, w=None, h=None):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio and centring it."""
    iw, ih = Image.open(path).size; ar = iw / ih
    if w and h:
        if w / h > ar: nw, nh = h * ar, h
        else: nw, nh = w, w / ar
        x += (w - nw) / 2; y += (h - nh) / 2
    elif w: nw, nh = w, w / ar
    else: nw, nh = h * ar, h
    return slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(nw), Inches(nh))

def table(slide, x, y, w, col_w, rows, size=14, row_h=0.42, first_col_bold=False, highlight=None):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shp.table
    tblPr = shp._element.graphic.graphicData.tbl.tblPr
    for a in ("firstRow", "bandRow"): tblPr.set(a, "0")
    style = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
    if style is not None: style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # No Style, Table Grid
    tot = sum(col_w)
    for j, cw in enumerate(col_w): tbl.columns[j].width = Inches(w * cw / tot)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j); c.margin_left = c.margin_right = Inches(0.08); c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE; c.fill.solid()
            c.fill.fore_color.rgb = BLUE if i == 0 else (RGBColor(0xFF, 0xF3, 0xC2) if highlight == i else WHITE)
            tf = c.text_frame; tf.word_wrap = True; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val); r.font.size = Pt(size); r.font.name = BODY
            r.font.bold = (i == 0) or (first_col_bold and j == 0) or (highlight == i); r.font.color.rgb = WHITE if i == 0 else INK
    return shp

def slide(title, notes, dark=False):
    s = prs.slides.add_slide(BLANK); state["n"] += 1
    if dark:
        bg = s.background.fill; bg.solid(); bg.fore_color.rgb = BLUE
    else:
        text(s, 0.7, 0.5, 11.9, 1.0, title, size=30, color=BLUE, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE, line=0.95)
        text(s, 0.7, 7.0, 9.0, 0.3, FOOT, size=11, color=GRAY)
        text(s, 11.6, 7.0, 1.03, 0.3, str(state["n"]), size=11, color=GRAY, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s

def stat(s, x, y, w, number, label, h=1.75):
    box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); box.fill.solid(); box.fill.fore_color.rgb = TINT; box.line.fill.background(); box.shadow.inherit = False
    text(s, x + 0.2, y + 0.15, w - 0.4, 0.85, number, size=40, color=BLUE, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, y + 1.0, w - 0.4, h - 1.1, label, size=14, color=INK)

# 1 Title
s = slide("", "RAIMA. Good afternoon. We are Team BART Street. Our project is about financial text: summarizing earnings calls and pulling sentiment and events out of financial news. I am Raima, and with me are Sudarshan and Firas.", dark=True)
text(s, 0.9, 2.0, 11.5, 2.2, "Domain-Specific Financial News Summarization and Aspect-Based Event Extraction", size=40, color=WHITE, bold=True, font=HEAD, anchor=MSO_ANCHOR.BOTTOM, line=1.0)
text(s, 0.9, 4.5, 11.5, 0.5, "Team BART Street", size=24, color=MAIZE, bold=True)
text(s, 0.9, 5.05, 11.5, 0.45, "Raima Arif, Sudarshan Sridhar, Firas Abueida", size=20, color=WHITE)
text(s, 0.9, 6.5, 11.5, 0.4, "CIS 511 Graduate Natural Language Processing  |  University of Michigan-Dearborn  |  Fall 2026", size=14, color=WHITE)

# 2 Motivation and research questions
s = slide("The facts that matter are buried in long financial text",
          "RAIMA. An earnings call in our data is about 2,800 words. The summary a wire service writes for it is about 44 words. Those few words carry earnings, revenue and guidance. If a model gets one of those numbers wrong, the summary is worse than useless. So we asked three questions. One: can a fine-tuned summarizer beat simple extractive baselines, and can it do that without making facts up? Two: does a finance-trained encoder really beat a simple word-count model on sentiment, and does that still hold on text it has never seen? Three: can simple rules tag financial events well enough that sentiment can be tied to what happened?")
stat(s, 0.7, 1.75, 3.6, "2,842 words", "average earnings-call transcript")
stat(s, 0.7, 3.7, 3.6, "44 words", "average reference summary")
text(s, 4.9, 1.75, 7.7, 0.4, "Research questions", size=20, color=BLUE, bold=True)
bullets(s, 4.9, 2.3, 7.7, 2.6, [
    "Does a fine-tuned summarizer beat extractive baselines on earnings calls, and does it do so without inventing facts?",
    "Does a finance-adapted encoder beat a lexical baseline on sentence sentiment, and does that hold on unseen data?",
    "Can simple rules tag financial events well enough to link sentiment to what happened?"], size=18, gap=12)
text(s, 4.9, 5.3, 7.7, 1.2, "A fluent summary with a wrong earnings figure is worse than no summary.", size=20, color=BLUE, bold=True, font=HEAD)

# 3 Datasets
s = slide("Three public datasets, one fixed evaluation protocol",
          "RAIMA. We use three public datasets. ECTSum gives us earnings calls with short bullet summaries written by journalists. We keep its released split. Financial PhraseBank gives us news sentences labelled negative, neutral or positive. We took the subset where at least 75 percent of annotators agree, removed five duplicates, and made one stratified split with a fixed seed that every script loads. FiQA headlines are our held-out data. No model ever trains on them. All model choices are made on validation data and the test set is scored once.")
table(s, 0.7, 1.8, 11.9, [2.4, 2.6, 3.2, 3.7], [
    ["Dataset", "Task", "Size and split", "Notes"],
    ["ECTSum", "Bullet summaries of earnings calls", "1,681 / 249 / 495 (released split)", "Reuters-written references, about 4 bullets each"],
    ["Financial PhraseBank", "Sentence sentiment, 3 classes", "2,758 / 345 / 345 (seed 42, stratified)", "75% agreement subset, 5 duplicates removed, 62% neutral"],
    ["FiQA 2018 headlines", "Held-out sentiment check", "436 headlines, test only", "Never used for training or tuning"]], size=15, row_h=0.72, first_col_bold=True)
bullets(s, 0.7, 5.0, 11.9, 1.6, [
    "Models are selected on validation or development data only; each final setting is scored on test once.",
    "Seeds are fixed, and the PhraseBank split is saved as a file that every script loads."], size=18, gap=10)

# 4 Preprocessing and the length problem
s = slide("Almost every call is longer than what BART can read",
          "RAIMA. Preprocessing is light on purpose. We clean whitespace and keep every number and company name exactly as written. The real problem is length. BART reads 1,024 tokens, which is about 760 words. The yellow line marks that limit. Almost the whole histogram sits to the right of it: 97.6 percent of calls are longer than 1,024 words. So the model sees only a slice of each call, and how we choose that slice turns out to matter a lot. I will hand over to Sudarshan for the methods.")
picture(s, "figures/fig1_transcript_length.png", 0.7, 1.75, w=7.0, h=4.9)
text(s, 8.2, 1.9, 4.4, 0.4, "Preprocessing", size=20, color=BLUE, bold=True)
bullets(s, 8.2, 2.45, 4.4, 2.3, [
    "Whitespace cleaned; numbers, names and financial terms left untouched",
    "Sentence splitting for the extractive baselines and the selector",
    "Same input rule for baselines and BART"], size=17, gap=10)
stat(s, 8.2, 4.9, 4.4, "97.6%", "of transcripts exceed 1,024 words", h=1.7)

# 5 Pipeline
s = slide("A two-stage pipeline, with a simple baseline at every step",
          "SUDARSHAN. Here is the full pipeline. Stage one is summarization. Because the call is too long, we first choose what goes into the model. The simple way is to cut after the first 1,024 tokens. Our better way is salient-sentence selection: we score every sentence by how similar it is to the training summaries and keep the best 760 words in their original order. BART-base is then fine-tuned to write the bullets. We score the output two ways: ROUGE and BERTScore for overlap, and our own check that every number in the summary really appears in the transcript. Stage two takes single financial sentences. FinBERT gives the sentiment, and a rule tagger with a named-entity model gives the event type and the company.")
picture(s, "figures/fig6_pipeline.png", 0.7, 1.7, w=11.9, h=4.2)
text(s, 0.7, 6.05, 11.9, 0.7, "Baselines: Lead-4 and TF-IDF sentence selection for summaries; majority class and TF-IDF with logistic regression for sentiment.", size=17, color=INK)

# 6 Models and training
s = slide("Models and training setup",
          "SUDARSHAN. Some detail on the models. For summaries we fine-tune BART-base, 139 million parameters, for two epochs with a learning rate of 3e-5 and beam search with four beams. For sentiment we fine-tune FinBERT for three epochs and keep the best epoch on the development set. We repeat that with three seeds to see how stable it is. The event tagger has six categories built from trigger words and short patterns. Everything runs on one laptop GPU with 8 gigabytes, and every setting retrains in under fifteen minutes, so the whole project can be reproduced cheaply.")
table(s, 0.7, 1.8, 11.9, [2.3, 3.0, 6.6], [
    ["Component", "Model", "Key settings"],
    ["Summarization", "facebook/bart-base (139M)", "2 epochs, lr 3e-5, effective batch 16, 4 beams, no repeated trigrams, max 128 output tokens"],
    ["Long input", "Head cut or salient sentences", "First 1,024 tokens, or the 760 words most similar to training summaries (TF-IDF)"],
    ["Sentiment", "ProsusAI/finbert", "3 epochs, lr 2e-5, batch 16, best dev macro-F1 kept, seeds 42 / 1 / 2"],
    ["Events and entities", "Rule tagger + bert-base-NER", "6 event categories from trigger patterns; money and percent detector"]], size=15, row_h=0.74, first_col_bold=True)
text(s, 0.7, 5.75, 11.9, 0.8, "One laptop GPU (RTX 5060, 8 GB). Every configuration retrains in under 15 minutes.", size=18, color=BLUE, bold=True)

# 7 Summarization results
s = slide("Fine-tuned BART beats extractive baselines by a wide margin",
          "SUDARSHAN. Results for summarization on the 495 test calls. The two extractive baselines score below 7 ROUGE-L, because the references are rewritten, so copied sentences rarely match. Fine-tuned BART with the simple head cut reaches 28. Training a third epoch or forcing longer outputs does not help. The highlighted row is our final model. Just changing the input from the head of the call to the salient sentences lifts ROUGE-L to 32.3 and BERTScore to 0.877. Same model, same training, only a better choice of input.")
table(s, 0.7, 1.75, 11.9, [5.2, 1.3, 1.3, 1.3, 1.6, 1.2], [
    ["System (ECTSum test, 495 calls)", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore", "Words"],
    ["Lead-4", "9.36", "1.60", "6.57", "n/a", "n/a"],
    ["TF-IDF top-4 sentences", "7.98", "0.62", "5.51", "n/a", "n/a"],
    ["BART-base, head cut, 2 epochs", "32.09", "17.77", "28.15", "0.870", "21.5"],
    ["BART-base, head cut, 3 epochs", "32.49", "18.13", "28.31", "n/a", "23.5"],
    ["BART-base, head cut, long output", "33.50", "16.58", "27.36", "0.867", "32.9"],
    ["BART-base, salient sentences (final)", "36.26", "23.58", "32.34", "0.877", "19.3"]], size=16, row_h=0.52, highlight=6)
bullets(s, 0.7, 5.65, 11.9, 1.2, [
    "ROUGE-L rises from 6.6 (best baseline) to 28.2 with fine-tuning, and to 32.3 with salient-sentence input.",
    "More epochs and longer outputs do not help."], size=18, gap=8)

# 8 Invented numbers
s = slide("ROUGE hides a problem: most summaries contain invented numbers",
          "SUDARSHAN. This is the most important slide. We checked every number in every generated summary against the full transcript. On the left is ROUGE, which looks great. On the right is the share of summaries with at least one number that is nowhere in the call. For the first BART model that is 76 percent. Forcing longer outputs pushes it to 95 percent. The salient-sentence model brings it down to 53 percent, so it is better on quality and on faithfulness at the same time. But half is still far too many for finance. Firas will now cover sentiment and events.")
picture(s, "figures/fig2_rouge_vs_support.png", 0.7, 1.7, w=11.9, h=4.25)
text(s, 0.7, 6.1, 11.9, 0.7, "Salient-sentence input improves quality and cuts summaries with an unsupported number from 76% to 53%.", size=18, color=BLUE, bold=True)

# 9 Sentiment results
s = slide("FinBERT is strong in domain and much weaker on unseen headlines",
          "FIRAS. For sentiment, the blue bars are the PhraseBank test set. The TF-IDF baseline gets 0.81 macro-F1 and our fine-tuned FinBERT gets 0.95, averaged over three seeds. One caution: the public FinBERT checkpoint was already trained on PhraseBank by its authors, so its blue bar is not a fair held-out number. That is why we added the yellow bars, FiQA headlines that no model has seen. Everything drops. FinBERT still beats the baseline by more than 20 points, so the finance encoder does help. But our fine-tuned model falls to 0.60, below the released checkpoint. Fine-tuning on PhraseBank made it too quick to say neutral.")
picture(s, "figures/fig4_sentiment_domain.png", 0.7, 1.7, w=7.2, h=4.9)
text(s, 8.3, 1.85, 4.3, 0.4, "What the bars say", size=20, color=BLUE, bold=True)
bullets(s, 8.3, 2.4, 4.3, 4.2, [
    "In domain: 0.947 macro-F1 over three seeds (0.936 to 0.954), against 0.807 for TF-IDF",
    "Held out: every model drops; FinBERT stays more than 20 points ahead of TF-IDF",
    "Our fine-tuned model calls 127 of 208 positive headlines neutral",
    "The released checkpoint already saw PhraseBank, so its in-domain score is not a clean test"], size=17, gap=11)

# 10 Events
s = slide("A rule-based event tagger works for some categories only",
          "FIRAS. Neither dataset has event labels, so we wrote a rule tagger with six categories and checked it by hand. It fires on about half of the test sentences. On a reviewed sample of 53 tagged sentences, 30 were right, so precision is 0.57. The picture by category is very uneven. Financing, acquisitions and earnings results are reliable. Contracts, guidance and management change are weak, because their trigger words, like order, deal or CEO, also appear in ordinary company descriptions. We estimate recall at about 0.71.")
picture(s, "figures/fig5_event_precision.png", 0.7, 1.75, w=7.4, h=4.6)
stat(s, 8.6, 1.85, 4.0, "0.57", "precision on 53 reviewed sentences (30 correct)", h=1.75)
stat(s, 8.6, 3.85, 4.0, "0.71", "estimated recall from 40 untagged sentences", h=1.75)
text(s, 8.6, 5.8, 4.0, 0.9, "Tagger fires on 171 of 345 test sentences.", size=16, color=INK)

# 11 Error analysis
s = slide("Error analysis: models copy the pattern of their training data",
          "FIRAS, then SUDARSHAN. Why do these errors happen? ECTSum references follow a fixed wire template: company reports earnings per share, revenue versus the analyst estimate. BART learned the template and fills it in even when it does not have the facts. The phrase 'refinitiv ibes estimate' appears in 254 of its outputs and in zero transcripts, so every one of those estimates is invented. And 113 summaries give earnings per share as 59 cents, a number the model simply memorized. The example shows the fix at work: with the head cut the model writes 69 cents; with salient input it finds the real 82 cents, because that sentence was beyond the cut. For sentiment, the remaining errors are about what a number means: costs fell is good news, a loss that widened is bad news, and the model reads the verb, not the meaning.")
text(s, 0.7, 1.75, 6.0, 0.4, "Summarization", size=20, color=BLUE, bold=True)
bullets(s, 0.7, 2.3, 6.0, 2.3, [
    "\"refinitiv ibes estimate\" appears in 254 of 495 outputs and in none of the transcripts",
    "$0.59 given as earnings per share in 113 outputs: a memorized default",
    "Longer outputs add more template slots to fill"], size=16, gap=9)
table(s, 0.7, 4.75, 6.0, [1.9, 4.1], [
    ["BZH Q4 2020", "Earnings per share"],
    ["Reference", "$0.82"],
    ["BART, head cut", "$0.69 (not in the call)"],
    ["BART, salient", "$0.82"]], size=14, row_h=0.42, first_col_bold=True, highlight=3)
text(s, 7.2, 1.75, 5.4, 0.4, "Sentiment", size=20, color=BLUE, bold=True)
picture(s, "figures/fig3_confusion.png", 7.2, 2.25, w=5.4, h=2.5)
bullets(s, 7.2, 4.95, 5.4, 1.8, [
    "Polar sentences called neutral: 31 for TF-IDF, 5 for FinBERT",
    "Remaining errors: \"costs fell 6.4 percent\" read as negative, \"net loss widened\" read as positive"], size=16, gap=9)

# 12 Limitations
s = slide("Limitations and responsible use",
          "SUDARSHAN. We want to be direct about the limits. Even our best summarizer puts an unsupported number in about half of its summaries, and they read like real headlines, so this must not be used without a human check. ROUGE rewards the template, and some references contain estimates that are not in the call at all. Our data is narrow: US earnings calls and older Nordic news labelled from an investor's point of view, where layoffs can count as positive. And our manual reviews are small samples done by the team, so those figures are estimates.")
rows = [("Factual reliability", "About half of the best model's summaries still contain an unsupported number. Not fit for use without a human check."),
        ("Evaluation", "ROUGE rewards the wire template; 64 references contain estimates that are not in the transcript."),
        ("Data and bias", "US earnings calls (2019 to 2022) and older Nordic news labelled from an investor's view; other markets are not covered."),
        ("Annotation", "Event and factual reviews are small team-made samples without an agreement study."),
        ("Licensing", "ECTSum is GPL-3.0; Financial PhraseBank is non-commercial (CC BY-NC-SA 3.0).")]
y = 1.8
for head, body in rows:
    text(s, 0.7, y, 3.0, 0.8, head, size=19, color=BLUE, bold=True)
    text(s, 3.8, y, 8.8, 0.8, body, size=17, color=INK)
    y += 0.98

# 13 Conclusions and future work
s = slide("Conclusions and future work",
          "FIRAS. To conclude. Fine-tuned BART clearly beats extractive baselines, and choosing salient sentences for the input improves both quality and faithfulness without a bigger model. Fine-tuned FinBERT is very accurate on PhraseBank and far less so on new headlines. In both cases the usual metric alone would have told a nicer story than the truth. Our simple checks, number support and held-out data, changed our conclusions more than any tuning did. Next we would restrict the summarizer to numbers that appear in its input, train sentiment on mixed data to close the domain gap, and replace the rules with a trained event model.")
text(s, 0.7, 1.75, 5.9, 0.4, "What we found", size=20, color=BLUE, bold=True)
bullets(s, 0.7, 2.3, 5.9, 2.8, [
    "Fine-tuned BART: ROUGE-L 28.2 against 6.6 for the best baseline",
    "Salient-sentence input: ROUGE-L 32.3 and far fewer invented numbers, at no extra model cost",
    "FinBERT: 0.95 macro-F1 in domain, 0.60 on unseen headlines",
    "Standard metrics alone overstate how far these models can be trusted"], size=16, gap=8)
text(s, 7.0, 1.75, 5.6, 0.4, "What we would do next", size=20, color=BLUE, bold=True)
bullets(s, 7.0, 2.3, 5.6, 4.2, [
    "Limit the summarizer to numbers present in its input, or filter unsupported numbers after generation",
    "Train sentiment on PhraseBank plus headline-style data to close the domain gap",
    "Label a few hundred sentences and replace the rules with a FinBERT event classifier"], size=16, gap=8)

stat(s, 0.7, 5.0, 3.75, "6.6 to 32.3", "ROUGE-L, best baseline to final summarizer", h=1.8)
stat(s, 4.78, 5.0, 3.75, "76% to 53%", "summaries with an unsupported number", h=1.8)
stat(s, 8.85, 5.0, 3.75, "0.95 to 0.60", "sentiment macro-F1, in domain to held out", h=1.8)

# 14 Team contributions
s = slide("Team contributions",
          "RAIMA. Finally, who did what. I handled the data, preprocessing, the extractive baselines, the sentence selector and our submissions. Sudarshan built and ran the BART models, the ablations and the number-support check. Firas ran FinBERT, the held-out FiQA check and the event tagger with its review. All three of us read the results together and wrote the report. Thank you. That is our project.")
table(s, 0.7, 1.75, 11.9, [2.2, 5.4, 4.3], [
    ["Member", "Data, models and experiments", "Analysis, report and presentation"],
    ["Raima Arif", "Datasets and statistics, saved split, preprocessing, Lead-4 and TF-IDF baselines, salient-sentence selector, experiment logging", "Data and baseline sections, README and data access files, coordination and submissions"],
    ["Sudarshan Sridhar", "BART fine-tuning, head-cut and salient runs, epoch and decoding ablations, BERTScore, number-support check", "Summarization results, error analysis, limitations, reproducibility code"],
    ["Firas Abueida", "FinBERT runs with three seeds, FiQA held-out check, event taxonomy, rule tagger and NER, manual review", "Related work, sentiment and event sections, checkpoint memo drafts"]], size=15, row_h=1.05, first_col_bold=True)
text(s, 0.7, 6.2, 11.9, 0.5, "Thank you. Questions are welcome.", size=20, color=BLUE, bold=True, font=HEAD)

prs.save(sys.argv[1]); print("saved", sys.argv[1], "slides", state["n"])
