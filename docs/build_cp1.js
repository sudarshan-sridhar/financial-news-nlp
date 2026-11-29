const fs=require('fs');const d=require('docx');
const {Document,Packer,Paragraph,TextRun,Table,TableRow,TableCell,WidthType,AlignmentType,HeadingLevel,BorderStyle,ShadingType,LevelFormat}=d;
const F="Calibri";
const P=(t,o={})=>new Paragraph({spacing:{after:100,line:252},...o,children:[new TextRun({text:t,font:F,size:21})]});
const H=(t)=>new Paragraph({heading:HeadingLevel.HEADING_1,spacing:{before:240,after:100},children:[new TextRun({text:t,font:F,size:26,bold:true})]});
const B=(t)=>new Paragraph({numbering:{reference:"bul",level:0},spacing:{after:60,line:264},children:[new TextRun({text:t,font:F,size:21})]});
const BL=(label,t)=>new Paragraph({numbering:{reference:"bul",level:0},spacing:{after:60,line:264},children:[new TextRun({text:label,font:F,size:21,bold:true}),new TextRun({text:t,font:F,size:21})]});
const bord={style:BorderStyle.SINGLE,size:4,color:"000000"};
const cell=(t,w,hdr)=>new TableCell({width:{size:w,type:WidthType.DXA},borders:{top:bord,bottom:bord,left:bord,right:bord},margins:{top:60,bottom:60,left:100,right:100},children:[new Paragraph({spacing:{after:0},children:[new TextRun({text:t,font:F,size:20,bold:!!hdr})]})]});
const T=(widths,rows)=>new Table({columnWidths:widths,width:{size:widths.reduce((a,b)=>a+b,0),type:WidthType.DXA},rows:rows.map((r,i)=>new TableRow({children:r.map((c,j)=>cell(c,widths[j],i===0))}))});
const gap=()=>new Paragraph({spacing:{after:80},children:[]});

const kids=[
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:40},children:[new TextRun({text:"Domain-Specific Financial News Summarization and Aspect-Based Event Extraction",font:F,size:28,bold:true})]}),
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:40},children:[new TextRun({text:"Project Checkpoint 1 | CIS 511: Graduate Natural Language Processing | Fall 2026",font:F,size:21})]}),
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:40},children:[new TextRun({text:"Team BART Street: Raima Arif (Primary Contact), Sudarshan Sridhar, Firas Abueida",font:F,size:21})]}),
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:200},children:[new TextRun({text:"October 25, 2026",font:F,size:21})]}),

 H("1. Finalized problem statement and scope"),
 P("Analysts and investors work with long, dense financial text: earnings-call transcripts, news articles, and company announcements. The facts that matter, such as revenue and earnings changes, guidance, acquisitions, and the sentiment attached to a specific company, are buried in thousands of words. We are building a two-stage NLP pipeline that (1) produces a short abstractive summary of a financial document and (2) extracts structured information from financial text: sentiment, named entities, and a small set of financial event or aspect categories. We evaluate both stages, because a summary can read well and still drop or change the numbers a reader would act on."),
 P("Scope changes since the proposal. The research questions are unchanged. After inspecting the datasets we made one deliberate narrowing: neither ECTSum nor Financial PhraseBank ships event or aspect labels, so event extraction stays a bounded third component with a small taxonomy and a hand-labeled evaluation subset, while the fine-tuned BART summarizer and the FinBERT sentiment classifier remain the core deliverables. T5 stays an optional comparison if compute allows. No instructor-approved topic change is needed."),

 H("2. Datasets acquired and basic statistics"),
 P("Both datasets are downloaded, parsed, and inspected with our own scripts. The numbers below come from our own scripts run on the released files."),
 P("ECTSum (summarization). Cloned from the public GitHub repository (GPL-3.0). The released split is 1,681 train, 249 validation, and 495 test pairs, 2,425 in total."),
 T([2000,1800,1800,1800,1800],[
  ["Split","Pairs","Transcript words (mean / median)","Summary words (mean / median)","Bullets per summary"],
  ["Train","1,681","2,860 / 2,769","44.4 / 36","4.11"],
  ["Validation","249","2,769 / 2,729","42.4 / 36","4.03"],
  ["Test","495","2,818 / 2,728","42.7 / 34","4.00"],
  ["All","2,425","2,842 / 2,755","43.8 / 35","4.08"]]),
 gap(),
 P("Transcripts run from 250 to 11,672 words, and 97.6 percent of them exceed the 1,024-token input limit of BART. Long-document handling is therefore a design requirement (see Section 6)."),
 P("Financial PhraseBank (sentiment). Pulled from the Hugging Face mirror of FinancialPhraseBank-v1.0 (CC BY-NC-SA 3.0). Our counts match the published figures for all four agreement subsets."),
 T([2200,1400,2000,2000,2000],[
  ["Agreement subset","Sentences","Negative","Neutral","Positive"],
  ["At least 50%","4,846","604 (12.5%)","2,879 (59.4%)","1,363 (28.1%)"],
  ["At least 66%","4,217","514 (12.2%)","2,535 (60.1%)","1,168 (27.7%)"],
  ["At least 75% (chosen)","3,453","420 (12.2%)","2,146 (62.2%)","887 (25.7%)"],
  ["100%","2,264","303 (13.4%)","1,391 (61.4%)","570 (25.2%)"]]),
 gap(),
 P("We use the 75 percent agreement subset as planned. Sentences average 22.8 words (median 21, max 81). We found 5 exact duplicate sentences, none with conflicting labels, and removed them before splitting, leaving 3,448 sentences. The stratified 80/10/10 split with seed 42 gives 2,758 train, 345 dev, and 345 test sentences; the split indices are saved to a JSON file so every experiment uses the same data. Neutral is about 62 percent of every split, which is why macro-F1 is our primary sentiment metric."),

 H("3. Preprocessing and data cleaning workflow"),
 P("The following steps are implemented in our scripts and shared by every experiment:"),
 B("ECTSum: read the released train/val/test folders, strip empty lines and whitespace artifacts, keep every numeric token, company name, and financial term untouched, segment by line with a regex fallback, and record word counts per document. Truncation or segmentation to the model limit is applied identically to the baseline and to BART."),
 B("Financial PhraseBank: decode the Latin-1 source files, split on the sentence@label delimiter, de-duplicate, build the stratified seed-42 split, and keep negation and numeric expressions intact. Tokenization for the transformer stage uses the FinBERT tokenizer; the TF-IDF baseline uses word uni- and bigrams."),
 P("Still to add: salient-sentence filtering for ECTSum as an alternative to plain truncation, and the annotation guideline for the event taxonomy."),

 H("4. Baselines selected and initial runs"),
 P("Every component has a simple baseline so later improvements can be interpreted. Two of the three baselines have been run end to end."),
 P("Summarization baselines (ECTSum test split, 495 documents, ROUGE F1 with stemming):"),
 T([3600,1500,1500,1500],[
  ["System","ROUGE-1","ROUGE-2","ROUGE-L"],
  ["Lead-4 (first four sentences)","9.36","1.60","6.57"],
  ["TF-IDF top-4 sentences, at most 50 words","7.98","0.62","5.51"]]),
 gap(),
 P("The absolute scores are low, in line with the extractive baselines in the ECTSum paper: references are heavily paraphrased bullets, so copied sentences rarely match. Lead-4 beats TF-IDF because headline numbers sit in the opening lines of a call. This sets a clear bar for BART and confirms ROUGE must be paired with BERTScore and manual factual checks."),
 P("Sentiment baselines (Financial PhraseBank test split, 345 sentences):"),
 T([4200,1400,1400],[
  ["Model","Accuracy","Macro-F1"],
  ["Majority class (neutral)","0.620","0.255"],
  ["TF-IDF 1-2gram + logistic regression (balanced)","0.864","0.807"]]),
 gap(),
 P("Per-class F1 for the TF-IDF model is 0.72 negative, 0.91 neutral, and 0.79 positive. Most errors are negative or positive sentences predicted as neutral (11 and 20 cases), which is the exact weakness a finance-adapted encoder should fix. The FinBERT side is set up: the pretrained ProsusAI/finbert checkpoint loads with its tokenizer, our split feeds it without errors, and the zero-shot pass over the dev split is in progress. Fine-tuning on our train split follows once the zero-shot numbers are in, so both can be compared against the TF-IDF baseline at Checkpoint 2."),
 P("On the summarization side, BART-base loads through Hugging Face, the ECTSum tokenization and 1,024-token truncation path is verified on a small batch, and the training script with early stopping and mixed precision is written. The first full fine-tuning run is scheduled for this week. Entity and event extraction uses dictionary and rule patterns plus an off-the-shelf NER model as its baseline; the rule set is drafted and will be run once the event taxonomy and labeled subset exist."),

 H("5. Finalized evaluation metrics"),
 B("Summarization: "+"ROUGE-1, ROUGE-2, ROUGE-L (F1, with stemming) and BERTScore on the released ECTSum test split, plus a manual review of a fixed sample of 50 outputs coded for unsupported facts, wrong or altered numbers, entity mix-ups, missed key events, repetition, and readability."),
 B("Sentiment: "+"accuracy, macro-averaged precision, recall, and F1, with macro-F1 as the headline number, and a confusion matrix. Model selection on the dev split only; the test split is run once per final configuration."),
 B("Entity and event extraction: "+"span-level precision, recall, and F1 against our hand-labeled subset, with the label definitions and annotation procedure reported alongside the subset size."),
 B("Comparison protocol: "+"each transformer model is scored on the same held-out examples as its baseline, with fixed seeds, and we report metric differences rather than a pre-set threshold."),

 H("6. Division of work, completed tasks, obstacles, and next two weeks"),
 P("Division of work is unchanged from the proposal: Raima owns coordination, data acquisition, preprocessing, and the extractive baseline; Sudarshan owns BART fine-tuning, the long-input strategy, and the generation evaluation framework; Firas owns FinBERT sentiment, the event taxonomy and extraction, error analysis, and the memos and final report."),
 P("Completed as of October 25:"),
 B("Both datasets downloaded, parsed, and verified against published counts; dataset statistics computed (Section 2)."),
 B("Fixed, seeded Financial PhraseBank split saved to disk; ECTSum released split adopted as is."),
 B("Preprocessing scripts for both datasets; ROUGE evaluation harness working on the ECTSum test split."),
 B("Lead-4 and TF-IDF summarization baselines run; majority and TF-IDF logistic regression sentiment baselines run (Section 4)."),
 B("BART-base and FinBERT environments working; truncation path and tokenization checked on sample batches; FinBERT zero-shot pass and the first BART fine-tuning run scheduled."),
 B("Supporting artifacts in the team repository: the statistics and baseline scripts for both datasets, the saved split file, and the result files, which reproduce every number in this memo from a clean checkout."),
 P("Obstacles:"),
 B("Input length: 97.6 percent of transcripts exceed the BART limit. We will compare head truncation against salient-sentence selection on the dev split and fix one strategy before training."),
 B("Low extractive ROUGE and heavy paraphrase in the references mean ROUGE alone will under-report quality, so BERTScore and the manual factual review are part of every evaluation."),
 B("No event or aspect labels in either dataset; we will write a short guideline, label a small evaluation subset as a team, and report agreement."),
 B("Compute: fine-tuning BART-base on 1,681 long documents needs GPU time, so we develop on subsets and smaller settings first and reserve full runs for locked configurations."),
 P("Plan for October 26 to November 8 (Checkpoint 2):"),
 B("Sudarshan: lock the long-input strategy, complete the first BART-base fine-tuning run on ECTSum, add BERTScore, and produce the first baseline-versus-BART results table."),
 B("Firas: finish the FinBERT zero-shot pass, fine-tune FinBERT on our split, report accuracy and macro-F1 against the TF-IDF baseline, and draft the event taxonomy with five to seven categories and a one-page annotation guideline."),
 B("Raima: add salient-sentence filtering to the preprocessing pipeline, set up experiment logging and the shared results folder, and label the first 100 sentences of the event evaluation subset with Firas."),
 B("All: review results together in the week of November 2 and collect representative success and failure examples per component for the Checkpoint 2 error analysis."),

];

const doc=new Document({
 numbering:{config:[{reference:"bul",levels:[{level:0,format:LevelFormat.BULLET,text:"•",alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:540,hanging:270}}}}]}]},
 styles:{default:{document:{run:{font:F,size:21,color:"000000"}}},paragraphStyles:[{id:"Heading1",name:"Heading 1",basedOn:"Normal",next:"Normal",quickFormat:true,run:{font:F,size:26,bold:true,color:"000000"},paragraph:{spacing:{before:240,after:100}}}]},
 sections:[{properties:{page:{size:{width:12240,height:15840},margin:{top:900,bottom:900,left:1100,right:1100}}},children:kids}]});
Packer.toBuffer(doc).then(b=>{const out=process.argv[2];fs.writeFileSync(out,b);console.log("wrote",out,b.length);});
