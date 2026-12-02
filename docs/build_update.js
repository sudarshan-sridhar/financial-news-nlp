// One-page speaking outline for the four-minute in-class progress update. node docs/build_update.js OUT.docx
const fs=require('fs');const d=require('docx');
const {Document,Packer,Paragraph,TextRun,AlignmentType,LevelFormat}=d;
const F="Calibri";
const H=(t)=>new Paragraph({spacing:{before:160,after:60},children:[new TextRun({text:t,font:F,size:24,bold:true})]});
const P=(t)=>new Paragraph({spacing:{after:80,line:264},children:[new TextRun({text:t,font:F,size:22})]});
const B=(t)=>new Paragraph({numbering:{reference:"bul",level:0},spacing:{after:50,line:264},children:[new TextRun({text:t,font:F,size:22})]});
const kids=[
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:40},children:[new TextRun({text:"Final project progress update (4 minutes)",font:F,size:28,bold:true})]}),
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:160},children:[new TextRun({text:"Team BART Street: Raima Arif, Sudarshan Sridhar, Firas Abueida",font:F,size:22})]}),
 H("1. Overall status (Raima, about 50 seconds)"),
 P("Our project summarizes earnings-call transcripts and extracts sentiment and events from financial news. All experiments are finished. The final report, code, results, and slides are done. The only thing left is recording the presentation."),
 H("2. Individual contributions (each member, about 20 seconds)"),
 B("Raima: datasets and statistics, the saved PhraseBank split, preprocessing, the Lead-4 and TF-IDF baselines, and the salient-sentence selector that the final summarizer uses."),
 B("Sudarshan: BART-base fine-tuning, the head-cut and salient-input runs, the epoch and decoding ablations, and the check that every number in a summary appears in the transcript."),
 B("Firas: FinBERT fine-tuning with three seeds, the held-out FiQA check, the event tagger, and its manual review."),
 H("3. Technical progress and results (Sudarshan, then Firas, about 80 seconds)"),
 B("Summarization on 495 ECTSum test calls: ROUGE-L 6.6 for the best extractive baseline, 28.2 for fine-tuned BART, 32.3 when we feed BART salient sentences."),
 B("The key finding: 76 percent of the first model's summaries contain a number that is not in the call. Salient input cuts that to 53 percent."),
 B("Sentiment: fine-tuned FinBERT reaches 0.95 macro-F1 on PhraseBank against 0.81 for TF-IDF, but falls to 0.60 on FiQA headlines it has never seen."),
 B("Events: a six-category rule tagger, 0.57 precision on a hand-checked sample; good on earnings, acquisitions, and financing, weak on contracts and management change."),
 H("4. Remaining tasks and challenges (Firas, about 30 seconds)"),
 B("Record the presentation with all three of us speaking, and check the video plays."),
 B("Open limitation we report honestly: about half of the best model's summaries still contain an unsupported number, so it is not ready for unsupervised use."),
 H("5. Readiness (Raima, about 20 seconds)"),
 P("The report follows the Section 5.6 structure with contributions in Section 9. Code, README, dependencies, data access, configuration, and results files are ready in the required naming format. We will submit the single ZIP by December 7."),
 H("Questions we should each be ready for"),
 B("Raima: why the 75 percent agreement subset, and how the salient-sentence selector scores sentences (TF-IDF similarity to the training summaries, top 760 words in original order)."),
 B("Sudarshan: why ROUGE went up while facts got worse (the model learned the wire template and fills in an analyst estimate that is never in the call)."),
 B("Firas: why our fine-tuned FinBERT is worse than the released one on FiQA (PhraseBank is 62 percent neutral, so the model over-predicts neutral on headlines).")];
const doc=new Document({numbering:{config:[{reference:"bul",levels:[{level:0,format:LevelFormat.BULLET,text:"•",alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:500,hanging:260}}}}]}]},
 styles:{default:{document:{run:{font:F,size:22,color:"000000"}}}},
 sections:[{properties:{page:{size:{width:12240,height:15840},margin:{top:900,bottom:900,left:1100,right:1100}}},children:kids}]});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync(process.argv[2],b);console.log("wrote",process.argv[2]);});
