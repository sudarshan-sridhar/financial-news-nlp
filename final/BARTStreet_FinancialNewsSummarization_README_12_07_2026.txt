Team BART Street: Raima Arif, Sudarshan Sridhar, Firas Abueida
CIS 511 Final Project: Domain-Specific Financial News Summarization and Aspect-Based Event Extraction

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
