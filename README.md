# Bangla Text Corpus and NLP Baselines (CSE499A Capstone, Part 1)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

First half of my CSE499A senior capstone at North South University. The goal was to build a Bangla text corpus from scratch and use it to train language models for a few downstream tasks. This part covers the data pipeline (web scraping, OCR of scanned Bangla books, document conversion, cleaning and merging) and first baselines for three tasks: sentiment classification, text-domain classification and question answering.

## Pipeline

1. **Collection** (`499A/DataCollection/`). Scrape web pages to Markdown (`scrape.py`, `crawl.py`), OCR scanned Bangla PDFs with Tesseract (`pdf2md.py`), convert Word documents (`docs2md.py`), then turn the Markdown into structured JSON/CSV records (`convert.py`) and merge them (`json_merge.py`, `csv_merge.py`). `dataCount.py` reports corpus size.
2. **Analysis and cleaning** (`499A/DataAnalysis/`). Inspect, clean and reformat the merged records.
3. **Labelling and QA generation** (`499A/DataProcess1/`, `499A/DataProcess2/`).
   - Sentiment labels are silver labels: each passage is scored with `nlptown/bert-base-multilingual-uncased-sentiment` and the 1-5 star rating is mapped to negative / neutral / positive.
   - Domain labels (`history`, `news`, `philosophy`, `story`, `text_book`) mark the type of source text each passage came from.
   - QA pairs were generated with mT5 and prompt templates and saved in Alpaca format.
4. **Modelling** (`499A/FinalProject/`).
   - `project1.ipynb`: 3-class sentiment with `xlm-roberta-base`, first plain and then with class-weighted loss.
   - `project2.ipynb`: 5-class domain classification with `xlm-roberta-base`.
   - `project3.ipynb`: QA experiments with `csebuetnlp/banglat5` (LoRA), `meta-llama/Meta-Llama-3-8B` and `csebuetnlp/banglabert`.

## Results

From the saved notebook outputs and the screenshots in `499A/Result/`:

| Task | Model | Test size | Accuracy | Macro F1 |
|---|---|---|---|---|
| Sentiment (3 classes, class-weighted) | XLM-RoBERTa base | 9,570 | 0.736 | 0.70 |
| Domain classification (5 classes, `final.csv`) | XLM-RoBERTa base | 9,021 | 0.947 | 0.85 |
| Answer polarity (3 classes, heuristic labels) | BanglaBERT | 329 | 0.739 | 0.70 |

Some context for these numbers:

- The sentiment labels come from a multilingual review-rating model, not human annotators, so the sentiment score measures agreement with that model.
- The domain data is dominated by `news`. Without rebalancing (`fdata.csv`, first run) the model scored 0.89 accuracy but only 0.33 macro F1 because it ignored the small classes.
- The BanglaBERT "QA" run classifies whether an answer is positive, negative or neutral using keyword rules. It is not answer generation. The BanglaT5 and Llama runs in `project3.ipynb` did not finish successfully.
- Part of the corpus comes from OCR, and some records still contain OCR noise.

## Repository structure

```
499A/
├── DataCollection/   # scraping, OCR, docx/pdf to Markdown, JSON/CSV conversion and merging
├── DataAnalysis/     # data inspection, cleaning, formatting
├── DataProcess1/     # first QA generation attempts (mT5, templates)
├── DataProcess2/     # silver sentiment labels, domain labels, QA processing
├── FinalProject/     # XLM-RoBERTa, BanglaBERT, BanglaT5 and Llama experiments
└── Result/           # confusion matrices and training-log screenshots
```

The corpus files themselves (`fdata.csv`, `final.csv`, `qa_alpaca_cleaned.json` and the intermediate CSV/JSON files) are not committed.

## Getting started

```bash
git clone https://github.com/pramanik-souvik/bangla-corpus-nlp-capstone.git
cd bangla-corpus-nlp-capstone
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`pdf2md.py` also needs the Tesseract OCR engine with Bengali language data (`ben`), and the hard-coded Windows path to `tesseract.exe` at the top of the script has to be changed for your machine. The modelling notebooks expect the corpus files in the working directory and a CUDA GPU.

## Status

Part 1 of a two-part capstone. The scripts and notebooks are kept as they were during the project, including failed runs.

## Author

Souvik Pramanik, North South University ([GitHub](https://github.com/pramanik-souvik))

## License

Released under the [MIT License](LICENSE).
