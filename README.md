# Constructing Chinese International Students

This repository contains the reproducible materials for a MY499 dissertation on UK media coverage of Chinese international students after recent immigration policy changes.

## Research Question

Does lexical sentiment in UK media coverage of Chinese international students differ across these periods, and within which narrative frames are changes in overall sentiment concentrated?

## Data Scope

The final analysis corpus contains 3,909 English-language UK media articles collected from Nexis Uni. Copyrighted full news texts are not included in this public repository. The public article-level dataset retains only article identifiers, publication dates, policy periods, publication type, LLM-derived frame labels, VADER compound scores, LDA topic assignments, and other non-text derived variables needed to reproduce the reported analysis.

## Policy Periods

- Baseline Period: before 4 April 2024
- First Reform Period: 4 April 2024 to 21 July 2025
- Second Reform Period: from 22 July 2025

## Narrative Frames

LLMs were used only for multi-label narrative frame classification. Article-level lexical sentiment was measured using VADER compound scores.

The six narrative frames are:

1. Economic Contribution and University Dependence
2. Migration and Visa Policy
3. Research Risk and Foreign Influence
4. Geopolitics and UK-China Relations
5. Crime and Social Risk
6. Student Welfare and Everyday Experience

## Workflow

Run the notebooks in this order:

1. `notebooks/01_data_cleaning.ipynb` documents data import, RTF extraction, English and UK filtering, date repair, duplicate handling, period assignment, and text preparation. Raw Nexis Uni files are not included.
2. `notebooks/02_results_analysis.ipynb` reproduces the final analysis using the public processed data: LDA summaries, LLM frame descriptive statistics, human validation summaries, VADER compound score analysis, monthly trends, policy-period comparisons, OLS models with HC3 robust standard errors, and within-frame lexical sentiment figures.

## Methods

LDA is used as an exploratory tool for identifying latent issue structures. The dissertation's main frame measurement relies on a six-label LLM-assisted classification scheme validated against a stratified human-coded sample. Lexical sentiment is measured using VADER compound scores. OLS models use the Baseline Period as the reference category and report HC3 robust standard errors.

## Data and Copyright Limitations

The original Nexis Uni article texts cannot be redistributed. To fully rerun extraction and text preprocessing, users must obtain the raw Nexis Uni exports independently and place them in the expected raw-data folders described in `notebooks/01_data_cleaning.ipynb`. The public data in `data/processed/` are sufficient to reproduce the dissertation's aggregate tables and figures but not to inspect full article text or rerun LLM classification from scratch. To rerun the LLM frame classifier, prepare a private CSV at `data/private/raw_articles_for_llm.csv` with article IDs and article text; this private folder is excluded by `.gitignore`.

## Limitation of VADER

VADER measures whole-article lexical sentiment. It does not identify the specific object of sentiment, so the results should be interpreted as lexical sentiment in articles that discuss Chinese international students rather than direct evaluative tone toward Chinese students in every sentence.

## Repository Structure

- `notebooks/`: two notebooks for data preparation and final results.
- `data/processed/`: public article-level metadata and derived variables.
- `data/validation/`: human validation sample metadata and reliability/performance tables.
- `prompts/`: final LLM frame classification prompt.
- `results/figures/`: final and supplementary figures.
- `results/tables/`: final and supplementary tables.

## Software

Install dependencies with:

```bash
pip install -r requirements.txt
```

