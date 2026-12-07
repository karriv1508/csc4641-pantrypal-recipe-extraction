# PantryPal: Recipe Ingredient Information Extraction

CSC 4641 Natural Language Processing, Final Project, Fall 2026, Milwaukee School of Engineering

## Team

| Member | Responsibility |
|---|---|
| Venkata Reddy Karri | Data collection and cleaning, recipe scraper, cross-site test set, documentation |
| Kazuya Rexer | RoBERTa tagger, rule and CRF baselines, 12-type evaluation |

## Overview

A recipe gives each ingredient as one line of free text, for example
`2 (15 oz) cans chickpeas, drained and rinsed`. A pantry app cannot use that line until it knows the
item (chickpeas), the amount (2), the unit (can), the package size (15 ounces), and the preparation
(drained, rinsed). Recipe sites write these lines in many different ways, so a fixed parser breaks easily.

This project builds the ingredient-normalization part of **PantryPal**, a pantry-inventory and cooking
app for students and people who cook alone. The system tags each word of an ingredient line with one of
12 entity types (named entity recognition with BIO tags). Decoding rules then turn the tags into a
structured record that the app can match against the pantry, subtract, and scale.

The main model is **RoBERTa-base fine-tuned as a token classifier** on TASTEset-2.0 (1,000 recipes with
gold labels). It is compared with two baselines: hand-written **rules** that use word lists mined from the
New York Times ingredient data, and a **CRF** (conditional random field). All three are tested on TASTEset
and on 151 hand-labeled lines that we scraped from a different recipe site.

| Part | Content | Status |
|---|---|---|
| 1. Data | TASTEset-2.0, NYT, 25,000-recipe RecipeNLG subset, 120 scraped Pinch of Yum recipes | Complete |
| 2. Models | Rule baseline, CRF baseline, fine-tuned RoBERTa-base, decoding to JSON | Complete |
| 3. Evaluation | 12-type entity F1, field accuracy, unseen-line subset, cross-site test set, paired bootstrap, non-ingredient input | Complete |
| 4. Final improvements | Peer-review fixes (done, see Changes After the Peer Review), second check of the cross-site labels, silver-label training on RecipeNLG, DistilBERT comparison | In progress |
| 5. Demo | Command-line program: lines, files, recipe web pages, and a side-by-side model comparison | Complete |

## Quick Start

Five steps from a fresh clone to a structured record. No data download and no account are needed.

```bash
git clone https://github.com/karriv1508/csc4641-pantrypal-recipe-extraction.git
cd csc4641-pantrypal-recipe-extraction
python3 -m venv .venv && source .venv/bin/activate   # Windows: python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt                      # about 3 GB, mostly PyTorch
python predict.py "2 (15 oz) cans chickpeas, drained and rinsed"
```

```
(RoBERTa model not downloaded, so the CRF is used; see README, Saved RoBERTa model)

2 (15 oz) cans chickpeas, drained and rinsed
  ingredient    chickpeas
  quantity      2
  unit          can
  package       15 ounce
  preparation   drained, rinsed
  confidence    0.99
```

* The RoBERTa model is not in Git (476 MB), so a fresh clone uses the CRF, which is. To use RoBERTa, copy
  its folder from OneDrive (Installation, Saved RoBERTa model); the same command then uses it.
* `python -m pytest` runs the tests (under 30 seconds).
* `python predict.py --format json "..."` gives one JSON record per line for software. Every field is
  described in Output fields, under How to Run.
* The datasets are needed only to retrain the models or to rerun the TASTEset evaluation (Installation).

## How the System Works

```mermaid
flowchart LR
  A["Ingredient line<br/>(typed, file, or<br/>recipe web page)"] --> B["Clean and tokenize<br/>(½ → 1/2, quotes,<br/>HTML, bullets)"]
  B --> C["Tagger<br/>RoBERTa (default)<br/>or CRF / rules"]
  C --> D["Viterbi pass<br/>(keeps BIO tags<br/>well-formed)"]
  D --> E["Decoding rules<br/>(item, amount, unit,<br/>package, prep)"]
  E --> F["JSON record<br/>+ is_ingredient<br/>+ confidence<br/>+ needs_review flag"]
```

Figure 1: The path of one ingredient line through the system.

The same line at each step (real output of `predict.py`):

```
"1 1/2 lbs. boneless chicken breasts, cut into strips"
   │  clean_line() + tokenizer          the same code that prepared the training data
   ▼
 1 | 1/2 | lbs | . | boneless | chicken | breasts | , | cut | into | strips
   │  RoBERTa tagger + Viterbi
   ▼
 B-QUANTITY I-QUANTITY B-UNIT O B-PHYSICAL_QUALITY B-FOOD B-PART O B-PROCESS I-PROCESS I-PROCESS
   │  decoding rules
   ▼
 {"ingredient": "chicken breasts", "quantity": {"value": 1.5, ...}, "unit": "pound",
  "preparation": ["cut into strips"], "qualities": ["boneless"], "scalable": true, "confidence": 0.924}
```

### How the parts connect

```mermaid
flowchart LR
  RAW["Raw data<br/>TASTEset, NYT,<br/>RecipeNLG, scraped"] -- "clean_data.py" --> PROC["data_processed/<br/>(BIO-tagged JSONL,<br/>recipe-level splits)"]
  PROC -- "build_lexicon.py" --> LEX["models/rules/<br/>NYT word lists"]
  PROC -- "train_crf.py" --> CRF["models/crf/"]
  LEX --> CRF
  PROC -- "train_roberta.sh" --> ROB["models/roberta-tasteset/<br/>(OneDrive, 476 MB)"]
  LEX --> TAG["pantrypal/taggers.py"]
  CRF --> TAG
  ROB --> TAG
  TAG --> DEC["pantrypal/decode.py"]
  DEC --> CLI["predict.py<br/>(demo)"]
  TAG --> EVAL["evaluate_12types.py"]
  GOLD["data/eval/<br/>151 scraped gold lines"] --> EVAL
  EVAL --> RES["results/12types/"] -- "make_graphs.py" --> IMG["docs/images/"]
  NEG["data/eval/<br/>209 non-ingredient lines"] --> REJ["evaluate_rejection.py"]
  DEC --> REJ
  REJ --> RES
```

Figure 2: The data flow between the parts of the project.

### Main design decisions

* **12 entity types, 25 BIO labels.** FOOD, QUANTITY, UNIT, PROCESS, PHYSICAL_QUALITY, COLOR, TASTE,
  PURPOSE, PART, TRADE_NAME, DIET, EXAMPLE. TASTEset-2.0's three rarest types (EXCLUSIVE, EXCLUDED,
  POSSIBLE_SUBSTITUTE: 1, 7, and 13 training examples) are merged into FOOD. The decoding rules handle cue
  words such as "or" instead.
* **RoBERTa-base through spaCy.** The roadmap planned DistilBERT through Hugging Face. We changed to
  RoBERTa-base, the model family that scored best in Goel et al. (2024). spaCy's `en_core_web_trf` 3.8.0
  package supplies the pretrained weights and installs from GitHub, so the system runs offline with no
  account. Training has two stages: first the new output layer only, then all 12 layers
  (`configs/roberta_stage1.cfg`, `configs/roberta_stage2.cfg`).
* **Viterbi decoding.** The per-word softmax can split one entity in two (`B-FOOD B-FOOD`). A Viterbi pass
  with tag-bigram scores from the training split prevents that. Its weight was chosen on the validation split.
* **Decoding rules.** The first FOOD outside parentheses is the ingredient, together with an adjacent COLOR,
  TASTE, or DIET word and a following PART ("brown sugar", "chicken breasts"). Other foods become
  alternatives ("or") or extra items ("and"). "2 14-ounce cans" becomes 2 cans with a 14-ounce package
  size. Units are normalized ("lbs." → pound). "To taste" lines are marked as not scalable.
* **Nothing is silently dropped.** Words the tagger leaves unlabeled are kept in `notes` ("depending on
  saltiness"; a parenthetical is kept whole). A line is flagged `needs_review`, with the causes in
  `review_reasons`, when no food is found, confidence is under 0.6, more than half of its content words
  are unlabeled (`coverage` under 0.5, a threshold chosen on the validation split), or a note makes the
  amount or ingredient conditional (`conditions`: "depending on", "if", "plus more", "substitute", …).
  "Optional" is kept as a note and sets `optional`, without a review flag.
* **Not every line is an ingredient.** A line with no food and no amount ("Preheat the oven to 350
  degrees.") or a section heading (ends with a colon and has no number and no food: "For the Streusel:",
  but not "Salt and pepper:") gets `is_ingredient: false` and a `reject_reason`, and every extracted
  field is left empty. Before, such a line could come out as a stray "prep" entry. A line with no food and
  no amount stays flagged for review, because it may be a real line the tagger missed ("kosher salt");
  a heading is not flagged. "2 cups" alone is kept and flagged, since it has an amount.
* **One tokenizer.** Training data and new input go through the same `clean_line()` and tokenizer
  (`scripts/clean_data.py`), so the model never sees text prepared in a different way at prediction time.

## Results

Entity-level exact-match F1 over the 12 types, and *field accuracy*: the share of lines whose decoded
quantity, unit, and ingredient are all correct. Full tables: `results/12types/metrics.md`.

![Entity F1 of the three models on the three test sets](docs/images/f1_by_test_set.png)

| Model | TASTEset test F1 (824 lines) | Unseen lines F1 (600) | Pinch of Yum F1 (151) | Pinch of Yum field acc. |
|---|---|---|---|---|
| Rules (NYT word lists) | 0.818 | 0.796 | 0.853 | 0.775 |
| CRF | 0.931 | 0.914 | 0.850 | 0.848 |
| **RoBERTa-base** | **0.937** | **0.922** | **0.882** | **0.881** |

* **Unseen lines** are the test lines whose text never appears in training (224 of the 824 do, such as
  "1 teaspoon salt").
* **Pinch of Yum** is 151 lines from 12 recipes drawn at random (seed 4641) from our 120 scraped recipes: a
  different site, newer, with chatty notes. No scraped recipe was used for training or tuning.
* On new writing, RoBERTa beats the CRF: the 95% paired-bootstrap interval for F1(RoBERTa) − F1(CRF) is
  [+0.009, +0.061] on Pinch of Yum but [−0.002, +0.014] on the TASTEset test split.
* All model choices (CRF regularization, RoBERTa checkpoint, Viterbi weight) used the validation split
  only. The test sets were scored once.
* **The review flag points to most wrong records.** On Pinch of Yum, RoBERTa flags 28 of the 151 lines
  (19%) for review, one of them also marked as not an ingredient. They hold 11 of the 18 lines with a wrong
  quantity, unit, or ingredient, while only 7 of the 123 unflagged lines (5.7%) are wrong. On the TASTEset
  test split it flags 111 of 824 lines (13.5%) and catches 28 of 54. The flags for unlabeled and
  conditional text catch no extra errors on Pinch of Yum: they mark lines where the record leaves
  information out, such as "depending on saltiness", so PantryPal can show it to the user. All models
  and reasons: `results/12types/review.md`, computed from the saved predictions by
  `scripts/evaluate_review.py`.

![F1 by entity type](docs/images/per_type_f1.png)

Frequent types (food, quantity, unit) are above 0.92 F1. Brands (trade name), diet words, and examples
have few training spans and score much lower.

![CRF learning curve](docs/images/learning_curve.png)

The CRF's validation F1 still rises at full training size, which is the reason for the silver-label
experiment on RecipeNLG.

More graphs: `docs/images/field_accuracy.png` and `docs/images/phenomena_field_accuracy.png`.

### Non-ingredient input

A user can paste any text, so we also measure how often text that is not an ingredient is wrongly kept as
one. The non-ingredient set (`data/eval/non_ingredient_lines.tsv`) is every other piece of text on the
Pinch of Yum page saved in `samples/` (Apple Streusel Meal Prep Muffins, not one of the 12 test recipes):
29 headings, 17 instruction sentences, 11 recipe-card details ("Prep Time: 15 minutes"), and 152 lines of
blog text, reader comments, and menus. `scripts/build_non_ingredient_set.py` splits the page into
sentences and removes its 13 ingredient lines; no line was picked by hand. Full lists:
`results/12types/rejection.md`.

| Model | Non-ingredient lines kept (209) | Kept and not flagged for review | Ingredient lines rejected, TASTEset test (824) | Ingredient lines rejected, Pinch of Yum (151) |
|---|---|---|---|---|
| Rules (NYT word lists) | 205 (98%) | 177 (85%) | 0 | 0 |
| CRF | 112 (54%) | 13 (6%) | 1 | 0 |
| **RoBERTa-base** | 129 (62%) | 43 (21%) | 2 | 1 |

* With RoBERTa, 80 of the 209 lines are rejected, among them "Preheat the oven to 350 degrees.", three of
  the four headings that end with a colon ("For the Streusel:"), and 6 of the 17 instruction sentences.
  The fourth, "For the Muffins:", is kept because RoBERTa tags "Muffins" as a food; it is flagged for review.
* **Most non-ingredient text is still kept.** The taggers learned only from ingredient lines, so they find
  a food in almost any sentence that names one ("This recipe works best with Greek yogurt…" → Greek
  yogurt), and RoBERTa also labels menu words such as "Home" and "Blog" as foods. The rules baseline
  labels every word before the first comma as a food, so it keeps almost everything.
* Most kept lines are at least flagged for review, by low confidence or many unlabeled words. RoBERTa
  keeps 43 of the 209 lines (21%) without a flag, mostly one- or two-word headings ("Prep", "Ingredients"),
  menu items ("Soup Recipes"), and recipe-card details ("Prep Time: 15 minutes").
* Real ingredient lines are almost never rejected: RoBERTa rejects 3 of 975, all lines where it found no
  food and no amount ("kosher salt", "4 ice cubes", "your favorite bread for dunking! essential."). They
  stay flagged for review, so the user sees them instead of losing them.
* The rules were written before the set was scored, with two changes. Before the first scoring, after a
  manual try on a line that is in the set: RoBERTa tags "For" in "For the Streusel:" as a quantity, so
  the heading rule looks for a digit instead of a quantity tag. After code review: a line with a food is
  never a heading, so "Salt and pepper:" is kept, and rejected lines with no food or amount stay flagged.
  That change came from a real ingredient line, not from the test set; the set was scored again, and
  RoBERTa keeps one more of its lines than before (129 instead of 128). Entity F1 and field accuracy are
  unchanged.

### What the confidence means

`confidence` is the lowest probability the tagger gave any labeled word of the line: for RoBERTa, the
softmax probability of the tag that Viterbi decoding chose; for the CRF, the marginal probability of the
chosen tag. The rules give none. It says how sure the tagger is of the labels it gave. It does not say
whether the record holds everything in the line. In the reviewers' miso line the tagger is sure of
every label it gave, so the confidence is 0.99, but "depending on saltiness" has no entity type and got
no label at all. That is what `coverage`, `notes`, and the `conditional` review reason are for.

| RoBERTa confidence | TASTEset test lines | Wrong fields | Pinch of Yum lines | Wrong fields |
|---|---|---|---|---|
| under 0.6 (flagged) | 84 | 23 (27%) | 20 | 10 (50%) |
| 0.6 to 0.9 | 85 | 17 (20%) | 14 | 5 (36%) |
| 0.9 to 0.99 | 127 | 9 (7%) | 26 | 3 (12%) |
| 0.99 and above | 528 | 5 (0.9%) | 91 | 0 |

* Lower confidence means more wrong records, which is why lines under 0.6 are flagged.
* The value is not the probability that the record is right: half of the Pinch of Yum lines under 0.6
  are right, and 14 of the 54 wrong TASTEset test records have a confidence of 0.9 or more.
* The CRF behaves the same way. Every model and test set is in `results/12types/review.md`.

## Folders and Files

| Path | Purpose |
|---|---|
| `predict.py` | **The demo program.** Ingredient lines in (arguments, a file, stdin, a recipe JSONL, or a recipe web page); tags and JSON records out. `--compare` runs all three models side by side. |
| `run_pipeline.py` | Runs every step in order: data, word lists, CRF, evaluation, batch demo, and graphs. `--train-roberta` also retrains RoBERTa. |
| `pantrypal/` | The library that `predict.py` and the scripts share. |
| `pantrypal/textproc.py` | Cleans and tokenizes a line with the training-data tokenizer and keeps character offsets. |
| `pantrypal/labels.py` | The 12 entity types, the 25 BIO labels, the merge of rare types, BIO repair, and BIO-to-span conversion. |
| `pantrypal/taggers.py` | The three taggers with one interface: `RuleTagger`, `CRFTagger` (with its features), `RobertaTagger` (with Viterbi decoding), and `load_tagger(name)`. |
| `pantrypal/decode.py` | Turns tagged words into a PantryPal record: ingredient, amount, unit, package size, preparation, alternatives, notes for unlabeled text, confidence, coverage, review reasons, whether the line is an ingredient at all, and scaling. |
| `pantrypal/data.py` | Loads the processed TASTEset splits and the cross-site gold lines. |
| `pantrypal/spacy_scorer.py` | Entity-level F1 scorer for spaCy, so training keeps the checkpoint with the best validation F1. |
| `scripts/get_data.py` | Downloads TASTEset-2.0 and the NYT data, pinned to exact commits and checked by SHA-256. |
| `scripts/scrape_recipes.py` | Our data collection: scrapes recent recipes from recipe blogs with `recipe-scrapers`, respecting robots.txt. |
| `scripts/clean_data.py` | Cleans TASTEset, NYT, RecipeNLG, and scraped data into tokenized, BIO-tagged JSONL with recipe-level splits. Details: `docs/DATA.md`. |
| `scripts/build_lexicon.py` | Mines the unit, food, and preparation word lists from the NYT data for the rule baseline and the CRF features. |
| `scripts/build_scraped_eval.py` | Turns the readable hand labels in `data/eval/scraped_annotations.txt` into token-level gold tags. |
| `scripts/train_crf.py` | Trains the CRF baseline. Chooses c1 and c2 on validation; optional k-fold cross-validation. |
| `scripts/prepare_corpus.py` | Writes the TASTEset splits as spaCy training files. |
| `scripts/train_roberta.sh` | Two-stage RoBERTa training (macOS / Linux; on Windows use `run_pipeline.py --train-roberta`). |
| `scripts/unfreeze_stage1.py` | Lets the transformer receive gradients again between the two training stages. |
| `scripts/tune_decoding.py` | Estimates the tag-bigram scores and chooses the Viterbi weight on validation. |
| `scripts/train_hf_tagger.py` | Trains DistilBERT (or `roberta-base`) through Hugging Face on the same split, words, labels, and seed, for comparison. |
| `scripts/evaluate_12types.py` | Scores all models on all test sets: per-type F1, field accuracy, kinds of lines, bootstrap intervals, and per-line predictions. |
| `scripts/build_non_ingredient_set.py` | Makes the non-ingredient test set from the saved recipe page in `samples/`. |
| `scripts/evaluate_rejection.py` | Counts non-ingredient lines wrongly kept and ingredient lines wrongly rejected, for every model. |
| `scripts/evaluate_review.py` | Compares the review flag and the confidence with the field errors, from the saved predictions (runs no model). |
| `scripts/learning_curve.py` | CRF validation F1 at 25, 50, and 100% of the training recipes. |
| `scripts/make_graphs.py` | Makes every graph in `docs/images/` from the saved results with one command. |
| `configs/` | spaCy training configurations for the two RoBERTa stages. |
| `models/rules/nyt_lexicon.json` | Word lists for the rule baseline and the CRF features. |
| `models/crf/` | The trained CRF (`crf.pkl`) and its chosen settings and scores (`crf.json`). |
| `models/bio_transitions.json` | Tag-bigram scores and weight for Viterbi decoding. |
| `models/roberta-tasteset/` | The fine-tuned RoBERTa (476 MB). **Not in Git**: download it from OneDrive (see Installation). |
| `data/eval/scraped_annotations.txt` | The 151 cross-site test lines with readable labels, such as `{2\|Q} {cups\|U} oats`, and the labeling conventions. |
| `data/eval/scraped_gold.jsonl` | The same lines as words and gold BIO tags. |
| `data/eval/non_ingredient_lines.tsv` | 209 lines from a recipe page that are not ingredients (headings, instructions, recipe-card details, blog text, comments, menus), one per line with its kind. |
| `examples/new_lines.txt` | New ingredient lines (in no dataset) for trying the system. |
| `samples/` | Raw and processed versions of the same records for each data source. |
| `results/12types/metrics.md`, `metrics.json` | All evaluation tables. |
| `results/12types/predictions_<model>_<test set>.jsonl` | Gold tags, predicted tags, and decoded fields for every test line. |
| `results/12types/learning_curve.json` | CRF validation F1 at three training sizes. |
| `results/12types/rejection.md`, `rejection.json` | The non-ingredient results, with every line wrongly kept or rejected. |
| `results/12types/review.md`, `review.json` | Lines flagged, errors caught, review reasons, and confidence bands for every model and test set. |
| `results/12types/scraped_predictions_roberta.jsonl` | RoBERTa records for all 1,515 lines of the 120 scraped recipes: 265 (17.5%) flagged for review, 1 of them marked as not an ingredient. |
| `docs/images/` | The graphs for the paper and the presentation. |
| `docs/DATA.md` | Data sources, licenses, counts, and every cleaning step. |
| `tests/` | Unit tests for all parts (see Tests). |
| `requirements.txt` | Packages to run, evaluate, test, and graph. |
| `requirements-train.txt` | The extra package to retrain RoBERTa (the pretrained weights). |
| `pyproject.toml` | Project information and the pytest configuration. |
| `LICENSE` | MIT license for our code. The datasets keep their own licenses (see Data). |

## Installation

The Quick Start is enough to run the extractor and the tests. This section adds the saved RoBERTa model,
the public data, and the scraped recipes. The project uses Python 3.12 or 3.13 and runs on a CPU. It needs about 4 GB of RAM and 3 GB of disk
(mostly PyTorch). No GPU, API key, or account is needed.

Clone the repository.

```bash
git clone https://github.com/karriv1508/csc4641-pantrypal-recipe-extraction.git
cd csc4641-pantrypal-recipe-extraction
```

Make a virtual environment and start it.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
```

Install the packages and download the public data.

```bash
pip install -r requirements.txt
python scripts/get_data.py                              # TASTEset-2.0 + NYT, checksum-verified
python scripts/clean_data.py --root . --skip-recipenlg  # about 1 minute
```

**Saved RoBERTa model.** The rules and the CRF work without it. Copy the `models/roberta-tasteset`
folder from the
[team OneDrive folder](https://msoe365-my.sharepoint.com/:f:/g/personal/karriv_msoe_edu/IgCuADrTwMLRRbzmPFo1rIRVAar7drefwAtpJr_zZKZx-FE?e=2P1jda)
(MSOE login) into `models/`, so that `models/roberta-tasteset/model/config.cfg` exists. The weights file
`model/transformer/model` has SHA-256 `c3d8fad588de2a9aea1aba51cb9639fd9b69b748d56eb927f5be11ae23661b59`.
A model you retrain yourself goes to `models/roberta/model-best`, and the programs use it when
`models/roberta-tasteset` is missing.

**Scraped recipes (optional).** For the batch demo, copy `data_processed/scraped_clean.jsonl` from the same
OneDrive folder. The cross-site test set itself is already in `data/eval/`.

## How to Run

Run all commands from the root folder of the repository.

### Extract ingredient lines

```bash
python predict.py "1 1/2 cups whole milk" "2 cloves garlic, minced" --scale 2
python predict.py --file examples/new_lines.txt --tags
echo "salt and pepper to taste" | python predict.py --format json
python predict.py --url https://pinchofyum.com/banana-bread-muffins
python predict.py --html samples/scraped_raw_scraped-pinchofyum-0000.html     # a saved recipe page, offline
python predict.py --recipes data_processed/scraped_clean.jsonl --out results/12types/scraped_predictions_roberta.jsonl
```

| Argument | Default | Meaning |
|---|---|---|
| `lines` | none | One or more ingredient lines. With no lines, no `--file`, and no page, the program reads stdin. |
| `--file` | none | A text file with one ingredient line per line. |
| `--url` | none | A recipe web page. The program reads its schema.org ingredient list and extracts every line. With JSON output, the recipe title goes to stderr, so the output stays valid JSON. |
| `--html` | none | A saved recipe page: the offline version of `--url`. |
| `--recipes` | none | A JSONL file of recipes with an `ingredients` list. Writes one record per line to `--out`. |
| `--out` | `results/12types/<file>_<model>.jsonl` | With `--recipes`: the output file. |
| `--model` | `roberta` | `roberta`, `crf`, or `rules`. Without the RoBERTa model, the default is `crf`. |
| `--model-path` | none | Another location of the saved model. |
| `--format` | `view` | `view`: one field per line, empty fields left out. `json`: one JSON record per line, for software. `pretty`: the same JSON, indented. |
| `--json` | off | The same as `--format json`. |
| `--tags` | off | With `view`: also shows the tagged words, such as `[2]QTY [cups]UNIT [oats]FOOD`. |
| `--scale` | 1 | Also shows the amounts multiplied by this factor. "To taste" amounts are not scaled. |
| `--compare` | off | Runs every available model on the same lines and prints them side by side. |

### Output fields

The view shows the same fields as the JSON, with the same names, and leaves out empty ones. With
`--format json` every field is always present, in the order of this table (with `--recipes`, `recipe`
comes first).

| Field | Type | Meaning | Example: "1 to 2 tablespoons white miso (or tahini), depending on saltiness" |
|---|---|---|---|
| `raw` | text | The line as given. | |
| `text` | text | The cleaned line the tagger saw (½ → 1/2, HTML and bullets removed). | |
| `is_ingredient` | true / false | False for a line with no food and no amount, or a section heading (ends with a colon, no number, no food). The fields from `ingredient` to `conditions` are then empty. A line with no food and no amount stays flagged for review, since the tagger may have missed a real ingredient; a heading is not flagged. | `true` |
| `reject_reason` | text or null | Why the line is not an ingredient: `no food or amount found` or `section heading`. | `null` |
| `ingredient` | text or null | The main ingredient: the first food outside parentheses, with a color, taste, or diet word right before it and a part right after it ("chicken breasts"). | `"white miso"` |
| `food` | text or null | The food words of the ingredient alone. | `"miso"` |
| `quantity` | object or null | `text` as written, `value` as a number (the middle of a range), `min` and `max`, and `scalable`. | `{"text": "1 to 2", "value": 1.5, "min": 1.0, "max": 2.0, "scalable": true}` |
| `unit` | text or null | The unit, normalized and singular. | `"tablespoon"` |
| `unit_text` | text or null | The unit as written. | `"tablespoons"` |
| `package` | object or null | The size of one container: "2 (15 oz) cans" gives `{"quantity": 15.0, "unit": "ounce"}`. | `null` |
| `scalable` | true / false | Whether the amount can be multiplied. False for "to taste" and for lines without an amount. | `true` |
| `preparation` | list | Preparation steps. | `[]` |
| `qualities` | list | Physical qualities ("boneless", "whole"). | `[]` |
| `purpose` | text or null | What the ingredient is for ("for serving"). | `null` |
| `brand` | list | Brand names. | `[]` |
| `alternatives` | list | Other foods joined by "or". | `["tahini"]` |
| `also` | list | Other foods joined by "and" ("salt and pepper" gives `["pepper"]`). | `[]` |
| `optional` | true / false | The line says "optional". | `false` |
| `notes` | list | Text the tagger left unlabeled, kept instead of dropped; a parenthetical is kept whole. | `["depending on saltiness"]` |
| `conditions` | list | Notes that make the amount or the ingredient conditional. | `["depending on saltiness"]` |
| `confidence` | number or null | The lowest probability the tagger gave any labeled word, from 0 to 1 (see What the confidence means). Null for the rules, which give no probabilities. | `0.99` |
| `coverage` | number or null | The share of content words that got a label. | `0.75` |
| `needs_review` | true / false | The record should be checked: no food found, no food or amount found (the line was rejected), confidence under 0.6, coverage under 0.5, or a condition. | `true` |
| `review_reasons` | list | The reasons for `needs_review`. | `["conditional: depending on saltiness"]` |
| `entities` | list | Every tagged span: `type`, `text`, and `start` and `end` character offsets into `text`. Empty when `is_ingredient` is false. | `[{"type": "QUANTITY", "text": "1 to 2", "start": 0, "end": 6}, …]` |
| `scaled` | text or null | Only with `--scale`: the scaled amount ("2-4 tablespoons"), or null if the amount does not scale. | |
| `recipe` | text | Only with `--recipes`: the recipe's id. | |

### Compare the three models

```bash
python predict.py --compare "8 oz Trader Joe's frozen gnocchi"
```

```
8 oz Trader Joe's frozen gnocchi
  rules    [8]QTY [oz]UNIT [Trader Joe's]FOOD [frozen]PROCESS [gnocchi]FOOD
           -> ingredient: Trader Joe's | quantity: 8 | unit: ounce | preparation: frozen
  crf      [8]QTY [oz]UNIT [Trader Joe's]BRAND [frozen]QUALITY [gnocchi]FOOD
           -> ingredient: gnocchi | quantity: 8 | unit: ounce
  roberta  ...
```

The rules take the brand as the ingredient because it comes first. The learned models recognize a
capitalized name before a food as a brand. A model that cannot be loaded is skipped with a message.

### Example outputs

These lines are in none of our datasets. `--tags` adds the tagged words above the fields.

**A package size.** `python predict.py --tags --scale 2 "2 (15 oz) cans chickpeas, drained and rinsed"`

```
2 (15 oz) cans chickpeas, drained and rinsed
  tags          [2]QTY ( [15]QTY [oz]UNIT ) [cans]UNIT [chickpeas]FOOD , [drained]PROCESS and [rinsed]PROCESS
  ingredient    chickpeas
  quantity      2
  unit          can
  package       15 ounce
  preparation   drained, rinsed
  scaled x2     4 cans
  confidence    0.999
```

The decoding rules read the two quantities and two units as 2 cans of 15 ounces each, so doubling the
recipe gives 4 cans.

**An amount that must not scale.** `python predict.py --scale 2 "salt and freshly ground black pepper, to taste"`

```
salt and freshly ground black pepper, to taste
  ingredient    salt
  quantity      to taste (no fixed amount)
  preparation   freshly ground
  also          pepper
  scaled x2     not scaled (no fixed amount)
  confidence    0.983
```

**A mistake.** `python predict.py --tags "1½ cups unsweetened almond milk (or any non-dairy milk)"`

```
1½ cups unsweetened almond milk (or any non-dairy milk)
  tags          [1 1/2]QTY [cups]UNIT [unsweetened]TASTE [almond milk]FOOD ( or any [non-dairy]FOOD milk )
  ingredient    unsweetened almond milk
  quantity      1 1/2 (= 1.5)
  unit          cup
  alternatives  non-dairy
  notes         or any non-dairy milk
  confidence    0.896   coverage 0.875
```

The main fields are right, but the substitute is "non-dairy" instead of "non-dairy milk". The confidence
is above the 0.6 review threshold, so the line is not flagged, but the unlabeled word "milk" keeps the
whole parenthetical in `notes`.

**Text the tagger does not label.** `python predict.py --tags --scale 2 "1 to 2 tablespoons white miso (or tahini), depending on saltiness"`

```
1 to 2 tablespoons white miso (or tahini), depending on saltiness
  tags          [1 to 2]QTY [tablespoons]UNIT [white]COLOR [miso]FOOD ( or [tahini]FOOD ) , depending on saltiness
  ingredient    white miso
  quantity      1 to 2 (= 1-2)
  unit          tablespoon
  alternatives  tahini
  notes         depending on saltiness
  scaled x2     2-4 tablespoons   (check: depending on saltiness)
  confidence    0.99   coverage 0.75
  needs review  conditional: depending on saltiness
```

No entity type covers "depending on saltiness", so it stays unlabeled. It is kept as a note, and because
it makes the amount conditional, the line is flagged for review despite its high confidence.

**Text that is not an ingredient.** `python predict.py --tags "Preheat the oven to 350 degrees." "For the Streusel:"`

```
Preheat the oven to 350 degrees.
  tags          [Preheat the oven to 350 degrees]PROCESS .
  not an ingredient line (no food or amount found); needs review

For the Streusel:
  tags          [For]QTY the Streusel :
  not an ingredient line (section heading)
```

The tags show what the tagger did; the record has `is_ingredient: false`, the reason, and empty fields.
The first line stays flagged for review: from the tags alone it could also be a real ingredient the
tagger missed. "Salt and pepper:" ends with a colon too, but it names foods, so it is kept as an ingredient.

### Evaluate

```bash
python scripts/evaluate_12types.py
```

| Argument | Default | Meaning |
|---|---|---|
| `--models` | `rules crf roberta` | The models to score. |
| `--sets` | `tasteset-test unseen scraped` | The test sets. `val` is also available. |
| `--out` | `results/12types/` | The folder for `metrics.md`, `metrics.json`, and the per-line predictions. |

```bash
python scripts/evaluate_rejection.py      # non-ingredient input -> results/12types/rejection.md
python scripts/evaluate_review.py         # review flag and confidence -> results/12types/review.md
```

`evaluate_rejection.py` takes the same `--models` and `--out` arguments; its TASTEset side needs
`data_processed/`. `evaluate_review.py` reads the saved predictions and runs no model.

### Graphs

```bash
python scripts/make_graphs.py
```

Reads `results/12types/` and writes five graphs to `docs/images/`. It runs no model and takes a few seconds.

| Argument | Default | Meaning |
|---|---|---|
| `--results` | `results/12types/` | The folder with `metrics.json` and `learning_curve.json`. |
| `--out` | `docs/images/` | The folder for the graphs. |

### Everything in order

```bash
python run_pipeline.py                  # data -> word lists -> CRF -> evaluation -> batch demo -> graphs
pip install -r requirements-train.txt
python run_pipeline.py --train-roberta  # also retrains RoBERTa (about 40 minutes on a 2-core CPU)
```

A step whose input is missing is skipped with a message instead of failing.

### Train the models

| Command | What it does |
|---|---|
| `python scripts/build_lexicon.py` | NYT word lists → `models/rules/nyt_lexicon.json` (`--min-count 5`) |
| `python scripts/train_crf.py --cv 5` | CRF → `models/crf/crf.pkl` |
| `bash scripts/train_roberta.sh` | RoBERTa, two stages → `models/roberta/model-best` |
| `python scripts/train_hf_tagger.py` | DistilBERT → `models/distilbert-tasteset` (defaults: `--epochs 6 --lr 5e-5 --batch 32 --seed 4641`) |
| `python scripts/learning_curve.py` | CRF learning curve → `results/12types/learning_curve.json` |

### Collect and clean data

```bash
python scripts/scrape_recipes.py --per-site 120 --delay 1.5
python scripts/clean_data.py --root .                   # with RecipeNLG: about 4 minutes
```

| Argument | Default | Meaning |
|---|---|---|
| `scrape_recipes.py --per-site` | 120 | Recipes to keep from each site. |
| `scrape_recipes.py --delay` | 1.5 | Seconds between requests. |
| `scrape_recipes.py --sites` | Budget Bytes, Cookie and Kate, Pinch of Yum | Sites to try. Only Pinch of Yum allowed our scraper. |
| `clean_data.py --skip-recipenlg` | off | Skips the 2.3 GB RecipeNLG file. |
| `clean_data.py --recipenlg-target` | 25000 | Recipes to sample from RecipeNLG (seed 4641). |

## Data

| Data | Size | Source and license | Used for |
|---|---|---|---|
| TASTEset-2.0 | 1,000 recipes, 5,374 lines; 3,721 / 829 / 824 lines in train / validation / test, split by recipe | Wróblewska et al., MIT | Training, validation, and test |
| NYT ingredient snapshot | 85,008 lines after removing 52% duplicates | New York Times, Apache 2.0 | Word lists for the rules and the CRF features |
| RecipeNLG subset | 25,000 recipes, 218,694 lines, unlabeled | Bień et al. (2020), non-commercial research use | Silver-label training (final improvement) |
| Scraped Pinch of Yum | 120 recipes, 1,515 lines | Our scraper; not redistributed | Cross-site test (151 lines), batch demo, and the non-ingredient test (the one page in `samples/`) |

The full datasets are not in Git because of their size and licenses. Every cleaning step is in `docs/DATA.md`.

## Tests

```bash
python -m pytest
```

The tests take under 30 seconds. The RoBERTa tests are skipped when the model is not downloaded.

| File | What it tests |
|---|---|
| `tests/test_clean_data.py` | Line cleaning (fractions, HTML, bullets, quotes) and the tokenizer with offsets. |
| `tests/test_textproc.py` | That new input and gold data give the same words, and readable detokenization. |
| `tests/test_labels.py` | The label set, the merge of rare types, BIO repair, and spans. |
| `tests/test_decode.py` | Numbers, ranges, "to taste", unit names, package sizes, alternatives, scaling, unlabeled text kept as notes, coverage, the review flag with its reasons, and lines that are not ingredients. |
| `tests/test_taggers.py` | That every tagger gives one valid BIO tag per word, Viterbi decoding, and the RoBERTa model. |
| `tests/test_evaluation.py` | Exact-match scoring, kinds of lines, the bootstrap, and the hand-label format. |
| `tests/test_saved_results.py` | That the saved metrics follow from the saved predictions, that the saved models still give the saved predictions, and that the test set is valid. |
| `tests/test_predict.py` | The demo program: the field view and its names, JSON and indented JSON, `--tags`, scaling, `--compare`, recipe pages (also as JSON), recipe files, notes, rejected lines, and the message for a missing model. |
| `tests/test_make_graphs.py` | That one command makes all graphs. |
| `tests/test_review.py` | That the saved review-flag and confidence numbers follow from the saved predictions. |
| `tests/test_rejection.py` | That the non-ingredient set holds none of the page's ingredient lines, and that the CRF and rules reproduce the saved rejection results. |
| `tests/test_regression.py` | Fixed lines (the peer review's three tests, two lines with unlabeled conditions, the README examples, three lines that are not ingredients) whose tags and fields must match `tests/regression_cases.json`, with the CRF and RoBERTa, and that a line gives the same output alone, in a batch, and on every run. |

When a change is meant to alter one of these outputs, regenerate the expected file and check its diff
before committing:

```bash
python tests/test_regression.py --update
git diff tests/regression_cases.json
```

## Changes After the Peer Review

Group 3 (Aiden Telgenhof and Jacob Minikel) tested the prototype. Each of their findings and what changed:

| Finding | Change | Where to check |
|---|---|---|
| "Depending on saltiness" was dropped while the confidence was 0.99 and no review warning appeared. | Unlabeled words are kept in `notes`; new `conditions`, `coverage`, and `optional` fields; `review_reasons` explains each flag. | Example "Text the tagger does not label"; Main design decisions |
| Unrelated input should produce no output. | `is_ingredient` and `reject_reason`, with every field left empty; a 209-line non-ingredient test set. | Non-ingredient input; `results/12types/rejection.md` |
| The structured output is a little difficult to read. | One field per line with the JSON names, `--format json` and `pretty`, `--tags`, a table of every field, and a Quick Start. | Quick Start; Output fields |
| The output was consistent, the same input giving the same output (praised). | Regression tests on their three lines and the README examples, and a test that a line gives the same output alone, in a batch, and on every run. | `tests/test_regression.py` |
| The documentation did not name dropped context as a limitation. | Limitations on context without an entity type and on what the confidence means; the review-flag numbers recomputed by a script. | Known Limitations; What the confidence means; `results/12types/review.md` |

Entity F1 and field accuracy did not change: the changes are in decoding and output, not in the models.

## Known Limitations

* **One annotation pass.** The 151 cross-site test lines were labeled in one pass, following the
  conventions at the top of `data/eval/scraped_annotations.txt` (which also describes how they were
  labeled). No second annotator has checked them yet; a second check is part of the final improvements.
* **Brands and rare types.** TRADE_NAME, DIET, and EXAMPLE have few training examples.
  "Better Than Bouillon beef flavor base" is tagged as one long food name.
* **One test site.** The cross-site test uses Pinch of Yum only. Other sites, handwritten lists, and
  non-US units are untested.
* **Simple decoding rules.** "1 28-ounce can" without the word "can" loses the package reading. With two
  ingredients ("salt and pepper"), the first is the ingredient and the other is listed under `also`.
* **Context without an entity type.** The 12 types have no type for conditions ("depending on
  saltiness"), substitutes written as a sentence ("use water if you don't have any"), or other remarks.
  The prototype dropped such text without a warning, which the peer review pointed out. It is now kept
  in `notes` and flags the line, but the program does not act on it: it does not turn "use water" into an
  alternative or change the amount.
* **Confidence is about the labels, not the record.** A line can have a confidence of 0.99 and still
  leave something out, and 14 of the 54 wrong TASTEset test records have a confidence of 0.9 or more.
  `needs_review`, `coverage`, and `notes` together say more than the confidence alone.
* **Text that names a food is taken as an ingredient.** The check for non-ingredient input only looks
  for a food or an amount in the tags, and the taggers find foods in blog sentences, comments, and menu
  words, so 62% of the non-ingredient lines are kept (most of them flagged for review). A real fix needs
  a line classifier trained on non-ingredient text as well, which the TASTEset data does not have.
* **BIO cannot represent split entities.** In "chicken or vegetable broth", "chicken … broth" is one
  ingredient written in two pieces.
* **Speed and size.** RoBERTa needs about 21 ms per line on a 2-core CPU and a 476 MB model. The CRF is
  1 MB and about 70 times faster.

## References

* Bień, M., Gilski, M., Maciejewska, M., Taisner, W., Wisniewski, D., & Lawrynowicz, A. (2020). RecipeNLG: A cooking recipes dataset for semi-structured text generation. *Proceedings of INLG 2020*.
* Goel, M., Agarwal, A., Agrawal, S., Kapuriya, J., Konam, A. V., Gupta, R., Rastogi, S., Niharika, & Bagler, G. (2024). Deep learning based named entity recognition models for recipes. *Proceedings of LREC-COLING 2024*, 4542–4554.
* Greene, E. (2015). Extracting structured data from recipes using conditional random fields. *The New York Times Open Blog*. Data: github.com/nytimes/ingredient-phrase-tagger
* Lafferty, J., McCallum, A., & Pereira, F. (2001). Conditional random fields: Probabilistic models for segmenting and labeling sequence data. *Proceedings of ICML 2001*.
* Liu, Y., et al. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692.
* Popovski, G., Kochev, S., Koroušić Seljak, B., & Eftimov, T. (2019). FoodIE: A rule-based named-entity recognition method for food information extraction. *Proceedings of ICPRAM 2019*.
* Wróblewska, A., et al. (2022). TASTEset – Recipe dataset and food entities recognition benchmark. arXiv:2204.07775. Data: github.com/taisti/TASTEset-2.0

## License

Our code is under the MIT license (`LICENSE`). TASTEset-2.0 (MIT), the NYT data (Apache 2.0), and RecipeNLG
(non-commercial research use) keep their own licenses. Scraped recipe pages are not redistributed.
