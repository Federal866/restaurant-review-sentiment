# Restaurant Review Sentiment Analysis (NLP)

Classifying 1,000 restaurant reviews as positive or negative with a classic
NLP pipeline: text cleaning, stopword removal (keeping **"not"**, because
negation matters for sentiment), Porter stemming, a Bag of Words model, and
a Gaussian Naive Bayes classifier.

The author's original pipeline and model are preserved. Evaluation was made
leakage-free during the portfolio cleanup (train-only vectorizer vocabulary,
stratified split — see [`CHANGES.md`](CHANGES.md)), and a clearly marked
extra section compares Multinomial Naive Bayes and Logistic Regression
(Bag of Words and TF-IDF) on the same split.

## Notebook

| Notebook | What it does |
|---|---|
| [`notebooks/restaurant_review_sentiment.ipynb`](notebooks/restaurant_review_sentiment.ipynb) | Dataset overview and class balance, text cleaning (letters only, lowercase, stopwords minus "not", Porter stemming), stratified 80/20 split, Bag of Words fitted on training reviews only, most-frequent-stem analysis per class, GaussianNB with full metrics + confusion matrix + ROC, majority baseline, misclassified-review analysis, an added MultinomialNB / Logistic Regression / TF-IDF comparison with 5-fold cross-validation, and a conclusion |

## Dataset

| File | Shape | Contents |
|---|---|---|
| `data/Restaurant_Reviews.tsv` | 1,000 × 2 | `Review` (free text) and `Liked` (1 = positive, 0 = negative); perfectly balanced, 500 / 500, no missing values |

The file is tab-separated and reviews may contain quote characters, so it is
read with `delimiter = '\t'` and `quoting = 3`.

> **Dataset source / licence:** the exact source and licence of this copy
> still need to be confirmed by the author before public redistribution.
> If redistribution is not permitted, publish the code only and link to the
> original dataset instead.
>
> **The dataset is not included in this repository** (source/licence
> unconfirmed, so it is not redistributed). To run the notebook(s), obtain
> the dataset from its original source and place it under `data/` with the
> filename(s) shown above.

## Method

1. **Cleaning** — keep letters only, lowercase, split into words.
2. **Stopword removal** — NLTK English stopwords, except "not" is kept so
   "not good" does not collapse into "good". If the NLTK `stopwords` corpus
   is not installed, the notebook falls back to a vendored copy of the same
   179-word list, so no download is required.
3. **Stemming** — Porter stemmer ("loved" → "love", "tasty" → "tasti").
4. **Split** — stratified 80/20 (`random_state = 0`), before vectorizing.
5. **Bag of Words** — `CountVectorizer(max_features = 1500)` fitted on the
   800 training reviews only (1,365-stem vocabulary); test reviews are
   transformed with that fixed vocabulary.
6. **Classifier** — Gaussian Naive Bayes (the author's original model).

## Results

Test set: 200 reviews (100 positive / 100 negative).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.500 | — | — | — | — |
| **GaussianNB (Bag of Words)** — original model | **0.700** | 0.661 | 0.820 | 0.732 | 0.700 |
| MultinomialNB (Bag of Words) — added | 0.805 | 0.808 | 0.800 | 0.804 | 0.887 |
| Logistic Regression (Bag of Words) — added | 0.815 | 0.794 | 0.850 | 0.821 | 0.897 |
| Logistic Regression (TF-IDF) — added | 0.825 | 0.816 | 0.840 | 0.828 | 0.886 |

GaussianNB confusion matrix: `[[58, 42], [18, 82]]` — it recognises positive
reviews well (recall 0.82) but predicts 42 of 100 negative reviews as
positive. Five-fold cross-validation of the added models (vectorizer
refitted per fold) gives 0.795 ± 0.022 (MultinomialNB), 0.807 ± 0.033
(Logistic Regression, Bag of Words) and 0.807 ± 0.034 (Logistic Regression,
TF-IDF), confirming the ranking is not an artefact of one split.

The original notebook reported 73% accuracy; the drop to 70% comes from the
evaluation fixes (train-only vocabulary, stratified split), not from
changing the model. The main lesson of the project: GaussianNB's Gaussian
assumption fits sparse word counts poorly — count-appropriate classifiers
beat it by roughly 10 points on identical features.

## Limitations

- Bag of Words ignores word order, so negation scope ("not hot"), sarcasm
  and mixed-sentiment reviews are systematically hard; the notebook inspects
  the misclassified reviews in detail.
- Stemming conflates some distinct words and produces non-words ("tasti",
  "servic"); lemmatisation would be cleaner.
- 1,000 short reviews is small; results would not necessarily transfer to
  other restaurants, cuisines or platforms.
- No hyperparameter tuning was performed, deliberately, to keep the
  comparison honest.

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook restaurant_review_sentiment.ipynb
```

Run all cells top to bottom. No internet access is needed: the stopword
list falls back to the vendored copy if the NLTK corpus is absent.
