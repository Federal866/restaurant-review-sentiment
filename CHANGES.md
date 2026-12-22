# Changes vs. the original notebook

Original: `natural_language_processing.ipynb` (author's upload), preserved
unchanged outside this repo. Its pipeline, headings, variable names and
GaussianNB model are kept; the changes below are fixes, documentation and
clearly marked additions.

## Fixes

- **Data path:** `Restaurant_Reviews.tsv` → `../data/Restaurant_Reviews.tsv`
  (dataset copied into `data/`; `delimiter = '\t'`, `quoting = 3` kept).
- **Vectorizer leakage:** the original fitted `CountVectorizer` on all 1,000
  reviews and split afterwards, leaking test vocabulary into training. The
  corpus is now split first and the vectorizer is fitted on the 800 training
  reviews only (vocabulary 1,365 stems; `max_features = 1500` kept).
- **Stratified split:** `stratify = y` added (same `test_size = 0.20`,
  `random_state = 0`); both sets are exactly 50/50 positive.
- **NLTK stopwords reproducibility:** the original relied on a commented-out
  `nltk.download('stopwords')` having been run beforehand. The notebook now
  tries the NLTK corpus and falls back to a vendored copy of the same
  179-word English list, so it executes with no download and no internet.
  Verified: with the vendored list, the original flow reproduces the stored
  outputs exactly (accuracy 0.73, confusion matrix `[[55, 42], [12, 91]]`).
- **Cleaning loop efficiency:** `PorterStemmer()` and the stopword set were
  recreated for every review; they are now created once, and the hardcoded
  `range(0, 1000)` became `range(0, len(dataset))`. Output corpus is
  unchanged.
- **Output size:** `print(corpus)` (all 1,000 reviews) replaced with
  `corpus[:5]`; the prediction printout is truncated to 10 rows.

## Additions (marked as such in the notebook)

- Markdown narrative throughout (the original had headings only), class
  balance chart, and most-frequent-stems-per-class chart ("not" is the top
  negative stem, validating the decision to keep it).
- Full metrics for GaussianNB (precision, recall, F1, ROC-AUC), majority
  baseline (0.50), confusion-matrix heatmap and ROC curve.
- Misclassified-review table (60 of 200) with discussion: negation scope,
  very short reviews, mixed sentiment, sarcasm/comparison.
- Extra comparison section: MultinomialNB and Logistic Regression on the
  same Bag of Words features, Logistic Regression on TF-IDF, and 5-fold
  cross-validation with the vectorizer refitted inside each fold.
- Conclusion section.

## Results before / after

| | Original | Fixed |
|---|---|---|
| GaussianNB accuracy | 0.73 | 0.700 |
| Confusion matrix | `[[55, 42], [12, 91]]` | `[[58, 42], [18, 82]]` |
| Precision / Recall / F1 / ROC-AUC | not reported | 0.661 / 0.820 / 0.732 / 0.700 |

The accuracy drop is entirely due to the honest evaluation (train-only
vocabulary + stratified split); the model and preprocessing are unchanged.
Added models on the fixed split: MultinomialNB 0.805, Logistic Regression
(Bag of Words) 0.815, Logistic Regression (TF-IDF) 0.825.

## Verification

Executed top to bottom in the repo layout: 14 code cells, execution counts
1–14 sequential, no errors, no stderr output, 3 plots rendered.
