# Multiclass Classification & Boosting Methods

Eight algorithms, one six-class problem: predicting skin disease type from the UCI Dermatology dataset, comparing classical models against gradient boosting. Plus a bonus round tackling a much harder problem — pushing F1 above 0.90 on an imbalanced binary dataset.

## Part 1 — Dermatology (6-class classification)

366 patients, 34 clinical/histopathological features, 6 disease classes. Only one column (age) had missing values, imputed with the median.

Models compared, all evaluated with macro-F1 (since the classes aren't evenly sized) and a shared `evaluate()` helper for consistent reporting:

- **SVM (RBF kernel)** — scikit-learn builds multiclass support internally via one-vs-rest
- **Logistic Regression — One-vs-Rest** — `liblinear` solver, trains 6 independent binary classifiers under the hood
- **Logistic Regression — Multinomial (softmax)** — a genuinely different objective from OVR: one true multinomial loss instead of 6 separate binary ones
- **KNN** — grid-searched over K = 1 to 30 using 5-fold CV, scored on macro-F1
- **Decision Tree** — depth-capped at 5 to keep it from overfitting on a fairly small dataset
- **XGBoost** — grid-searched over tree count and depth; labels remapped to 0-5 since XGBoost needs contiguous zero-indexed classes
- **LightGBM** — run with defaults, since the dataset is small enough that heavy tuning wasn't likely to matter much
- **AdaBoost** — 200 stumps, SAMME multiclass mode

All eight models score above 0.42 macro-F1, and the notebook ends with a ranked summary table so the differences are easy to compare directly rather than scrolling back through eight separate reports.

### On extending KNN and Decision Trees to multi-label

A theory section covering how these two specific algorithms adapt to multi-label problems (where a sample can belong to more than one class at once): KNN by taking the label-frequency vote across neighbors, and Decision Trees by storing label-frequency vectors at each node instead of a single class — both distinct from the more generic problem-transformation approaches like One-vs-Rest or Classifier Chains.

## Part 2 (bonus) — Diabetes detection, targeting F1 > 0.90

A tighter, harder constraint than usual: get F1 above 0.90 on the Pima Indians Diabetes dataset, which is meaningfully imbalanced. The approach:

- **SMOTE**, applied only within training folds (never touching the test set) to avoid any leakage from synthetic samples
- **XGBoost**, with a low learning rate (0.03) offset by more trees (600) for a smoother, more stable fit
- **Threshold tuning via cross-validation** — instead of trusting the default 0.5 cutoff, the F1-optimal threshold is found using out-of-fold predictions inside 5-fold CV, with SMOTE reapplied inside each fold, then the median of those thresholds is locked in and applied once to the untouched test set

This mirrors the imbalanced-learning approach from the breast cancer / diabetes project in this portfolio, but pushed further with per-fold threshold search rather than a single train-set threshold.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook multiclass_classification_and_boosting.ipynb
```

Both datasets load directly from public URLs inside the notebook (UCI and a public GitHub CSV) — no manual download needed.

## Stack

pandas, numpy, scikit-learn, xgboost, lightgbm, imbalanced-learn, matplotlib, seaborn
