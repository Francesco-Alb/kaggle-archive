# Kaggle Playground Series - Season 6, Episode 11: Predicting Credit Card Fraud

The objective of this challenge is to predict the probability that a transaction is fraudulent (`is_fraud`).

---

## Challenge Overview

- **Competition:** [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) (`playground-series-s6e11`)
- **Task:** Binary Classification
- **Target Variable:** `is_fraud` (values: probabilities between 0 and 1)
- **Evaluation Metric:** [Area Under the ROC Curve (ROC AUC)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)

### Metric Formula

ROC AUC measures the area under the receiver operating characteristic curve:

$$
\mathrm{AUC}=\int_0^1 \mathrm{TPR}(\mathrm{FPR})\,d(\mathrm{FPR})
$$

where:

$$
\mathrm{TPR}=\frac{TP}{TP+FN}
\qquad
\mathrm{FPR}=\frac{FP}{FP+TN}
$$

Equivalently, ROC AUC is the probability that a randomly selected positive example receives a higher predicted probability than a randomly selected negative example.

### Submission Format

For each `id` in the test set, predict a probability for `is_fraud`. The submission file must contain a header and use this format:

```csv
id,is_fraud
699960,0.3
699961,0.9
699962,0.2
etc.
```

### Timeline

- **Start Date:** November 1, 2026
- **Entry Deadline:** November 30, 2026
- **Team Merger Deadline:** November 30, 2026
- **Final Submission Deadline:** November 30, 2026

All deadlines are at 11:59 PM UTC unless otherwise noted.

---

## About the Challenge

This is a Tabular Playground Series challenge using a lightweight, synthetically generated dataset based on real-world-style transaction data. It provides a compact environment for experimenting with feature engineering, visualizations, validation strategies, and classification models.