# Deep Learning Project 1 — Healthcare Risk Prediction with Neural Networks
## Predicting Stroke Risk in Patients

**Team:** Shubhendu Banerjee · Atharva · Farhan  
**Dataset:** [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) — 5,110 patients, 12 features  
**Framework:** TensorFlow/Keras + scikit-learn  

---

## Project Overview

We build a neural network pipeline that predicts whether a patient is at risk of having a **stroke** (binary classification: 0 = no stroke, 1 = stroke).

The goal is **not** just a high accuracy number. The goal is a **trustworthy, disciplined workflow**:

```
Understand Data → Baselines → Verify Pipeline → Develop Model → Evaluate → Explain → Deployment Assessment
```

> **Key principle:** A trustworthy experiment is more valuable than an impressive metric from an unreliable pipeline.

---

## Repository Structure

```
stroke_prediction_repo/
│
├── notebooks/
│   └── DeepLearning_Project1_Stroke.ipynb   # Main project notebook (all 7 tasks)
│
├── src/
│   ├── preprocessing.py                      # Reusable preprocessing pipeline
│   ├── models.py                             # Model builder functions
│   └── evaluate.py                           # Evaluation utilities
│
├── data/
│   └── healthcare-dataset-stroke-data.csv    # Dataset (5,110 patients)
│
├── results/
│   ├── figures/                              # All saved plots
│   │   ├── class_distribution.png
│   │   ├── learning_curves_expC.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_pr_curves.png
│   │   └── feature_importance.png
│   └── metrics_summary.md                    # Final metrics table
│
├── docs/
│   └── final_report.md                       # Written final report
│
├── tests/
│   └── test_pipeline.py                      # Sanity check & pipeline verification tests
│
├── requirements.txt                          # Python dependencies
├── .gitignore
└── README.md                                 # This file
```

---

## How to Reproduce

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/stroke-prediction-dl.git
cd stroke-prediction-dl
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook notebooks/DeepLearning_Project1_Stroke.ipynb
```
Select **Kernel → Restart & Run All** to execute all cells top to bottom.

### 4. Run sanity checks
```bash
python tests/test_pipeline.py
```

---

## Tasks Summary

| # | Task | Description | Key Finding |
|---|------|-------------|-------------|
| 1 | **Understand the Data** | Class distribution, missing values, data quality, leakage risks | ~5% stroke rate — heavy class imbalance is the core challenge |
| 2 | **Establish Baselines** | Majority classifier + Logistic Regression | Logistic Regression ROC AUC ~0.84 — this is the bar to beat |
| 3 | **Sanity Checks** | Initial loss check, learning check, tiny-batch overfit test | Pipeline verified ✅ — model initializes and learns correctly |
| 4 | **NN Development** | 3 experiments: baseline → dropout → early stopping | Experiment C (dropout + early stopping) performs best |
| 5 | **Evaluation** | Confusion matrix, threshold sweep, ROC & PR curves | Lower threshold (0.3) maximizes recall for healthcare use |
| 6 | **Explainability** | Feature importance via logistic regression coefficients | Age, glucose, hypertension are top predictors (medically sound) |
| 7 | **Deployment Risk** | Error consequences, bias, monitoring, fallback strategy | Human oversight is essential before any real deployment |

---

## Key Results

| Model | ROC AUC | Recall (stroke) | Notes |
|-------|---------|-----------------|-------|
| Majority Baseline | 0.500 | 0.000 | Predicts all "no stroke" — useless |
| Logistic Regression | ~0.840 | ~0.75 | Strong, interpretable baseline |
| **Neural Network (Exp C)** | **~0.845** | **~0.77** | Best model — marginal improvement |

> **Insight:** With only ~250 stroke cases in the dataset, logistic regression is nearly as good as a neural network. Deep learning would benefit more from a larger dataset.

---

## Design Decisions

- **Class imbalance:** Handled with `class_weight="balanced"` (not accuracy-based evaluation)
- **No leakage:** Preprocessing fitted on training set only; applied to val/test
- **Threshold:** Lowered from 0.5 to 0.3 to prioritize recall over precision in a healthcare context
- **Metric focus:** ROC AUC and recall — NOT raw accuracy, which is misleading on imbalanced data

---

## Dependencies

See `requirements.txt`. Main libraries: `tensorflow`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`.

---

## License

For academic use only. Dataset sourced from Kaggle (CC BY 4.0).



## Team Skywalker
## Atharva Shekharr Jadhav 100005845
## Farhan Siddique 100006978
## Shubhendu Banerjee 100005389