# DS Project II - Home Credit Default Risk

Husnain Sattar (23F-0560)
Data Science, Fall 2026

This project builds a leak free binary classification pipeline on the Home Credit
Default Risk dataset. The goal is to predict whether a loan applicant will face
payment difficulties (TARGET = 1) or repay on time (TARGET = 0).
application_train.csv has 307,511 rows and 122 columns. Only 8.07% of clients
default, so models are judged with ROC-AUC, precision, recall and F1 instead of
accuracy.

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

The raw CSV files are not committed to this repository. Download
home-credit-default-risk.zip from Google Classroom, unzip it, and place these
files inside the data folder:

- data/application_train.csv
- data/application_test.csv
- data/HomeCredit_columns_description.csv

Then run the notebooks in order. Notebook 01 cleans the data, explores it, and
saves data/cleaned_train.parquet with the train, validation and test split.
Notebook 02 builds features, trains the models and saves the results.

## Repository structure

```
notebooks/   01_data_cleaning_eda.ipynb, 02_feature_engineering_modeling.ipynb
src/         features.py (cleaning and domain features), evaluate.py (metrics)
reports/     DS_Project_II_Report.pdf, figures, model_results.json
slides/      DS_Project_II_Presentation.pptx
data/        raw and cleaned data, not committed (see .gitignore)
```

## Leaderboard

5 fold stratified cross validation on the training set. Threshold tuned on the
validation set for best F1. Final numbers on the held out test set.

| Model | CV ROC-AUC | Test ROC-AUC | Precision @tuned | Recall @tuned | F1 @tuned | Log-loss | Brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression L1 (alpha=10, liblinear, balanced) | 0.7507 +- 0.0019 | 0.7535 | 0.2345 | 0.4049 | 0.2970 | 0.5891 | 0.2014 |
| Logistic Regression weak-penalty baseline (alpha=1e-6, balanced) | 0.7505 +- 0.0017 | 0.7529 | 0.2456 | 0.3730 | 0.2962 | 0.5892 | 0.2014 |
| Logistic Regression L2 (alpha=1, balanced) | 0.7504 +- 0.0016 | 0.7531 | 0.2285 | 0.4208 | 0.2962 | 0.5891 | 0.2014 |
| Random Forest (200 trees, max_depth=12, balanced_subsample) | 0.7409 +- 0.0048 | 0.7460 | 0.2213 | 0.4111 | 0.2877 | 0.5081 | 0.1651 |
| Decision Tree (max_depth=6, balanced) | 0.7240 +- 0.0032 | 0.7291 | 0.2186 | 0.4087 | 0.2849 | 0.6034 | 0.2080 |

Best model selected by 5 fold CV ROC-AUC: Logistic Regression L1 (CV ROC-AUC
0.7507). The test set was used only for final evaluation, where it scored test
ROC-AUC 0.7535 at tuned threshold 0.67. The weak-penalty baseline uses
alpha = 1e-6, a very weak penalty that is practically unregularized but not
strictly an unregularized maximum likelihood fit. Note that scikit-learn 1.10.0
(pinned in requirements.txt) removed the old C and penalty parameters, so
regularization strength is alpha = 1/C. Random forest has worse ROC-AUC but better calibrated probabilities, shown
by its lower log loss and Brier score.
