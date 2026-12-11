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

Model results will be added here after the modeling phase.
