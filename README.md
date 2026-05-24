# KNN News Classification and Insurance Cost Regression

This project implements two K-Nearest Neighbor workflows from scratch:

1. **News article classification** across five categories: sport, business, politics, entertainment, and tech.
2. **Medical insurance cost regression** for estimating individual insurance charges.

The project compares standard KNN and distance-weighted KNN, evaluates multiple `k` values, and reports cross-validation metrics for both classification and regression tasks.

## Project Highlights

- Implemented custom K-fold cross-validation and shuffling without using ready-made validation utilities.
- Implemented standard KNN and weighted KNN from scratch for both classification and regression.
- Built Bag-of-Words unigram and bigram text features for news article classification.
- Applied TF-IDF weighting and stopword analysis for feature interpretation.
- Implemented accuracy, macro precision, macro recall, MAE, and min-max normalization from scratch.
- Compared raw versus normalized features for insurance cost regression.
- Includes notebook and Python script versions of the implementation.

## Repository Structure

```text
knn-news-insurance/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── .gitkeep
│   └── README.md
├── notebooks/
│   └── knn_news_insurance.ipynb
├── src/
│   └── knn_news_insurance.py
├── outputs/
│   └── .gitkeep
└── docs/
    ├── assignment-summary.md
    ├── cleanup-notes.md
    ├── cv-bullets.md
    └── github-upload-checklist.md
```

## Datasets

Datasets are intentionally **not included** in this repository.

Place the files as follows:

```text
data/
├── news_articles.csv
└── insurance.csv
```

Expected news dataset columns:

```text
ArticleId, Text, Category
```

Expected insurance dataset columns:

```text
age, sex, bmi, children, smoker, region, charges
```

## Installation

```bash
pip install -r requirements.txt
```

## Running the Notebook

```bash
jupyter notebook notebooks/knn_news_insurance.ipynb
```

## Running the Python Script

```bash
python src/knn_news_insurance.py
```

## Methods

### News Classification

- Bag-of-Words unigram features
- Bag-of-Words bigram features
- TF-IDF weighted features
- Stopword-based word interpretation
- Standard KNN and weighted KNN
- 5-fold cross-validation
- Accuracy, macro precision, and macro recall

### Insurance Regression

- Categorical feature encoding
- Min-max normalization
- Standard KNN and weighted KNN regression
- 5-fold cross-validation
- Mean Absolute Error evaluation

## Notes

This repository is structured as a portfolio-ready machine learning project. The original assignment handout and datasets are excluded to avoid redistributing course material or dataset files.
