# Assignment Summary

This project is based on a two-part machine learning assignment about K-Nearest Neighbor methods.

## Part 1: News Article Classification

Goal: classify English news articles into five categories:

- sport
- business
- politics
- entertainment
- tech

Main tasks:

- Build Bag-of-Words features using unigram and bigram representations.
- Implement KNN and weighted KNN classifiers.
- Analyze predictive words, including stopword and non-stopword effects.
- Run experiments with `k = 1, 3, 5, 7, 9`.
- Evaluate using 5-fold cross-validation.
- Report accuracy, precision, and recall.
- Perform error analysis on misclassified samples.

## Part 2: Medical Insurance Cost Regression

Goal: estimate medical insurance charges using tabular features.

Main tasks:

- Implement KNN and weighted KNN regressors.
- Encode categorical variables.
- Compare raw features against min-max normalized features.
- Run experiments with `k = 1, 3, 5, 7, 9`.
- Evaluate using 5-fold cross-validation.
- Report Mean Absolute Error.
- Analyze the effect of normalization and `k`.

## Implementation Constraints

The core algorithmic components are implemented from scratch:

- KNN
- weighted KNN
- K-fold cross-validation
- shuffle logic
- accuracy
- precision
- recall
- MAE
- min-max normalization

Scikit-Learn is only used for text vectorization and TF-IDF transformation.
