# Hazard Classification Model

A machine learning model for classifying hazards based on product descriptions and other features. This project was developed as part of the LogicLoom Task 1 Round 2 competition.

## Problem Statement

The goal is to classify different types of hazards from product data. The model predicts hazard categories using text and other features from product descriptions. Performance is evaluated using macro-averaged F1-score on the predicted `hazard` labels against the ground truth `hazards-type` annotations.

## Dataset

- **Training Data**: [`hazards.csv`](data/hazards.csv) and [`hazards.xlsx`](data/hazards.xlsx)
- **Test Data**: [`Hazards_UNLABELLED_TEST.csv`](data/Hazards_UNLABELLED_TEST.csv)
- **Output Format**: Predictions should include `hazard` and `product` columns

## Tech Stack

- **Python**: Primary programming language
- **Scikit-learn**: Machine learning framework
- **XGBoost**: Gradient boosting classifier
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **TF-IDF Vectorization**: Text feature extraction
- **Pickle**: Model serialization

## Model Architecture

The model uses a combination of:
1. **TF-IDF Vectorization**: For text feature extraction from product descriptions
2. **XGBoost Classifier**: For classification with gradient boosting
3. **Label Encoding**: For categorical target variables

### Model Files
- [`hazard_classification_model.pkl`](models/hazard_classification_model.pkl): Trained XGBoost model
- [`tfidf_vectorizer.pkl`](models/tfidf_vectorizer.pkl): Fitted TF-IDF vectorizer
- [`label_map.pkl`](models/label_map.pkl): Label encoding mappings

## Usage

### Run predictions
```bash
python main.py
```

## Performance

- **Best F1-Score**: 0.73 (macro-averaged)
- **Best Run Results**: [`result_xgboost0.73.csv`](best_run/result_xgboost0.73.csv)

## Model Development Process

1. **Data Preprocessing**: Text cleaning and feature extraction using TF-IDF
2. **Model Training**: XGBoost classifier with hyperparameter tuning
3. **Validation**: Cross-validation on training set split
4. **Testing**: Predictions on unlabeled test set

## Contributors

- **Team PyRates**: 
    - Adrija De
    - Harshit Sahu
    - Rajat Shenoi

