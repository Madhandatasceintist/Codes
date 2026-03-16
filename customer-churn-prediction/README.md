# Customer Churn Prediction
madhan kumar project 
## Project Overview
This project predicts whether a telecom customer will churn (leave the company) using classic machine learning models. It includes data preprocessing, exploratory analysis, training multiple models, evaluation, and a prediction script for new data.

## Dataset
The project uses the Telco Customer Churn dataset. A small sample file is included at `data/churn_data.csv` so the project runs end-to-end out of the box. For real model performance, replace it with the full dataset using the same columns.

## Installation
1. Create and activate a Python virtual environment (recommended).
2. Install dependencies:
   `pip install -r requirements.txt`

## How to Run
1. Train and evaluate models:
   `python main.py`

2. Predict churn for new customers:
   `python src/predict.py --input data/churn_data.csv --output predictions.csv`

## Model Results
The script prints accuracy, confusion matrix, and classification report for:
- Logistic Regression
- Decision Tree
- Random Forest

The best model (by accuracy) is saved to `models/churn_model.pkl`. Results will vary based on the dataset you use.
