
# PriceWise - House Price Prediction App

## Project Overview
A machine learning project developed during the
SkillMe Machine Learning Internship to predict
California housing values.

## Dataset
- California Housing Dataset
- Total records: 20640
- Training records: 16512
- Testing records: 4128
- Train-test split: 80:20

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Google Colab

## Week 1: Exploratory Data Analysis
- Dataset exploration and visualization
- Average-price baseline
- Linear Regression model
- Actual vs predicted price analysis

## Week 2: Better Models and Avoiding Overfitting
- Decision Tree Regression
- Random Forest Regression
- Five-fold cross-validation
- Feature engineering
- Feature importance analysis
- Model serialization and verification

## Cross-Validation Results

| Model             |   CV MAE |   Standard Deviation |   MAE ($) |
|:------------------|---------:|---------------------:|----------:|
| Random Forest     |   0.3479 |               0.0066 |   34791.6 |
| Decision Tree     |   0.4233 |               0.0084 |   42332.1 |
| Linear Regression |   0.5291 |               0.0053 |   52906.2 |

## Decision Tree Depth Analysis

|   Max Depth |   Training MAE |   Testing MAE |   Overfitting Gap |
|------------:|---------------:|--------------:|------------------:|
|           3 |         0.5887 |        0.5978 |            0.0091 |
|           5 |         0.5063 |        0.5223 |            0.0159 |
|          10 |         0.3192 |        0.4332 |            0.114  |
|          20 |         0.023  |        0.4494 |            0.4264 |

## Understanding Overfitting

Overfitting occurs when a model learns training
data too closely and performs poorly on unseen data.

The unrestricted decision tree achieved a training
MAE of 0.0000 and a testing MAE
of 0.4547.

The depth comparison plot shows how training
and testing errors change with model complexity.

The selected tree depth was 10,
based on training cross-validation.

## Feature Engineering

A Bedroom-to-Room Ratio feature was evaluated.

- Original CV MAE: 0.3479
- Engineered CV MAE: 0.3498
- Improvement: -0.53%
- New feature selected: False

## Feature Importance

| Feature    |   Importance |
|:-----------|-------------:|
| MedInc     |       0.5607 |
| AveOccup   |       0.1391 |
| Latitude   |       0.0838 |
| Longitude  |       0.0835 |
| HouseAge   |       0.0504 |
| AveRooms   |       0.0372 |
| Population |       0.0229 |
| AveBedrms  |       0.0224 |

## Final Model Performance

| Metric | Result |
|---|---|
| Best Model | Random Forest |
| Linear Regression MAE | 0.5332 |
| Final Model MAE | 0.3459 |
| RMSE | 0.5232 |
| R2 Score | 0.7911 |
| MAE Improvement | 35.13% |
| Average Prediction Error | $34,589.14 |

MAE represents the average absolute difference
between predicted and actual housing values.

## Saved Model

The selected model is saved as price_model.joblib
and can be loaded without retraining.

Scikit-learn version: 1.6.1

## Repository Structure

- PriceWise_House_Price_Prediction.ipynb
- PriceWise_Model_Testing.ipynb
- price_model.joblib
- README.md

## How to Run

Open the main notebook in Google Colab and run
all cells. Use the testing notebook to verify
the saved model.

## Limitations

- Based on historical California housing data.
- Housing values are capped near $500,000.
- Predictions are estimates, not current market prices.
- Test errors were inspected during depth analysis,
  so the test set is not completely untouched.

## Future Scope

- Streamlit web application
- Interactive house price prediction
- What-if analysis
- Geographical visualization

## Author

Ankush Yadav

Machine Learning Intern - SkillMe
