# PriceWise: House Price Prediction App

## Project Overview
A machine learning project developed during the
SkillMe Machine Learning Internship to predict
house prices using the California Housing dataset.

## Intern Details
- Name: Ankush Yadav
- Organization: SkillMe
- Domain: Machine Learning
- Week: 1

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## Dataset
- California Housing Dataset
- Total Records: 20,640
- Input Features: 8
- Target: Median House Value
- Training Data: 80%
- Testing Data: 20%

## Key Data Observations
1. House prices are concentrated in lower and
   middle price ranges.
2. Median income has a positive relationship
   with house prices.
3. House age has a weaker relationship with
   house prices compared to median income.

## Model Performance

| Metric | Result |
|---|---:|
| Baseline MAE | $90,606.85 |
| Linear Regression MAE | $53,320.01 |
| RMSE | $74,558.14 |
| R2 Score | 0.5758 |
| MAE Improvement | 41.15% |

## Model Evaluation
On average, the Linear Regression prediction
is off by approximately $53,320.01.

## Visualizations
- House Price Distribution
- Median Income vs House Price
- House Age vs House Price
- Feature Correlation Heatmap
- Baseline vs Linear Regression
- Actual vs Predicted House Prices

## How to Run
1. Open the notebook in Google Colab.
2. Select Runtime > Run all.
3. Explore the charts and model results.

## Limitations
- The dataset is based on 1990 census data.
- House values are capped at approximately $500,000.
- Linear Regression may not capture complex
  nonlinear relationships.

## Future Improvements
- Decision Tree Regression
- Random Forest Regression
- Feature Engineering
- Streamlit Web Application
- Interactive What-If Explorer

## Author
Ankush Yadav
