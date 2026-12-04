
# 🏠 PriceWise - House Price Prediction

## Project Overview

PriceWise is an interactive machine learning application
that predicts California housing values using a trained
Random Forest Regression model.

Developed as part of the SkillMe Machine Learning Internship.

## Features

- Real-time house price prediction
- Eight interactive housing input sliders
- Input validation and error handling
- House price distribution visualization
- Interactive What-If Analysis
- 2,000 housing locations on an interactive map
- Random Forest feature importance visualization
- Model interpretation and insights
- Professional Streamlit dashboard

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib
- Google Colab
- VS Code

## Dataset

California Housing Dataset

- Total records: 20,640
- Input features: 8
- Source: 1990 California Census
- Target: Median House Value

## Model Performance

| Metric | Result |
|---|---|
| Best Model | Random Forest |
| Test MAE | 0.3459 |
| Test MAE in USD | $34,590 |
| Reported Improvement | 35.13% |
| Training Records | 16,512 |
| Testing Records | 4,128 |

## Project Structure

    PriceWise/
    ├── app.py
    ├── what_if.py
    ├── price_model.joblib
    ├── test_model.py
    ├── test_results.csv
    ├── PriceWise_House_Price_Prediction.ipynb
    ├── PriceWise_Model_Testing.ipynb
    ├── requirements.txt
    ├── README.md
    └── screenshots/

## Installation and Usage

Install the required dependencies:

    pip install -r requirements.txt

Run the Streamlit application:

    python -m streamlit run app.py

Open the application:

http://localhost:8501

## Application Screenshots

### House Price Prediction

![Dashboard](screenshots/app_preview.png)

### What-If Analysis

![What-If Analysis](screenshots/what_if_income.png)

### Interactive Housing Map

![Housing Map](screenshots/housing_map.png)

### Feature Importance

![Feature Importance](screenshots/feature_importance.png)

### Input Validation

![Input Validation](screenshots/input_validation.png)

## Project Milestones

- Week 1: Data exploration and baseline regression
- Week 2: Model comparison and optimization
- Week 3: Streamlit application development
- Week 4: What-if analysis, mapping and model interpretation

## Limitations

- The model uses historical 1990 census data.
- Predictions do not represent current market prices.
- The dataset represents California census block groups.
- Predictions may be unreliable for unusual input combinations.
- Feature importance does not establish causation.

## Future Improvements

- Integration with modern housing datasets
- Cloud deployment
- Advanced model explainability using SHAP
- Hyperparameter optimization
- Real-time housing market integration

## Developer

Ankush Yadav

B.Tech - Computer Science and Engineering

SkillMe Machine Learning Internship

## Disclaimer

This project is developed for educational purposes.
It should not be used for actual property valuation
or financial decisions.
