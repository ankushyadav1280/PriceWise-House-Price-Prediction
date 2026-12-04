import pandas as pd
import numpy as np


def what_if_analysis(model, current_inputs,
                     feature, X_train):

    # Get feature range from training data
    min_value = float(X_train[feature].min())
    max_value = float(X_train[feature].max())

    # Generate 30 different values
    feature_values = np.linspace(
        min_value, max_value, 30
    )

    # Create 30 housing scenarios
    scenarios = pd.DataFrame(
        [current_inputs.copy() for _ in range(30)]
    )

    # Change only the selected feature
    scenarios[feature] = feature_values

    # Match model feature order
    scenarios = scenarios[
        list(model.feature_names_in_)
    ]

    # Check valid housing combinations
    valid = (
        (scenarios["AveBedrms"] <= scenarios["AveRooms"])
        & (scenarios["AveRooms"] > 0)
        & (scenarios["AveBedrms"] > 0)
        & (scenarios["AveOccup"] > 0)
        & (scenarios["Population"] > 0)
    )

    # Predict valid scenarios in one batch
    predictions = np.full(30, np.nan)

    if valid.any():
        predictions[valid.to_numpy()] = (
            model.predict(scenarios.loc[valid])
            * 100000
        )

    # Prepare results
    results = pd.DataFrame({
        feature: feature_values,
        "Predicted Price ($)": predictions
    })

    return results