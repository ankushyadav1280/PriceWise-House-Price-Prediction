import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Load saved model
model_path = Path(__file__).parent / "price_model.joblib"
model = joblib.load(model_path)

# Five different test cases
test_cases = pd.DataFrame([
    [5.5, 25, 6, 1.2, 1200, 3, 34.05, -118.25],
    [1.5, 40, 4, 1, 2000, 4, 36.50, -119.50],
    [12, 10, 9, 2, 800, 2, 37.77, -122.42],
    [0.5, 52, 2, 1, 5000, 8, 34.05, -118.25],
    [15, 2, 15, 3, 100, 1, 37.77, -122.42]
], columns=[
    "MedInc", "HouseAge", "AveRooms",
    "AveBedrms", "Population", "AveOccup",
    "Latitude", "Longitude"
])

# Match model feature order
test_cases = test_cases[list(model.feature_names_in_)]

# Generate predictions
predictions = model.predict(test_cases) * 100000

# Prepare testing results
results = pd.DataFrame({
    "Test Case": [
        "Normal House",
        "Low Income Area",
        "High Income Area",
        "Extreme Low Income",
        "Extreme High Income"
    ],
    "Predicted Price ($)": predictions.round(2),
    "Status": np.where(
        np.isfinite(predictions) & (predictions > 0),
        "PASS",
        "FAIL"
    )
})

print("\nPRICEWISE MODEL TESTING")
print("=" * 65)
print(results.to_string(index=False))

print("\nTotal Tests:", len(results))
print("Passed:", (results["Status"] == "PASS").sum())
print("Failed:", (results["Status"] == "FAIL").sum())

# Save testing results
results.to_csv(
    Path(__file__).parent / "test_results.csv",
    index=False
)

print("\nTest results saved successfully!")