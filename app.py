import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from what_if import what_if_analysis
# Page configuration
st.set_page_config(
    page_title="PriceWise",
    page_icon="🏠",
    layout="wide"
)
# ==========================================
# WEEK 4: PROFESSIONAL UI STYLING
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

h1 {
    color: #2563EB;
    font-weight: 800;
}

h2 {
    color: #2563EB;
    font-weight: 700;
}

[data-testid="stMetric"] {
    background-color: rgba(37, 99, 235, 0.08);
    border: 1px solid rgba(37, 99, 235, 0.25);
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128, 128, 128, 0.25);
}

[data-testid="stDataFrame"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# Application heading
st.title("🏠 PriceWise")

st.subheader(
    "AI-Powered House Price Prediction & Analytics"
)

st.markdown(
    "An interactive machine learning dashboard "
    "for housing price estimation, what-if analysis, "
    "geographical exploration and model insights."
)

st.caption(
    "Random Forest Regression | California Housing Dataset"
)

st.divider()

# ==========================================
# STEP 2: LOAD SAVED MODEL
# ==========================================

MODEL_PATH = Path(__file__).parent / "price_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model file not found: price_model.joblib")
    st.stop()

try:
    model = load_model()
    st.success("Random Forest Model Loaded Successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Display model information
st.write("Model:", type(model).__name__)
st.write("Required Features:")
st.write(list(model.feature_names_in_))

# ==========================================
# STEP 3: LOAD DATASET AND CREATE SLIDERS
# ==========================================

@st.cache_data
def load_data():
    housing = fetch_california_housing(as_frame=True)
    return housing.frame

try:
    df = load_data()

except Exception as e:
    st.error(f"Error loading housing dataset: {e}")
    st.stop()

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Sidebar input section
st.sidebar.header("🏡 Enter Housing Details")

feature_labels = {
    "MedInc": "Median Income ($10,000)",
    "HouseAge": "House Age (Years)",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude"
}

user_inputs = {}

for feature, label in feature_labels.items():

    min_value = float(X_train[feature].min())
    max_value = float(X_train[feature].max())
    default_value = float(X_train[feature].median())

    user_inputs[feature] = st.sidebar.slider(
        label,
        min_value=min_value,
        max_value=max_value,
        value=default_value,
        format="%.4f"
    )

st.subheader("📋 Selected Housing Details")

input_df = pd.DataFrame([user_inputs])

st.dataframe(input_df)

# ==========================================
# STEP 6: INPUT VALIDATION
# ==========================================

st.subheader("💰 House Price Prediction")

# Check numeric values
if not np.isfinite(list(user_inputs.values())).all():
    st.error("Please enter valid numeric values.")
    st.stop()

# Check bedrooms and rooms
if user_inputs["AveBedrms"] > user_inputs["AveRooms"]:
    st.warning("Average bedrooms cannot exceed average rooms.")
    st.stop()

# Check average rooms
if user_inputs["AveRooms"] <= 0:
    st.warning("Average rooms must be greater than zero.")
    st.stop()

# Check average bedrooms
if user_inputs["AveBedrms"] <= 0:
    st.warning("Average bedrooms must be greater than zero.")
    st.stop()

# Check occupancy
if user_inputs["AveOccup"] <= 0:
    st.warning("Average occupancy must be greater than zero.")
    st.stop()

# Check population
if user_inputs["Population"] <= 0:
    st.warning("Population must be greater than zero.")
    st.stop()

# ==========================================
# STEP 4: HOUSE PRICE PREDICTION
# ==========================================

try:

    # Match model feature order
    input_df = input_df[list(model.feature_names_in_)]

    # Predict house price
    prediction = model.predict(input_df)[0]

    # Convert prediction into dollars
    predicted_price = float(prediction * 100000)

    # Validate predicted price
    if not np.isfinite(predicted_price) or predicted_price <= 0:
        st.error("Invalid prediction generated by the model.")
        st.stop()

except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

# Display estimated price
st.metric(
    label="Estimated House Price",
    value=f"${predicted_price:,.2f}"
)

st.info(
    "This price is an estimate generated by "
    "the trained Random Forest model."
)

# ==========================================
# STEP 5: HOUSE PRICE DISTRIBUTION
# ==========================================

st.subheader("📊 House Price Distribution")

fig, ax = plt.subplots(figsize=(10, 5))

# Convert dataset prices into dollars
actual_prices = df["MedHouseVal"] * 100000

# Plot histogram
ax.hist(
    actual_prices,
    bins=40,
    color="steelblue",
    edgecolor="white",
    alpha=0.8
)

# Show predicted price
ax.axvline(
    predicted_price,
    color="red",
    linestyle="--",
    linewidth=2.5,
    label=f"Predicted Price: ${predicted_price:,.2f}"
)

ax.set_title("California House Price Distribution")
ax.set_xlabel("House Price ($)")
ax.set_ylabel("Frequency")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.caption(
    "The red dashed line represents your predicted "
    "house price compared with the dataset."
)

# Dataset limitation
st.caption(
    "Disclaimer: Predictions are based on historical "
    "1990 California census data, not current market prices."
)

# ==========================================
# WEEK 4: WHAT-IF EXPLORER
# ==========================================

st.divider()

st.header("🔍 What-If Explorer")

st.write(
    "Explore how changing one housing feature "
    "affects the predicted house price while "
    "keeping other features constant."
)

# Feature selection dropdown
selected_feature = st.selectbox(
    "Select a feature to explore",
    options=list(feature_labels.keys()),
    format_func=lambda x: feature_labels[x]
)

# Generate what-if predictions
what_if_results = what_if_analysis(
    model,
    user_inputs,
    selected_feature,
    X_train
)

# Create what-if chart
fig_what_if, ax_what_if = plt.subplots(
    figsize=(10, 5)
)

ax_what_if.plot(
    what_if_results[selected_feature],
    what_if_results["Predicted Price ($)"],
    color="royalblue",
    linewidth=2.5,
    marker="o",
    markersize=4,
    label="Predicted Price"
)

# Mark current feature value
ax_what_if.axvline(
    user_inputs[selected_feature],
    color="red",
    linestyle="--",
    linewidth=2,
    label="Current Input"
)

# Mark current predicted price
ax_what_if.scatter(
    user_inputs[selected_feature],
    predicted_price,
    color="red",
    s=100,
    zorder=5,
    label="Current Prediction"
)

ax_what_if.set_title(
    f"What-If Analysis: {feature_labels[selected_feature]}"
)

ax_what_if.set_xlabel(
    feature_labels[selected_feature]
)

ax_what_if.set_ylabel("Predicted House Price ($)")
ax_what_if.legend()
ax_what_if.grid(alpha=0.3)

plt.tight_layout()

st.pyplot(fig_what_if)
plt.close(fig_what_if)

# Display price range
valid_prices = what_if_results[
    "Predicted Price ($)"
].dropna()

if not valid_prices.empty:

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Minimum Predicted Price",
        f"${valid_prices.min():,.2f}"
    )

    col2.metric(
        "Current Predicted Price",
        f"${predicted_price:,.2f}"
    )

    col3.metric(
        "Maximum Predicted Price",
        f"${valid_prices.max():,.2f}"
    )

# Explain model behaviour
st.info(
    "Random Forest models may produce step-shaped "
    "prediction curves. This is normal for "
    "tree-based machine learning models."
)

if what_if_results["Predicted Price ($)"].isna().any():
    st.warning(
        "Some scenarios were excluded because "
        "they contained invalid housing inputs."
    )

    # ==========================================
# WEEK 4: INTERACTIVE HOUSING MAP
# ==========================================

st.divider()

st.header("🗺️ California Housing Map")

st.write(
    "Explore the geographical distribution "
    "of California housing data."
)

# Create a sample of 2,000 housing records
@st.cache_data
def prepare_map_data(data):

    map_data = data.sample(
        n=2000,
        random_state=42
    ).copy()

    map_data = map_data.rename(columns={
        "Latitude": "latitude",
        "Longitude": "longitude"
    })

    return map_data[["latitude", "longitude"]]

# Prepare map data
map_data = prepare_map_data(df)

# Display map statistics
col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Dataset Records",
    f"{len(df):,}"
)

col2.metric(
    "Mapped Locations",
    f"{len(map_data):,}"
)

col3.metric(
    "Region",
    "California"
)

# Display interactive map
st.map(
    map_data,
    latitude="latitude",
    longitude="longitude",
    zoom=5,
    size=50,
    color="#2563EB"
)

st.caption(
    "The map displays 2,000 randomly sampled "
    "housing block-group locations from the "
    "1990 California census dataset."
)
# ==========================================
# WEEK 4: FEATURE IMPORTANCE
# ==========================================

st.divider()

st.header("📊 What Drives House Prices?")

st.write(
    "Understand which housing features contribute "
    "most to the Random Forest model's predictions."
)

# Extract feature importance
importance_df = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Importance": model.feature_importances_
})

# Sort features
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

# Convert importance into percentage
importance_df["Importance (%)"] = (
    importance_df["Importance"] * 100
)

# Add readable feature names
importance_df["Feature Name"] = (
    importance_df["Feature"].map(feature_labels)
)

# Create feature importance chart
fig_importance, ax_importance = plt.subplots(
    figsize=(10, 5)
)

ax_importance.barh(
    importance_df["Feature Name"],
    importance_df["Importance (%)"],
    color="teal"
)

ax_importance.invert_yaxis()

ax_importance.set_title(
    "Random Forest Feature Importance"
)

ax_importance.set_xlabel("Importance (%)")
ax_importance.set_ylabel("Housing Features")
ax_importance.grid(axis="x", alpha=0.2)

plt.tight_layout()

st.pyplot(fig_importance)
plt.close(fig_importance)

# Display feature importance table
st.dataframe(
    importance_df[
        ["Feature Name", "Importance (%)"]
    ].round(2),
    hide_index=True
)

# Display top three important features
st.subheader("🏆 Top 3 Important Features")

cols = st.columns(3)

for i in range(3):

    cols[i].metric(
        importance_df.loc[i, "Feature Name"],
        f"{importance_df.loc[i, 'Importance (%)']:.2f}%"
    )

# Explain feature importance
st.subheader("💡 Key Insights")

feature_explanations = {
    "MedInc": "Median income represents the economic conditions of an area.",
    "HouseAge": "House age helps capture differences between older and newer housing.",
    "AveRooms": "Average rooms represents the typical size of housing.",
    "AveBedrms": "Average bedrooms describes housing composition.",
    "Population": "Population represents the number of residents in a census block group.",
    "AveOccup": "Average occupancy describes the number of residents per household.",
    "Latitude": "Latitude helps capture geographical price differences.",
    "Longitude": "Longitude helps capture geographical price differences."
}

for i in range(3):

    feature = importance_df.loc[i, "Feature"]
    name = importance_df.loc[i, "Feature Name"]
    explanation = feature_explanations[feature]

    st.markdown(f"**{i+1}. {name}:** {explanation}")

# Explain current what-if findings
st.subheader("🔍 What-If Analysis Findings")

if not valid_prices.empty:

    price_difference = (
        valid_prices.max() - valid_prices.min()
    )

    st.write(
        f"When {feature_labels[selected_feature]} "
        f"changes across its training range, "
        f"the predicted price varies by "
        f"${price_difference:,.2f}, while other "
        f"features remain constant."
    )

st.info(
    "Feature importance explains how much the model "
    "relies on each feature. It does not prove "
    "that a feature directly causes price changes."
)
# ==========================================
# SIDEBAR PROJECT INFORMATION
# ==========================================

st.sidebar.divider()

st.sidebar.header("📌 About PriceWise")

st.sidebar.markdown("""
**Machine Learning Model:** Random Forest

**Dataset:** California Housing

**Total Records:** 20,640

**Input Features:** 8

**Framework:** Streamlit

**Project:** SkillMe ML Internship
""")

st.sidebar.info(
    "Predictions are based on historical "
    "1990 California census data."
)

st.sidebar.caption(
    "For educational purposes only."
)
# ==========================================
# APPLICATION FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:20px;">

<h3>🏠 PriceWise</h3>

<p>Machine Learning Powered Housing Analytics</p>

<p>Developed by Ankush Yadav</p>

<p>SkillMe Machine Learning Internship</p>

<p>Python | Scikit-learn | Streamlit | Random Forest</p>

</div>
""", unsafe_allow_html=True)

st.caption(
    "Disclaimer: This application uses historical "
    "1990 census data and does not provide "
    "current real estate market valuations."
)