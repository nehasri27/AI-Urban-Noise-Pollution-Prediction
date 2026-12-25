import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor


# ==================================================
# 1. LOAD CLEANED DATASET
# ==================================================

urban = pd.read_csv("DATASETS/urban_noise_clean.csv")

print("Dataset Shape:", urban.shape)


# ==================================================
# 2. TARGET VARIABLE
# ==================================================

y = urban["Noise_dB"]


# ==================================================
# 3. FEATURES
# ==================================================

# Remove target variable and Date
X = urban.drop(columns=["Noise_dB", "Date"])


# ==================================================
# 4. CATEGORICAL COLUMNS
# ==================================================

categorical_columns = [
    "Day_of_Week",
    "Time_Period",
    "State",
    "City",
    "Zone_Type",
    "Event_Type",
    "Festival",
    "Holiday",
    "Weather_Condition"
]


# ==================================================
# 5. NUMERICAL COLUMNS
# ==================================================

numerical_columns = [
    "Year",
    "Month",
    "Hour",
    "Traffic_Volume",
    "Vehicle_Count",
    "Temperature_C",
    "Humidity_Percent",
    "Wind_Speed_kmph",
    "Population_Density",
    "Construction_Activity_Percent",
    "Green_Coverage_Percent",
    "AQI",
    "Noise_Complaints",
    "Rainfall_mm",
    "Precipitation_Probability_Percent"
]


# ==================================================
# 6. ENCODING
# ==================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)


# Convert categorical values into numerical values
X_encoded = preprocessor.fit_transform(X)


print("\n========== PREPROCESSING ==========")
print("Original feature shape:", X.shape)
print("Encoded feature shape:", X_encoded.shape)


# ==================================================
# 7. TRAIN-TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    random_state=42
)


print("\n========== DATA SPLIT ==========")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# ==================================================
# 8. CREATE MODELS
# ==================================================

linear_model = LinearRegression()

decision_tree_model = DecisionTreeRegressor(
    random_state=42
)

random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

gradient_boosting_model = GradientBoostingRegressor(
    n_estimators=100,
    random_state=42
)


# ==================================================
# 9. TRAIN LINEAR REGRESSION
# ==================================================

print("\nTraining Linear Regression...")

linear_model.fit(X_train, y_train)

print("Linear Regression training completed.")


# ==================================================
# 10. TRAIN DECISION TREE
# ==================================================

print("\nTraining Decision Tree Regressor...")

decision_tree_model.fit(X_train, y_train)

print("Decision Tree training completed.")


# ==================================================
# 11. TRAIN RANDOM FOREST
# ==================================================

print("\nTraining Random Forest Regressor...")

random_forest_model.fit(X_train, y_train)

print("Random Forest training completed.")


# ==================================================
# 12. TRAIN GRADIENT BOOSTING
# ==================================================

print("\nTraining Gradient Boosting Regressor...")

gradient_boosting_model.fit(X_train, y_train)

print("Gradient Boosting training completed.")


# ==================================================
# 13. TRAINING COMPLETED
# ==================================================

print("\n===================================")
print("ALL 4 MODELS TRAINED SUCCESSFULLY!")
print("===================================")