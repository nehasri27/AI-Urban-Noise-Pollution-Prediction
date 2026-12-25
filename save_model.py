import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression


# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

urban = pd.read_csv("DATASETS/urban_noise_clean.csv")

print("Dataset Shape:", urban.shape)


# ==========================================
# 2. SEPARATE INPUT AND TARGET
# ==========================================

y = urban["Noise_dB"]

X = urban.drop(columns=["Noise_dB", "Date"])


# ==========================================
# 3. DEFINE COLUMNS
# ==========================================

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


# ==========================================
# 4. CREATE PREPROCESSOR
# ==========================================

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


# ==========================================
# 5. PREPROCESS DATA
# ==========================================

X_encoded = preprocessor.fit_transform(X)

print("Encoded Feature Shape:", X_encoded.shape)


# ==========================================
# 6. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ==========================================
# 7. TRAIN BEST MODEL
# ==========================================

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")


# ==========================================
# 8. SAVE MODEL
# ==========================================

with open("linear_regression_model.pkl", "wb") as file:
    pickle.dump(linear_model, file)


# ==========================================
# 9. SAVE PREPROCESSOR
# ==========================================

with open("preprocessor.pkl", "wb") as file:
    pickle.dump(preprocessor, file)


print("\n===================================")
print("MODEL SAVING COMPLETED SUCCESSFULLY!")
print("===================================")

print("\nCreated Files:")
print("1. linear_regression_model.pkl")
print("2. preprocessor.pkl")