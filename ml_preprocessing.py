import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# Load cleaned urban dataset
urban = pd.read_csv("DATASETS/urban_noise_clean.csv")

print("Dataset Shape:", urban.shape)

# Target variable
y = urban["Noise_dB"]

# Features
X = urban.drop(columns=["Noise_dB", "Date"])

# Categorical columns
categorical_columns = [
    "Time_Period",
    "State",
    "City",
    "Zone_Type",
    "Event_Type",
    "Festival",
    "Holiday",
    "Weather_Condition"
]

# Numerical columns
numerical_columns = [
    "Year",
    "Month",
    "Day_of_Week",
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

# Encode categorical variables
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ],
    remainder="passthrough"
)

# Transform features
X_encoded = preprocessor.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== ML PREPROCESSING ==========")

print("Original feature shape:", X.shape)
print("Encoded feature shape:", X_encoded.shape)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nML PREPROCESSING COMPLETED SUCCESSFULLY!")