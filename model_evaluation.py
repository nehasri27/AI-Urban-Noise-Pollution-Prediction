import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import numpy as np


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
# 5. PREPROCESSING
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


X_encoded = preprocessor.fit_transform(X)


# ==================================================
# 6. TRAIN-TEST SPLIT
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


# ==================================================
# 7. CREATE MODELS
# ==================================================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        random_state=42
    )
}


# ==================================================
# 8. MODEL TRAINING AND EVALUATION
# ==================================================

results = []


for name, model in models.items():

    print("\nTraining:", name)

    # Train model
    model.fit(X_train, y_train)

    # Predict testing data
    y_pred = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))


# ==================================================
# 9. MODEL COMPARISON
# ==================================================

results_df = pd.DataFrame(results)


print("\n===================================")
print("MODEL PERFORMANCE COMPARISON")
print("===================================")

print(results_df.to_string(index=False))


# ==================================================
# 10. FIND BEST MODEL
# ==================================================

best_model = results_df.loc[
    results_df["R2 Score"].idxmax()
]


print("\n===================================")
print("BEST MODEL")
print("===================================")

print("Model:", best_model["Model"])
print("MAE:", round(best_model["MAE"], 4))
print("RMSE:", round(best_model["RMSE"], 4))
print("R2 Score:", round(best_model["R2 Score"], 4))


print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")