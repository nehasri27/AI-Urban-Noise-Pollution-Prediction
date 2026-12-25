import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==================================================
# LOAD CLEANED DATASETS
# ==================================================

urban = pd.read_csv("DATASETS/urban_noise_clean.csv")
festival = pd.read_csv("DATASETS/festival_noise_clean.csv")

print("Urban Dataset Shape:", urban.shape)
print("Festival Dataset Shape:", festival.shape)

# ==================================================
# GRAPH 1: Average Noise Level by City
# ==================================================

city_noise = urban.groupby("City")["Noise_dB"].mean().sort_values()

plt.figure(figsize=(10, 6))
city_noise.plot(kind="bar")

plt.title("Average Noise Level by City")
plt.xlabel("City")
plt.ylabel("Average Noise Level (dB)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# ==================================================
# GRAPH 2: Average Noise Level by Zone Type
# ==================================================

zone_noise = urban.groupby("Zone_Type")["Noise_dB"].mean().sort_values()

plt.figure(figsize=(10, 6))
zone_noise.plot(kind="bar")

plt.title("Average Noise Level by Zone Type")
plt.xlabel("Zone Type")
plt.ylabel("Average Noise Level (dB)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# ==================================================
# GRAPH 3: Average Noise Level by Festival
# ==================================================

festival_noise = festival.groupby("Festival")["Noise_dB"].mean().sort_values()

plt.figure(figsize=(10, 6))
festival_noise.plot(kind="bar")

plt.title("Average Noise Level by Festival")
plt.xlabel("Festival")
plt.ylabel("Average Noise Level (dB)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# ==================================================
# GRAPH 4: Average Noise Level by Time Period
# ==================================================

time_noise = urban.groupby("Time_Period")["Noise_dB"].mean().sort_values()

plt.figure(figsize=(10, 6))
time_noise.plot(kind="bar")

plt.title("Average Noise Level by Time Period")
plt.xlabel("Time Period")
plt.ylabel("Average Noise Level (dB)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# ==================================================
# GRAPH 5: Traffic Volume vs Noise Level
# ==================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    urban["Traffic_Volume"],
    urban["Noise_dB"],
    alpha=0.5
)

plt.title("Traffic Volume vs Noise Level")
plt.xlabel("Traffic Volume")
plt.ylabel("Noise Level (dB)")

plt.tight_layout()
plt.show()


# ==================================================
# GRAPH 6: Vehicle Count vs Noise Level
# ==================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    urban["Vehicle_Count"],
    urban["Noise_dB"],
    alpha=0.5
)

plt.title("Vehicle Count vs Noise Level")
plt.xlabel("Vehicle Count")
plt.ylabel("Noise Level (dB)")

plt.tight_layout()
plt.show()


# ==================================================
# GRAPH 7: Construction Activity vs Noise Level
# ==================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    urban["Construction_Activity_Percent"],
    urban["Noise_dB"],
    alpha=0.5
)

plt.title("Construction Activity vs Noise Level")
plt.xlabel("Construction Activity (%)")
plt.ylabel("Noise Level (dB)")

plt.tight_layout()
plt.show()


# ==================================================
# GRAPH 8: Weather Condition vs Noise Level
# ==================================================

plt.figure(figsize=(10, 6))

urban.boxplot(
    column="Noise_dB",
    by="Weather_Condition"
)

plt.title("Noise Level by Weather Condition")
plt.suptitle("")
plt.xlabel("Weather Condition")
plt.ylabel("Noise Level (dB)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# ==================================================
# GRAPH 9: Correlation Heatmap
# ==================================================

plt.figure(figsize=(12, 8))

numeric_columns = urban.select_dtypes(
    include=["int64", "float64"]
)

correlation_matrix = numeric_columns.corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Urban Noise Dataset")

plt.tight_layout()
plt.show()


# ==================================================
# EDA COMPLETED
# ==================================================

print("\n===================================")
print("EDA COMPLETED SUCCESSFULLY!")
print("All 9 graphs have been generated.")
print("===================================")