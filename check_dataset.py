import pandas as pd

# Load cleaned datasets
urban = pd.read_csv("DATASETS/urban_noise_clean.csv")
festival = pd.read_csv("DATASETS/festival_noise_clean.csv")

print("\n========== CLEAN URBAN DATASET ==========")
print(urban.head())

print("\nUrban Noise Statistics:")
print(urban["Noise_dB"].describe())

print("\n========== CLEAN FESTIVAL DATASET ==========")
print(festival.head())

print("\nFestival Noise Statistics:")
print(festival["Noise_dB"].describe())

print("\n========== UNIQUE VALUES ==========")

print("\nUrban Cities:")
print(urban["City"].unique())

print("\nUrban Zone Types:")
print(urban["Zone_Type"].unique())

print("\nFestival Names:")
print(festival["Festival"].unique())

print("\nEvent Types:")
print(festival["Event_Type"].unique())

