import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load festival dataset
festival = pd.read_csv("DATASETS/festival_noise_clean.csv")

print("Festival Dataset Shape:", festival.shape)

print("\n========== FESTIVAL DATASET ==========")
print(festival.head())

print("\n========== NOISE STATISTICS ==========")
print(festival["Noise_dB"].describe())


# 1. Average Noise by Festival
festival_noise = (
    festival.groupby("Festival")["Noise_dB"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))
festival_noise.plot(kind="bar")
plt.title("Average Noise Level by Festival")
plt.xlabel("Festival")
plt.ylabel("Average Noise (dB)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 2. Average Noise by City
city_noise = (
    festival.groupby("City")["Noise_dB"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))
city_noise.plot(kind="bar")
plt.title("Average Festival Noise Level by City")
plt.xlabel("City")
plt.ylabel("Average Noise (dB)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 3. Average Noise by Event Type
event_noise = (
    festival.groupby("Event_Type")["Noise_dB"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))
event_noise.plot(kind="bar")
plt.title("Average Noise Level by Event Type")
plt.xlabel("Event Type")
plt.ylabel("Average Noise (dB)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 4. Fireworks vs Noise
plt.figure(figsize=(8, 6))
sns.boxplot(data=festival, x="Fireworks", y="Noise_dB")
plt.title("Noise Level Distribution by Fireworks")
plt.xlabel("Fireworks")
plt.ylabel("Noise (dB)")
plt.tight_layout()
plt.show()


# 5. Loudspeaker Use vs Noise
plt.figure(figsize=(8, 6))
sns.boxplot(data=festival, x="Loudspeaker_Use", y="Noise_dB")
plt.title("Noise Level Distribution by Loudspeaker Use")
plt.xlabel("Loudspeaker Use")
plt.ylabel("Noise (dB)")
plt.tight_layout()
plt.show()


# 6. People Count vs Noise
plt.figure(figsize=(8, 6))
plt.scatter(festival["People_Count"], festival["Noise_dB"])
plt.title("People Count vs Noise Level")
plt.xlabel("People Count")
plt.ylabel("Noise (dB)")
plt.tight_layout()
plt.show()


# 7. Traffic Volume vs Noise
plt.figure(figsize=(8, 6))
plt.scatter(festival["Traffic_Volume"], festival["Noise_dB"])
plt.title("Traffic Volume vs Noise Level")
plt.xlabel("Traffic Volume")
plt.ylabel("Noise (dB)")
plt.tight_layout()
plt.show()


# 8. Vehicle Count vs Noise
plt.figure(figsize=(8, 6))
plt.scatter(festival["Vehicle_Count"], festival["Noise_dB"])
plt.title("Vehicle Count vs Noise Level")
plt.xlabel("Vehicle Count")
plt.ylabel("Noise (dB)")
plt.tight_layout()
plt.show()


print("\nFestival EDA completed successfully!")
print("All festival analysis graphs have been generated.")