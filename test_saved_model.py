import pickle

# Load the saved model
with open("linear_regression_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load the saved preprocessor
with open("preprocessor.pkl", "rb") as file:
    preprocessor = pickle.load(file)

print("Model loaded successfully!")
print("Preprocessor loaded successfully!")

print("\nModel:")
print(model)

print("\nPreprocessor:")
print(preprocessor)