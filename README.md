## Fish Weight Prediction
# Fish Weight Prediction using Linear Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
# Replace 'Fish.csv' with your dataset file
df = pd.read_csv('Fish.csv')

# Display first few rows
print(df.head())

# Convert species to numerical values (if present)
df = pd.get_dummies(df, columns=['Species'], drop_first=True)

# Features (all columns except Weight)
X = df.drop('Weight', axis=1)

# Target variable
y = df['Weight']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Example prediction
sample = X_test.iloc[[0]]
predicted_weight = model.predict(sample)

print(f"Predicted Weight: {predicted_weight[0]:.2f} g")
print(f"Actual Weight: {y_test.iloc[0]:.2f} g")
