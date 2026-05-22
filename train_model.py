import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/student_data.csv")

print("\nFirst 5 Rows:\n")
print(df.head())

# ==========================================
# CHECK MISSING VALUES
# ==========================================

print("\nMissing Values:\n")
print(df.isnull().sum())

# ==========================================
# ENCODE CATEGORICAL VARIABLES
# ==========================================

df_encoded = pd.get_dummies(df, drop_first=True)

print("\nEncoded Dataset:\n")
print(df_encoded.head())

# ==========================================
# HEATMAP
# ==========================================

plt.figure(figsize=(14, 10))

sns.heatmap(df_encoded.corr(), annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.show()

# ==========================================
# FEATURE SELECTION
# ==========================================

X = df_encoded.drop("math score", axis=1)

y = df_encoded["math score"]

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# CREATE MODEL
# ==========================================

model = LinearRegression()

# ==========================================
# TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")

print(f"MAE: {mae:.2f}")

print(f"RMSE: {rmse:.2f}")

print(f"R2 Score: {r2:.2f}")

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

coefficients = coefficients.sort_values(
    by="Coefficient",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")

print(coefficients)

# ==========================================
# FEATURE IMPORTANCE GRAPH
# ==========================================

plt.figure(figsize=(12, 8))

sns.barplot(
    x="Coefficient",
    y="Feature",
    data=coefficients
)

plt.title("Feature Importance")

plt.show()

# ==========================================
# CREATE MODEL DIRECTORY
# ==========================================

os.makedirs("model", exist_ok=True)

# ==========================================
# SAVE MODEL
# ==========================================

pickle.dump(model, open("model/student_model.pkl", "wb"))

# Save column names for app.py

pickle.dump(X.columns, open("model/model_columns.pkl", "wb"))

print("\nModel Saved Successfully!")