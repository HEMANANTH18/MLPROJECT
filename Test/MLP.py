# =========================
# 1. IMPORT LIBRARIES
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

# =========================
# 2. LOAD DATASET
# =========================
data = fetch_california_housing()

X = data.data
y = data.target

# =========================
# 3. DATA PREPROCESSING
# =========================
# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling (VERY IMPORTANT for ANN)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 4. MLP REGRESSOR MODEL
# =========================
mlp = MLPRegressor(hidden_layer_sizes=(50, 50),
                   activation='relu',
                   solver='adam',
                   max_iter=500,
                   random_state=42)

mlp.fit(X_train, y_train)

# Prediction
y_pred = mlp.predict(X_test)

# =========================
# 5. MODEL EVALUATION
# =========================
print("MSE:", mean_squared_error(y_test, y_pred))

# Plot actual vs predicted
plt.scatter(y_test, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("MLPRegressor Performance")
plt.show()

# =========================
# 6. HYPERPARAMETER TUNING
# =========================
param_grid = {
    'hidden_layer_sizes': [(50,), (100,), (50,50)],
    'activation': ['relu', 'tanh'],
    'learning_rate_init': [0.001, 0.01]
}

grid = GridSearchCV(MLPRegressor(max_iter=500),
                    param_grid,
                    cv=3)

grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)

# Best model
best_model = grid.best_estimator_
y_pred_best = best_model.predict(X_test)

print("Tuned MSE:", mean_squared_error(y_test, y_pred_best))