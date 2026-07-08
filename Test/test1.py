# =========================
# 1. IMPORT LIBRARIES
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split, KFold, cross_val_score, LeaveOneOut, StratifiedKFold
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.preprocessing import StandardScaler

# =========================
# 2. CREATE SYNTHETIC DATASET
# =========================
X, y = make_regression(n_samples=100, n_features=2, noise=10, random_state=42)

df = pd.DataFrame(X, columns=['Feature1', 'Feature2'])
df['Target'] = y

print(df.head())

# =========================
# 3. PREPROCESSING
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['Feature1', 'Feature2']])

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, df['Target'], test_size=0.2, random_state=42
)

# =========================
# 4. SIMPLE LINEAR REGRESSION
# =========================
lr = LinearRegression()
lr.fit(X_train[:, 0].reshape(-1, 1), y_train)

y_pred_simple = lr.predict(X_test[:, 0].reshape(-1, 1))
print("Simple LR MSE:", mean_squared_error(y_test, y_pred_simple))

# =========================
# 5. MULTIPLE LINEAR REGRESSION
# =========================
mlr = LinearRegression()
mlr.fit(X_train, y_train)

y_pred_multi = mlr.predict(X_test)
print("Multiple LR MSE:", mean_squared_error(y_test, y_pred_multi))

# =========================
# 6. LOGISTIC REGRESSION (convert target to binary)
# =========================
y_class = (df['Target'] > df['Target'].mean()).astype(int)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_scaled, y_class, test_size=0.2, random_state=42
)

log_model = LogisticRegression()
log_model.fit(X_train_c, y_train_c)

y_pred_log = log_model.predict(X_test_c)
print("Logistic Accuracy:", accuracy_score(y_test_c, y_pred_log))

# =========================
# 7. CROSS VALIDATION
# =========================

# K-Fold
kf = KFold(n_splits=5)
kf_scores = cross_val_score(mlr, X_scaled, df['Target'], cv=kf)
print("K-Fold Scores:", kf_scores)

# LOOCV
loo = LeaveOneOut()
loo_scores = cross_val_score(mlr, X_scaled, df['Target'], cv=loo)
print("LOOCV Mean Score:", loo_scores.mean())

# Stratified (for classification)
skf = StratifiedKFold(n_splits=5)
skf_scores = cross_val_score(log_model, X_scaled, y_class, cv=skf)
print("Stratified Scores:", skf_scores)

# =========================
# 8. VISUALIZATION
# =========================
plt.scatter(X_test[:, 0], y_test, label="Actual")
plt.scatter(X_test[:, 0], y_pred_simple, color='red', label="Predicted")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()

# =========================
# 9. REGULARIZATION
# =========================

# Ridge
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_pred_ridge = ridge.predict(X_test)
print("Ridge MSE:", mean_squared_error(y_test, y_pred_ridge))

# Lasso
lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
y_pred_lasso = lasso.predict(X_test)
print("Lasso MSE:", mean_squared_error(y_test, y_pred_lasso))

# =========================
# 10. GRADIENT DESCENT (MANUAL DEMO)
# =========================
# Simple example: y = mx

X_gd = X_train[:, 0]
y_gd = y_train

m = 0  # initial slope
lr_rate = 0.01

for i in range(100):
    y_pred = m * X_gd
    error = y_pred - y_gd
    gradient = (2/len(X_gd)) * np.dot(error, X_gd)
    m = m - lr_rate * gradient

print("Optimized slope (Gradient Descent):", m)