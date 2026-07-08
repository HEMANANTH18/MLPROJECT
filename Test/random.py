# =========================
# 1. IMPORT LIBRARIES
# =========================
from sklearn.datasets import load_iris, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error

# =========================
# 2. LOAD IRIS DATASET
# =========================
iris = load_iris()
X = iris.data
y = iris.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 3. RANDOM FOREST CLASSIFIER
# =========================
clf = RandomForestClassifier(n_estimators=100, random_state=42)

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("Classifier Accuracy:", accuracy_score(y_test, y_pred))





# =========================
# LOAD DATASET
# =========================
data = fetch_california_housing()
X = data.data
y = data.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# RANDOM FOREST REGRESSOR
# =========================
reg = RandomForestRegressor(n_estimators=100, random_state=42)

reg.fit(X_train, y_train)

y_pred = reg.predict(X_test)

print("Regressor MSE:", mean_squared_error(y_test, y_pred))






