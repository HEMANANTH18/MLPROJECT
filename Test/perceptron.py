# =========================
# 1. IMPORT LIBRARIES
# =========================
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix

# =========================
# 2. CREATE DATASET
# =========================
X, y = make_classification(n_samples=100, n_features=2, 
                           n_classes=2, random_state=42)

# =========================
# 3. SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 4. TRAIN PERCEPTRON MODEL
# =========================
model = Perceptron(max_iter=1000)

model.fit(X_train, y_train)

# =========================
# 5. PREDICTION
# =========================
y_pred = model.predict(X_test)

# =========================
# 6. EVALUATION
# =========================
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))