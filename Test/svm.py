# =========================
# 1. IMPORT LIBRARIES
# =========================
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# =========================
# 2. LOAD DATASET
# =========================
data = load_iris()

X = data.data
y = data.target

# =========================
# 3. TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# =========================
# 4. FEATURE SCALING
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 5. SVM MODEL (LINEAR KERNEL)
# =========================
model = SVC(kernel='linear', random_state=0)

model.fit(X_train, y_train)

# =========================
# 6. PREDICTION
# =========================
y_pred = model.predict(X_test)

# =========================
# 7. CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# =========================
# 8. EVALUATION METRICS
# =========================
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))
print("F1 Score:", f1_score(y_test, y_pred, average='macro'))

# =========================
# 9. SVM WITH RBF KERNEL
# =========================
model_rbf = SVC(kernel='rbf', random_state=0)

model_rbf.fit(X_train, y_train)

y_pred_rbf = model_rbf.predict(X_test)

print("\n--- RBF Kernel ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rbf))