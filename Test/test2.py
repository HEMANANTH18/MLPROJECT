# =========================
# 1. IMPORT LIBRARIES
# =========================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

# =========================
# 2. LOAD DATASET 1 (Breast Cancer)
# =========================
data = load_breast_cancer()
X = data.data
y = data.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 3. LOGISTIC REGRESSION
# =========================
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)
y_prob_log = log_model.predict_proba(X_test)[:, 1]

# =========================
# 4. NAIVE BAYES
# =========================
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)
y_prob_nb = nb_model.predict_proba(X_test)[:, 1]

# =========================
# 5. METRICS - LOGISTIC
# =========================
print("=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Precision:", precision_score(y_test, y_pred_log))
print("Recall:", recall_score(y_test, y_pred_log))
print("F1 Score:", f1_score(y_test, y_pred_log))

cm_log = confusion_matrix(y_test, y_pred_log)
print("Confusion Matrix:\n", cm_log)

TN, FP, FN, TP = cm_log.ravel()
specificity_log = TN / (TN + FP)
print("Specificity:", specificity_log)

# =========================
# 6. METRICS - NAIVE BAYES
# =========================
print("\n=== Naive Bayes ===")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print("Precision:", precision_score(y_test, y_pred_nb))
print("Recall:", recall_score(y_test, y_pred_nb))
print("F1 Score:", f1_score(y_test, y_pred_nb))

cm_nb = confusion_matrix(y_test, y_pred_nb)
print("Confusion Matrix:\n", cm_nb)

TN, FP, FN, TP = cm_nb.ravel()
specificity_nb = TN / (TN + FP)
print("Specificity:", specificity_nb)

# =========================
# 7. ROC CURVE
# =========================
fpr_log, tpr_log, _ = roc_curve(y_test, y_prob_log)
fpr_nb, tpr_nb, _ = roc_curve(y_test, y_prob_nb)

auc_log = auc(fpr_log, tpr_log)
auc_nb = auc(fpr_nb, tpr_nb)

plt.plot(fpr_log, tpr_log, label="Logistic (AUC = %.2f)" % auc_log)
plt.plot(fpr_nb, tpr_nb, label="Naive Bayes (AUC = %.2f)" % auc_nb)

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# =========================
# 8. SECOND DATASET (Synthetic)
# =========================
X2, y2 = make_classification(n_samples=200, n_features=5, random_state=42)

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2, y2, test_size=0.2, random_state=42
)

# Logistic
log_model.fit(X_train2, y_train2)
y_pred_log2 = log_model.predict(X_test2)

# Naive Bayes
nb_model.fit(X_train2, y_train2)
y_pred_nb2 = nb_model.predict(X_test2)

print("\n=== Synthetic Dataset ===")
print("Logistic Accuracy:", accuracy_score(y_test2, y_pred_log2))
print("Naive Bayes Accuracy:", accuracy_score(y_test2, y_pred_nb2))