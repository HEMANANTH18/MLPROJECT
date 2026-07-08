
# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression, make_classification, load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error, roc_curve, auc

# Models
from sklearn.linear_model import LinearRegression, LogisticRegression, Perceptron, Ridge, Lasso
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import TruncatedSVD

# ==============================
# 2. CREATE SYNTHETIC DATASETS
# ==============================

# Regression dataset
X_reg, y_reg = make_regression(n_samples=500, n_features=5, noise=10)

# Classification dataset
X_clf, y_clf = make_classification(n_samples=500, n_features=5, n_classes=2)

# Also load real dataset
iris = load_iris()
X_real = iris.data
y_real = iris.target

# ==============================
# 3. PREPROCESSING
# ==============================

scaler = StandardScaler()

X_reg = scaler.fit_transform(X_reg)
X_clf = scaler.fit_transform(X_clf)
X_real = scaler.fit_transform(X_real)

# ==============================
# 4. TRAIN TEST SPLIT
# ==============================

Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2)

Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_clf, y_clf, test_size=0.2)

# ==============================
# 5. REGRESSION MODELS
# ==============================

# Linear Regression
lin = LinearRegression()
lin.fit(Xr_train, yr_train)
y_pred = lin.predict(Xr_test)
print("Linear Regression MSE:", mean_squared_error(yr_test, y_pred))

# Multiple Linear Regression (same but multiple features)
print("Multiple Linear Regression MSE:", mean_squared_error(yr_test, y_pred))

# Regularization
ridge = Ridge()
ridge.fit(Xr_train, yr_train)
print("Ridge MSE:", mean_squared_error(yr_test, ridge.predict(Xr_test)))

lasso = Lasso()
lasso.fit(Xr_train, yr_train)
print("Lasso MSE:", mean_squared_error(yr_test, lasso.predict(Xr_test)))

# ==============================
# 6. CLASSIFICATION MODELS
# ==============================

models = {
    "Logistic": LogisticRegression(),
    "Naive Bayes": GaussianNB(),
    "Perceptron": Perceptron(),
    "MLP": MLPClassifier(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": SVC(kernel='rbf', probability=True),
    "Random Forest": RandomForestClassifier()
}

for name, model in models.items():
    model.fit(Xc_train, yc_train)
    pred = model.predict(Xc_test)
    acc = accuracy_score(yc_test, pred)
    mse = mean_squared_error(yc_test, pred)
    print(f"{name} -> Accuracy: {acc:.3f}, MSE: {mse:.3f}")

# ==============================
# 7. CROSS VALIDATION
# ==============================

cv_scores = cross_val_score(LogisticRegression(), X_clf, y_clf, cv=5)
print("Cross Validation Score:", cv_scores.mean())

# ==============================
# 8. ROC CURVE
# ==============================

model = LogisticRegression()
model.fit(Xc_train, yc_train)

probs = model.predict_proba(Xc_test)[:,1]
fpr, tpr, _ = roc_curve(yc_test, probs)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label="ROC Curve (AUC = %0.2f)" % roc_auc)
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# ==============================
# 9. K-MEANS + ELBOW METHOD
# ==============================

inertia = []

for k in range(1, 10):
    km = KMeans(n_clusters=k)
    km.fit(X_clf)
    inertia.append(km.inertia_)

plt.plot(range(1,10), inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.show()

# ==============================
# 10. SVM WITH KERNEL
# ==============================

svm = SVC(kernel='rbf')
svm.fit(Xc_train, yc_train)
print("SVM Accuracy:", accuracy_score(yc_test, svm.predict(Xc_test)))

# ==============================
# 11. SVD (DIMENSION REDUCTION)
# ==============================

svd = TruncatedSVD(n_components=2)
X_svd = svd.fit_transform(X_clf)

print("Original Shape:", X_clf.shape)
print("Reduced Shape:", X_svd.shape)

# ==============================
# 12. PLOT SVD RESULT
# ==============================

plt.scatter(X_svd[:,0], X_svd[:,1], c=y_clf)
plt.title("SVD Projection")
plt.show()

# ==============================
# 13. DECISION TREE VISUALIZATION
# ==============================

from sklearn.tree import plot_tree

# Train Decision Tree (if not already trained)
dt = DecisionTreeClassifier(max_depth=3)  # limit depth for better visualization
dt.fit(Xc_train, yc_train)

# Plot the tree
plt.figure(figsize=(12,8))
plot_tree(
    dt,
    feature_names=[f'Feature {i}' for i in range(Xc_train.shape[1])],
    class_names=['Class 0', 'Class 1'],
    filled=True
)
plt.title("Decision Tree Visualization")
plt.show()