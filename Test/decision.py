# =========================
# 1. IMPORT LIBRARIES
# =========================
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# =========================
# 2. CREATE DATASET
# =========================
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong'],
    'PlayTennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes']
}

df = pd.DataFrame(data)

# =========================
# 3. ENCODE DATA (IMPORTANT)
# =========================
le = LabelEncoder()

for column in df.columns:
    df[column] = le.fit_transform(df[column])

# =========================
# 4. SPLIT FEATURES & TARGET
# =========================
X = df.drop('PlayTennis', axis=1)
y = df['PlayTennis']

# =========================
# 5. TRAIN MODEL (ID3-like)
# =========================
model = DecisionTreeClassifier(criterion='entropy')
model.fit(X, y)

# =========================
# 6. PREDICTION (TEST SAMPLE)
# =========================
# Example sample
sample = [[0, 2, 0, 1]]  
# (Encoded values for: Sunny, Cool, High, Strong)

prediction = model.predict(sample)

print("Prediction:", prediction)

# =========================
# 7. VISUALIZE TREE
# =========================
plt.figure(figsize=(10,6))
plot_tree(model, feature_names=X.columns, class_names=["No", "Yes"], filled=True)
plt.show()