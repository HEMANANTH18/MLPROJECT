# =========================
# 1. IMPORT LIBRARIES
# =========================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# =========================
# 2. CREATE TOY DATASET
# =========================
X = np.array([
    [2, 4],
    [4, 6],
    [6, 8],
    [10, 4],
    [12, 4]
])

# =========================
# 3. APPLY K-MEANS
# =========================
kmeans = KMeans(n_clusters=2, random_state=0)
kmeans.fit(X)

# Cluster labels
labels = kmeans.labels_

# Cluster centers
centers = kmeans.cluster_centers_

print("Cluster Labels:", labels)
print("Cluster Centers:\n", centers)

# =========================
# 4. VISUALIZATION
# =========================
plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.scatter(centers[:, 0], centers[:, 1], marker='X', s=200)
plt.title("K-Means on Toy Dataset")
plt.show()









# =========================
# 1. IMPORT LIBRARIES
# =========================
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# =========================
# 2. LOAD DATASET
# =========================
data = load_iris()
X = data.data

# =========================
# 3. SCALING (IMPORTANT)
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 4. APPLY K-MEANS
# =========================
kmeans = KMeans(n_clusters=3, random_state=0)
kmeans.fit(X_scaled)

labels = kmeans.labels_

print("Cluster Labels:\n", labels)

# =========================
# 5. VISUALIZATION (2 FEATURES)
# =========================
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels)
plt.title("K-Means on Iris Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()