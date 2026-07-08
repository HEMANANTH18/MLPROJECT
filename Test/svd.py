# =========================
# 1. IMPORT LIBRARIES
# =========================
import numpy as np

# =========================
# 2. CREATE MATRIX
# =========================
A = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
])

print("Original Matrix:\n", A)

# =========================
# 3. APPLY SVD
# =========================
U, S, Vt = np.linalg.svd(A)

print("\nU Matrix:\n", U)
print("\nSingular Values:\n", S)
print("\nV Transpose:\n", Vt)

# =========================
# 4. RECONSTRUCT MATRIX
# =========================
# Convert S into diagonal matrix
S_matrix = np.zeros((U.shape[1], Vt.shape[0]))
np.fill_diagonal(S_matrix, S)

A_reconstructed = np.dot(U, np.dot(S_matrix, Vt))

print("\nReconstructed Matrix:\n", A_reconstructed)