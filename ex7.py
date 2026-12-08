
# Principal Component Analysis (PCA)

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 2. Load dataset
df = pd.read_csv("diabetes.csv")

# 3. Explore dataset
print(df.head())
print("Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())

# 4. Select input features
X = df.drop('Outcome', axis=1)

# 5. Scale the data
sc = StandardScaler()
X_scaled = sc.fit_transform(X)

# 6. Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 7. Display results
print("Original Shape:", X.shape)
print("Reduced Shape:", X_pca.shape)
print("Eigenvalues:", pca.explained_variance_)
print("Eigenvectors:\n", pca.components_)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

# 8. Visualize PCA
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['Outcome'])
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization")
plt.show()
