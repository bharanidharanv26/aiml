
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

# 4. Check missing values and duplicates
print("Missing Values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# 5. Clean dataset
df = df.drop_duplicates()
df = df.fillna(df.median())

# 6. Separate features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 7. Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 8. Display results
print("Original Shape:", X.shape)
print("Reduced Shape:", X_pca.shape)
print("Eigenvalues:", pca.explained_variance_)
print("Eigenvectors:", pca.components_)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

# 9. Visualize PCA
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization")
plt.show()
