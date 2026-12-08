
# K-Means Clustering and Elbow Method

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 2. Load dataset
df = pd.read_csv("Mall_Customers.csv")

# 3. Explore dataset
print(df.head())
print("Shape:", df.shape)

# 4. Check missing values and duplicates
print("Missing Values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# 5. Clean data
df = df.drop_duplicates()

# Select features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
X = X.dropna()

# 6. Elbow Method
wcss = []

for i in range(1, 11):
    model = KMeans(n_clusters=i, random_state=42, n_init=10)
    model.fit(X)
    wcss.append(model.inertia_)

# Elbow Graph
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# 7. Build and train K-Means
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df = df.loc[X.index].copy()
df['Cluster'] = kmeans.fit_predict(X)

# 8. Display clusters
print("\nCluster Results:")
print(df[['Annual Income (k$)', 'Spending Score (1-100)', 'Cluster']])

# 9. Analyze cluster differences
print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# 10. Visualize clusters
plt.scatter(X.iloc[:, 0], X.iloc[:, 1],
            c=df['Cluster'], cmap='rainbow')

plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            color='black', marker='X', s=150,
            label='Centroids')

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("K-Means Clustering")
plt.legend()
plt.show()
