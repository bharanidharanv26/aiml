
# K-Means Clustering

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 2. Load dataset
df = pd.read_csv("Mall_Customers.csv")

# 3. Explore dataset
print(df.head())
print("Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())

# 4. Select input columns
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].dropna()

# 5. Elbow Method
wcss = []

for i in range(1, 11):
    model = KMeans(n_clusters=i, random_state=42, n_init=10)
    model.fit(X)
    wcss.append(model.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# 6. Apply K-Means
model = KMeans(n_clusters=5, random_state=42, n_init=10)
df = df.loc[X.index].copy()
df['Cluster'] = model.fit_predict(X)

# 7. Display results
print(df.head())

# 8. Visualize clusters
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df['Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("K-Means Clustering")
plt.show()
