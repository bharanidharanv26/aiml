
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
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
X = X.dropna()


# Elbow Method
wcss = []

for i in range(1, 11):
    model = KMeans(n_clusters=i)
    model.fit(X)
    wcss.append(model.inertia_)

plt.plot(wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Apply K-Means
model = KMeans(n_clusters=5)
model.fit(X)
pred = model.predict(X)
df['Cluster'] = pred

# Display Results
print(df.head())

# Visualize Clusters
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df['Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.show()
