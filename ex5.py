
# Support Vector Machine (SVM)

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# 2. Load dataset
df = pd.read_csv("winequality-red.csv", sep=';')

# 3. Explore dataset
print(df.head())
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# 4. Clean dataset
df = df.drop_duplicates()
df = df.dropna()

# 5. Select input and output
X = df.drop('quality', axis=1)
y = df['quality']

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Scale the data
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# 8. Build and train SVM model
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# 9. Predict and evaluate
pred = model.predict(X_test)

print("\nSVM Results")
print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

# 10. Visualize results
plt.scatter(range(len(y_test)), y_test, label='Actual')
plt.scatter(range(len(pred)), pred, label='Predicted')
plt.xlabel("Test Samples")
plt.ylabel("Wine Quality")
plt.title("Actual vs Predicted Wine Quality")
plt.legend()
plt.show()
