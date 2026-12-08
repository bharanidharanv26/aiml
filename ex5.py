
# Support Vector Machine using Wine Quality Dataset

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
print("Shape:", df.shape)

# 4. Check missing values and duplicates
print("Missing Values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# 5. Clean dataset
df = df.drop_duplicates()
df = df.fillna(df.median())

# 6. Separate input and output
X = df.drop('quality', axis=1)
y = df['quality']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# 7. Build and train SVM model
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# 8. Predict
pred = model.predict(X_test)

print("Predictions:", pred)

# 9. Evaluate model
print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))

# 10. Visualize results
plt.scatter(range(len(pred)), y_test, label="Actual")
plt.scatter(range(len(pred)), pred, label="Predicted")
plt.xlabel("Test Samples")
plt.ylabel("Wine Quality")
plt.title("SVM - Wine Quality Prediction")
plt.legend()
plt.show()
