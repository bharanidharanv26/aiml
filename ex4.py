
# Decision Tree and Random Forest

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 2. Load dataset
df = pd.read_csv("Iris.csv")

# 3. Explore dataset
print(df.head())
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# 4. Clean dataset
df = df.drop_duplicates()
df = df.dropna()

# 5. Select input and output
X = df[['SepalLengthCm', 'SepalWidthCm',
        'PetalLengthCm', 'PetalWidthCm']]
y = df['Species']

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
pred1 = dt.predict(X_test)

print("\nDecision Tree")
print("Accuracy:", accuracy_score(y_test, pred1))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred1))

# 8. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred2 = rf.predict(X_test)

print("\nRandom Forest")
print("Accuracy:", accuracy_score(y_test, pred2))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred2))

# 9. Compare accuracy
plt.bar(['Decision Tree', 'Random Forest'],
        [accuracy_score(y_test, pred1),
         accuracy_score(y_test, pred2)])
plt.ylabel("Accuracy")
plt.title("Model Comparison")
plt.show()
