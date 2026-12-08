
# Decision Tree and Random Forest

# 1. Import libraries
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 2. Load dataset
data = load_iris()
X = data.data
y = data.target

# 3. Explore dataset
print("First 5 rows:")
print(X[:5])
print("Dataset Shape:", X.shape)

# 4. Check missing values
print("Missing Values:", sum(X.flatten() == None))

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# Predict and evaluate
pred1 = dt.predict(X_test)
acc1 = accuracy_score(y_test, pred1)

print("Decision Tree Accuracy:", acc1)

# 7. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predict and evaluate
pred2 = rf.predict(X_test)
acc2 = accuracy_score(y_test, pred2)

print("Random Forest Accuracy:", acc2)

# 8. Compare results
plt.bar(['Decision Tree', 'Random Forest'], [acc1, acc2])
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.show()
