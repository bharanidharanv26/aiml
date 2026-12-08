
# Simple and Multiple Linear Regression

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# 2. Load dataset
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Price'] = data.target

# 3. Explore dataset
print(df.head())
print("Shape:", df.shape)

# 4. Check missing values and duplicates
print("Missing Values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# 5. Preprocess data
df = df.drop_duplicates()
df = df.fillna(df.median())

# 6. Select input and output
X1 = df[['MedInc']]
X2 = df.drop('Price', axis=1)
y = df['Price']

# Split dataset
X1_train, X1_test, y_train, y_test = train_test_split(
    X1, y, test_size=0.2, random_state=42
)

X2_train, X2_test, _, _ = train_test_split(
    X2, y, test_size=0.2, random_state=42
)

# 7. Simple Linear Regression
model1 = LinearRegression()
model1.fit(X1_train, y_train)

# 8. Predict
pred1 = model1.predict(X1_test)

# 9. Evaluate
print("\nSimple Linear Regression")
print("R2 Score:", r2_score(y_test, pred1))
print("MSE:", mean_squared_error(y_test, pred1))

# 7. Multiple Linear Regression
model2 = LinearRegression()
model2.fit(X2_train, y_train)

# 8. Predict
pred2 = model2.predict(X2_test)

# 9. Evaluate
print("\nMultiple Linear Regression")
print("R2 Score:", r2_score(y_test, pred2))
print("MSE:", mean_squared_error(y_test, pred2))

# 10. Visualize results
plt.scatter(y_test, pred1)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Simple Linear Regression")
plt.show()

plt.scatter(y_test, pred2)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Multiple Linear Regression")
plt.show()
