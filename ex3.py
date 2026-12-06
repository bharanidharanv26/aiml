
# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Load dataset
df = pd.read_csv("housing.csv")

# Explore dataset
print(df.head())
print(df.info())
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

# Clean dataset
df = df.drop_duplicates()

# Simple Linear Regression
X1 = df[['median_income']]
y = df['median_house_value']

X1 = X1.fillna(X1.median())
y = y.fillna(y.median())

X_train, X_test, y_train, y_test = train_test_split(
    X1, y, test_size=0.2, random_state=42
)

model1 = LinearRegression()
model1.fit(X_train, y_train)
pred1 = model1.predict(X_test)

print("\nSimple Linear Regression")
print("R2 Score:", r2_score(y_test, pred1))
print("MSE:", mean_squared_error(y_test, pred1))

# Multiple Linear Regression
X2 = df[['longitude', 'latitude', 'housing_median_age',
         'total_rooms', 'total_bedrooms', 'population',
         'households', 'median_income']]

X2 = X2.fillna(X2.median())

X_train, X_test, y_train, y_test = train_test_split(
    X2, y, test_size=0.2, random_state=42
)

model2 = LinearRegression()
model2.fit(X_train, y_train)
pred2 = model2.predict(X_test)

print("\nMultiple Linear Regression")
print("R2 Score:", r2_score(y_test, pred2))
print("MSE:", mean_squared_error(y_test, pred2))

# Visualize results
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
