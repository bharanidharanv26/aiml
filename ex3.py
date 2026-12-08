
# Simple and Multiple Linear Regression

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# 2. Load dataset
df = pd.read_csv("housing.csv")

# 3. Explore dataset
print(df.head())
print(df.info())

# 4. Check missing values and duplicates
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

# 5. Clean dataset
df = df.drop_duplicates()
df = df.fillna(df.median())

# 6. Select input and output
X = df[['longitude', 'latitude', 'housing_median_age',
        'total_rooms', 'total_bedrooms', 'population',
        'households', 'median_income']]

y = df['median_house_value']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Simple Linear Regression
X1_train = X_train[['median_income']]
X1_test = X_test[['median_income']]

model1 = LinearRegression()
model1.fit(X1_train, y_train)
pred1 = model1.predict(X1_test)

print("\nSimple Linear Regression")
print("R2 Score:", r2_score(y_test, pred1))
print("MSE:", mean_squared_error(y_test, pred1))

# Multiple Linear Regression
model2 = LinearRegression()
model2.fit(X_train, y_train)
pred2 = model2.predict(X_test)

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
