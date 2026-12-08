
# Artificial Neural Network using Indian Diabetes Dataset

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# 2. Load dataset
df = pd.read_csv("diabetes.csv")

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
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# 7. Build ANN model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(4, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Compile model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 8. Train model
model.fit(X_train, y_train, epochs=50, batch_size=32)

# 9. Predict results
pred = model.predict(X_test)
pred = (pred > 0.5).astype(int).flatten()

print("Predictions:", pred)
print("Actual Values:", y_test.values)

# 10. Evaluate model
print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))

# Visualize training accuracy
plt.plot(model.history.history['accuracy'])
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("ANN Training Accuracy")
plt.show()
