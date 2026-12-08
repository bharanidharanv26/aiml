
# Artificial Neural Network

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
print("Missing Values:", df.isnull().sum().sum())

# 4. Select input and output
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Scale the data
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# 7. Build ANN model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(4, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# 8. Compile and train model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=50, batch_size=32)

# 9. Predict and evaluate
pred = model.predict(X_test)
pred = (pred > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

# 10. Plot accuracy
plt.plot(history.history['accuracy'])
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("ANN Training Accuracy")
plt.show()