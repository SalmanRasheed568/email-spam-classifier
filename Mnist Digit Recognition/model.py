# mnist_digit_recognition.py

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.utils import to_categorical

# ----------------------
# Step 1: Load the MNIST dataset
# ----------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training data shape:", x_train.shape)
print("Test data shape:", x_test.shape)

# ----------------------
# Step 2: Preprocess the data
# ----------------------
# Normalize pixel values to range 0-1
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape to (samples, height, width, channels)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# ----------------------
# Step 3: Build the CNN model
# ----------------------
model = Sequential([
    Conv2D(32, kernel_size=(3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(64, kernel_size=(3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Display model summary
model.summary()

# ----------------------
# Step 4: Train the model
# ----------------------
history = model.fit(
    x_train, y_train,
    validation_split=0.1,
    epochs=5,      # Increase to 10-15 for slightly better accuracy
    batch_size=32,
    verbose=2
)

# ----------------------
# Step 5: Evaluate the model
# ----------------------
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print("\nTest Accuracy: {:.2f}%".format(accuracy * 100))

# ----------------------
# Step 6: Make predictions
# ----------------------
predictions = model.predict(x_test[:10])
predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.argmax(y_test[:10], axis=1)

print("\nPredicted labels:", predicted_labels)
print("True labels     :", true_labels)

# ----------------------
# Step 7: Visualize predictions
# ----------------------
for i in range(10):
    plt.imshow(x_test[i].reshape(28,28), cmap='gray')
    plt.title(f"Predicted: {predicted_labels[i]}, True: {true_labels[i]}")
    plt.axis('off')
    plt.show()
