import cv2
import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D

# Data store
data = []
labels = []

# Load dataset
for category in ["real", "fake"]:
    path = os.path.join("dataset", category)
    label = 0 if category == "real" else 1

    for img in os.listdir(path):
        img_path = os.path.join(path, img)

        image = cv2.imread(img_path)

        # Skip if image not loaded
        if image is None:
            continue

        image = cv2.resize(image, (100, 100))

        data.append(image)
        labels.append(label)

# Convert to numpy
data = np.array(data) / 255.0
labels = np.array(labels)

print("Data length:", len(data))

# Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train
model.fit(data, labels, epochs=5)

# Save model
model.save("model.h5")

print("Training completed ✅")
# Test image
img_path = input("Enter image path: ")
img = cv2.imread(img_path)

if img is None:
    print("Image not found ❌")
else:
    img = cv2.resize(img, (100,100))
    img = img/255.0
    img = img.reshape(1,100,100,3)

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        print("FAKE ❌")
    else:
        print("REAL ✅")